"""Regrade ordinary checkpoints and compare role assignments on matched Knights and Knaves puzzles."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import re
from pathlib import Path

import numpy as np

from experiments.evaluate_grid import variants
from experiments.paired_results import records
from relex_replication._vendor.logic_rl import kk
from relex_replication.data import CONFIGS, load_config, sha256_file
from relex_replication.envs import KK_PREFIX, KnightsKnaves, quietly


def ordinary_checkpoints(size):
    return [name for name, _, _ in variants(size, 'kk') if name == 'base' or name.startswith('raw-')]


def write_table(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def positions(row):
    user = row['prompt'].split('<|im_start|>user\n', 1)[1]
    people, introduction = re.search(r'You meet (\d+) inhabitants: ([^.]+)\.', user).groups()
    names = [s for s in re.findall(r'[A-Za-z]+', introduction) if s != 'and']
    gold = quietly(kk.parse_solution_text_format, row['ground_truth']['solution_text_format'])
    if len(names) != len(set(names)) or len(names) != int(people) or set(names) != set(gold):
        raise ValueError(f"Ambiguous introduction in {row['question_id']}")
    return names, ''.join('1' if gold[n] == 'knight' else '0' for n in names)


def shuffled_roles(items, tag):
    # Keep the same accepted puzzles and role patterns for each size. Only their pairing changes.
    groups = defaultdict(list)
    for row in items:
        if pred := row[tag + '_roles']:
            groups[row['people']].append((int(pred, 2), int(row['gold_roles'], 2)))
    rng = np.random.default_rng(1)
    totals = np.zeros(20_000, dtype=int)
    expected = 0.
    for group in groups.values():
        predicted, gold = np.array(group).T
        counts = Counter(gold)
        expected += sum(counts[p] for p in predicted) / len(group)
        shuffled = rng.permuted(np.broadcast_to(predicted, (len(totals), len(group))), axis=1)
        totals += (shuffled == gold).sum(axis=1)
    lo, hi = np.quantile(totals, [.025, .975], method='inverted_cdf')
    return dict(shuffled_expected_correct=expected, shuffled_95_low=int(lo), shuffled_95_high=int(hi))


def analyze(root, output, size='4b'):
    env = KnightsKnaves()
    config = load_config(CONFIGS / f'qwen3_{size}.json', 'kk')
    puzzles = {r['question_id']: r for r in env.test_rows(config)}
    order = {qid: positions(r) for qid, r in puzzles.items()}
    items = {qid: dict(question_id=qid, people=len(names), gold_roles=gold)
             for qid, (names, gold) in order.items()}
    summary, cohorts = [], []
    for tag in ordinary_checkpoints(size):
        folder = root / tag
        scores, gens = (records(folder / f) for f in ('scores.jsonl', 'generations.jsonl'))
        evaluation = json.loads((folder / 'evaluation.json').read_text())
        if (evaluation['env'] != 'kk' or evaluation['config'] != config or
                puzzles.keys() != scores.keys() or scores.keys() != gens.keys()):
            raise ValueError(f'Mismatched evaluation inputs for {tag}')
        raw = json.loads((folder / 'summary.json').read_text())
        prefixes = Counter()
        for qid, puzzle in puzzles.items():
            text = gens[qid]['response']
            scored = env.score(puzzle, text)
            if any(scores[qid][key] != value for key, value in scored.items()):
                raise ValueError(f'Saved score differs from pinned grader for {tag}/{qid}')
            answer, processed = quietly(kk.extract_solution, KK_PREFIX + text)
            strict = quietly(kk.validate_response_structure, processed)
            names, gold = order[qid]
            pred = quietly(kk.parse_model_answer, answer, names) if scored['format_valid'] and answer else None
            roles = ''.join('1' if pred[n] == 'knight' else '0' for n in names) if pred else ''
            if (roles == gold) != scored['correct'] or (strict and not scored['format_valid']):
                raise ValueError(f'Role or format mismatch for {tag}/{qid}')
            row = items[qid]
            row[tag + '_roles'] = roles
            row[tag + '_correct'] = int(scored['correct'])
            row[tag + '_valid_format'] = int(scored['format_valid'])
            row[tag + '_strict_format'] = int(strict)
            prefixes[text.partition('<answer>')[0].strip()] += 1
        rows = list(items.values())
        count = len(rows)
        correct = sum(r[tag + '_correct'] for r in rows)
        formatted = sum(r[tag + '_valid_format'] for r in rows)
        if (raw['questions'], raw['correct'], raw['format_failures']) != (count, correct, count - formatted):
            raise ValueError(f'Invalid summary for {tag}')
        common_prefix, frequency = prefixes.most_common(1)[0]
        summary.append(dict(checkpoint=tag, puzzles=count, correct=correct, valid_format=formatted,
                            parsed_roles=sum(bool(r[tag + '_roles']) for r in rows),
                            strict_format=sum(r[tag + '_strict_format'] for r in rows),
                            strict_correct=sum(r[tag + '_strict_format'] * r[tag + '_correct'] for r in rows),
                            mean_output_tokens=raw['mean_output_tokens'], cap_hit_rate=raw['cap_hit_rate'],
                            # When all prefixes are unique, none represents a repeated response pattern.
                            most_common_answer_prefix=common_prefix if frequency > 1 else '', prefix_count=frequency,
                            scores_sha256=sha256_file(folder / 'scores.jsonl'),
                            generations_sha256=sha256_file(folder / 'generations.jsonl'),
                            **shuffled_roles(rows, tag)))
        for accepted in (True, False):
            subset = [r for r in rows if bool(r['base_roles']) == accepted]
            cohorts.append(dict(checkpoint=tag, base_roles_parsed=accepted, puzzles=len(subset),
                                correct=sum(r[tag + '_correct'] for r in subset),
                                repairs=sum(r[tag + '_correct'] and not r['base_correct'] for r in subset),
                                regressions=sum(r['base_correct'] and not r[tag + '_correct'] for r in subset)))
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / 'ordinary-checkpoints.tsv', summary)
    write_table(output / 'base-parsing-cohorts.tsv', cohorts)
    write_table(output / 'puzzle-outcomes.tsv', list(items.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('eval_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--size', choices=('4b', '8b'), default='4b')
    args = parser.parse_args()
    analyze(args.eval_dir, args.output, args.size)
