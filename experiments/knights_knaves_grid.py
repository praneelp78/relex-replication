"""Regrade the Knights and Knaves grid and compare checkpoints on identical puzzles."""
import argparse
import json
import math
from pathlib import Path

from experiments.evaluate_grid import variants
from experiments.knights_knaves_outcomes import ordinary_checkpoints, write_table
from experiments.paired_results import records
from relex_replication.analyze import compare, load
from relex_replication.data import CONFIGS, load_config, sha256_file
from relex_replication.envs import KnightsKnaves


def paired_counts(scores, reference):
    gains = sum(row['correct'] and not reference[k]['correct'] for k, row in scores.items())
    losses = sum(not row['correct'] and reference[k]['correct'] for k, row in scores.items())
    n = len(scores)
    delta = (gains - losses) / n
    se = math.sqrt(((gains + losses) / n - delta**2) / (n - 1))
    return dict(repairs=gains, regressions=losses, difference_pp=100 * delta,
                paired_95_lo=100 * (delta - 1.96 * se), paired_95_hi=100 * (delta + 1.96 * se))


def summarize(root, size='4b'):
    config = load_config(CONFIGS / f'qwen3_{size}.json', 'kk')
    env = KnightsKnaves()
    gold = {row['question_id']: row for row in env.test_rows(config)}
    names = [name for name, _, _ in variants(size, 'kk')]
    references = ordinary_checkpoints(size)
    all_scores = {name: records(root / name / 'scores.jsonl') for name in names}
    base = load(root / 'base')
    # Logic-RL assigns -0.5 to a complete, incorrect role assignment and +3 to an exact match.
    base_parsed = {k for k, score in all_scores['base'].items() if score['reward'] in (-0.5, 3.0)}
    rows = []
    for name, scores in all_scores.items():
        folder = root / name
        gens = records(folder / 'generations.jsonl')
        identity = json.loads((folder / 'evaluation.json').read_text())
        summary = json.loads((folder / 'summary.json').read_text())
        if (gold.keys() != scores.keys() or scores.keys() != gens.keys() or identity['config'] != config
                or identity['env'] != 'kk' or summary['env'] != 'kk'
                or not any(f.endswith('.safetensors') for f in identity['model']['files'])):
            raise ValueError(f'Inconsistent inputs at {folder}')
        for key, question in gold.items():
            graded = env.score(question, gens[key]['response'])
            if any(scores[key][field] != value for field, value in graded.items()):
                raise ValueError(f'Saved score differs from pinned grader for {name}/{key}')
        n = len(scores)
        correct = sum(s['correct'] for s in scores.values())
        failed = sum(not s['format_valid'] for s in scores.values())
        cap_rate = sum(g['finish_reason'] == 'length' and g['output_tokens'] >= g['output_cap']
                       for g in gens.values()) / n
        mean_tokens = sum(g['output_tokens'] for g in gens.values()) / n
        if ((n, correct, failed) != (summary['questions'], summary['correct'], summary['format_failures'])
                or not math.isclose(summary['accuracy'], correct / n)
                or not math.isclose(summary['cap_hit_rate'], cap_rate)
                or not math.isclose(summary['mean_output_tokens'], mean_tokens)):
            raise ValueError(f'Summary differs from regraded generations for {name}')
        target = list(gens.values()), list(scores.values())
        if name != 'base' and compare(base, target) != json.loads((folder / 'repairs.json').read_text()):
            raise ValueError(f'Paired outcomes differ from the stored comparison for {name}')
        parsed = sum(s['reward'] in (-0.5, 3.0) for s in scores.values())
        on_parsed = sum(scores[k]['correct'] for k in base_parsed)
        row = dict(setting=name, correct=correct, puzzles=n, accuracy_pct=100 * correct / n,
                   format_failures=failed, parsed_assignments=parsed,
                   correct_among_parsed_pct=100 * correct / parsed if parsed else None,
                   correct_on_base_parseable=on_parsed, correct_on_base_unparseable=correct - on_parsed,
                   mean_held_out_reward=sum(s['reward'] for s in scores.values()) / n,
                   cap_hit_pct=100 * cap_rate, mean_output_tokens=mean_tokens)
        for ref in references:
            row.update({f'{ref}_{field}': v for field, v in paired_counts(scores, all_scores[ref]).items()})
        for file in ('scores.jsonl', 'generations.jsonl', 'evaluation.json'):
            row[f'{Path(file).stem}_sha256'] = sha256_file(folder / file)
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('eval_dir', type=Path)
    parser.add_argument('output_tsv', type=Path)
    parser.add_argument('--size', choices=('4b', '8b'), default='4b')
    args = parser.parse_args()
    write_table(args.output_tsv, summarize(args.eval_dir, args.size))
