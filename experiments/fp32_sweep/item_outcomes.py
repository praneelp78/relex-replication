"""Summarize gains and regressions against the same base completions at each radius."""
import argparse
import csv
import json
from pathlib import Path

from experiments.fp32_sweep.directions import ARMS, RADII
from relex_replication.analyze import COHORTS, cohort, is_heavy_repetition, load
from relex_replication.data import sha256_file


def write_tsv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(base, results, output, radii=RADII):
    base_gens, base_scores = load(base)
    base_config = json.loads((base / 'evaluation.json').read_text())['config']
    ids = [s['question_id'] for s in base_scores]
    gold = [s['gold_answer'] for s in base_scores]
    if len(set(ids)) != 5000 or len(ids) != 5000 or [g['question_id'] for g in base_gens] != ids:
        raise ValueError('Incomplete or mismatched base items')
    items = [dict(question_id=i, base_correct=int(s['correct']), base_behavior=cohort(g))
             for i, s, g in zip(ids, base_scores, base_gens, strict=True)]
    summaries, sources = [], []
    for radius in radii:
        for arm in ARMS:
            folder = results / arm / str(radius)
            gens, scores = load(folder)
            manifest = json.loads((folder / 'evaluation.json').read_text())
            headline = json.loads((folder / 'summary.json').read_text())
            if (manifest['config'] != base_config or manifest['env'] != 'math'
                    or [s['gold_answer'] for s in scores] != gold
                    or any([r['question_id'] for r in rows] != ids for rows in (gens, scores))):
                raise ValueError(f'Base and evaluated checkpoint disagree on items or recipe at {folder}')
            groups = {g: dict(radius=radius, optimizer=arm, base_behavior=g, questions=0, repairs=0,
                              regressions=0, correct=0, heavy_repetition=0, cap_hits=0) for g in COHORTS}
            for item, score, generation in zip(items, scores, gens, strict=True):
                correct = score['correct']
                row = groups[item['base_behavior']]
                row['questions'] += 1
                row['correct'] += correct
                row['repairs'] += correct and not item['base_correct']
                row['regressions'] += not correct and item['base_correct']
                row['heavy_repetition'] += is_heavy_repetition(generation['response'])
                row['cap_hits'] += (generation['finish_reason'] == 'length'
                                    and generation['output_tokens'] >= generation['output_cap'])
                item[f'{arm}_{radius}_correct'] = int(correct)
            if (sum(r['correct'] for r in groups.values()) != headline['correct']
                    or sum(r['cap_hits'] for r in groups.values()) != round(len(ids) * headline['cap_hit_rate'])):
                raise ValueError(f'Item totals disagree with evaluation at {folder}')
            summaries.extend(groups.values())
            sources.append(dict(radius=radius, optimizer=arm, model=manifest['model']['files'],
                                summary=headline, scores_sha256=sha256_file(folder / 'scores.jsonl'),
                                generations_sha256=sha256_file(folder / 'generations.jsonl')))
    output.mkdir(parents=True, exist_ok=True)
    write_tsv(output / 'item-outcomes.tsv', items)
    write_tsv(output / 'base-behavior.tsv', summaries)
    (output / 'evaluations.json').write_text(json.dumps(sources, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'results', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--radii', nargs='+', type=float, choices=RADII, default=RADII)
    args = p.parse_args()
    summarize(args.base, args.results, args.output, args.radii)
