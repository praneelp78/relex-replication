"""Score paired differences on exactly the same MATH question IDs."""
import argparse
import csv
import json
import os
from pathlib import Path

from experiments.fp32_sweep.directions import ARMS, RADII


def compare(results, require_all=False):
    rows = []
    for radius in RADII:
        files = [results / a / str(radius) for a in ARMS]
        if not all((p / 'summary.json').exists() for p in files):
            continue
        answers = []
        for p in files:
            scores = [json.loads(line) for line in (p/'scores.jsonl').read_text().splitlines()]
            mapped = {r['question_id']: r['correct'] for r in scores}
            summary = json.loads((p/'summary.json').read_text())
            if len(mapped) != len(scores) or len(mapped) != 5000 or sum(mapped.values()) != summary['correct']:
                raise ValueError(f'inconsistent MATH scores at {p}')
            answers.append(mapped)
        a, b = answers
        if a.keys() != b.keys():
            raise ValueError('different question IDs across optimizers')
        distances = [next(r['served_rms'] for r in json.loads((results/f'{arm}-distances.json').read_text())
                          if r['radius_multiple'] == radius) for arm in ARMS]
        rows.append(dict(radius=radius, questions=len(a), muon_rms=distances[0], input_aware_rms=distances[1],
                         muon_accuracy=sum(a.values())/len(a), input_aware_accuracy=sum(b.values())/len(b),
                         difference_pp=100*(sum(b.values())-sum(a.values()))/len(a),
                         muon_only=sum(a[k] and not b[k] for k in a),
                         input_aware_only=sum(b[k] and not a[k] for k in a)))
    if require_all and len(rows) != len(RADII):
        raise ValueError('incomplete score grid')
    if rows:
        tmp = results / f'.comparison-{os.getpid()}.tsv'
        with tmp.open('w') as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], delimiter='\t')
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(results / 'comparison.tsv')
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--require-all', action='store_true')
    a = p.parse_args()
    print(compare(a.results, a.require_all))
