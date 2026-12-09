"""Score paired differences on exactly the same MATH question IDs."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

from experiments.fp32_sweep.directions import ARMS, RADII, REFERENCE_RMS
from relex_replication.data import read_jsonl


def load_evaluation(folder, audited):
    scores = read_jsonl(folder / 'scores.jsonl')
    mapped = {r['question_id']: r['correct'] for r in scores}
    summary = json.loads((folder / 'summary.json').read_text())
    if (len(mapped) != len(scores) or len(mapped) != 5000 or summary['questions'] != len(mapped)
            or any(type(v) is not bool for v in mapped.values())
            or sum(mapped.values()) != summary['correct']
            or not math.isclose(sum(mapped.values()) / len(mapped), summary['accuracy'])):
        raise ValueError(f'Inconsistent MATH scores at {folder}')
    manifest = json.loads((folder / 'evaluation.json').read_text())
    assets = manifest['model']['files']
    if manifest['env'] != 'math' or summary['env'] != 'math':
        raise ValueError(f'Incorrect evaluation environment at {folder}')
    if audited is not None:
        expected = {n: h for n, h in audited.items() if n.endswith(('.json', '.safetensors'))}
        if expected != assets:
            raise ValueError(f'Evaluation checkpoint hash mismatch at {folder}')
    recipe = (manifest['config'], {n: h for n, h in assets.items() if n.endswith('.json')},
              {r['question_id']: r['gold_answer'] for r in scores})
    return mapped, recipe


def served_distance(results, arm, radius):
    path = results / f'{arm}-distances.json'
    rows = json.loads(path.read_text())
    distance, = [r for r in rows if r['radius_multiple'] == radius]
    target = radius * REFERENCE_RMS
    if (distance['arm'] != arm or distance['shared_aux_multiplier'] != 1000 * radius
            or not math.isclose(distance['target_rms'], target)
            or not abs(distance['served_rms'] / target - 1) <= 0.0025):
        raise ValueError(f'Distance or auxiliary scale disagrees with design for {arm} at {radius}')
    return distance['served_rms']


def compare(results, require_all=False):
    rows = []
    reference = None
    expected_files = {}
    audit_path = results / 'checkpoint-audit.json'
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        geometry = json.loads((results / 'geometry.json').read_text())
        if geometry['gradient_sha256'] != audit['gradient_sha256']:
            raise ValueError('Gradient fingerprint differs between geometry and checkpoint audit')
        expected_files = {r['radius']: r['model_files'] for r in audit['pairs']}
        if require_all and set(expected_files) != set(RADII):
            raise ValueError('Checkpoint audit is missing a planned radius')
    for radius in RADII:
        files = [results / a / str(radius) for a in ARMS]
        if not all((p / 'summary.json').exists() for p in files):
            continue
        answers, distances = [], []
        for arm, folder in zip(ARMS, files, strict=True):
            audited = expected_files[radius][arm] if expected_files else None
            mapped, recipe = load_evaluation(folder, audited)
            if reference is None:
                reference = recipe
            elif recipe != reference:
                raise ValueError(f'Evaluation recipe, assets, question IDs or gold labels differ at {folder}')
            distances.append(served_distance(results, arm, radius))
            answers.append(mapped)
        a, b = answers
        muon_only = sum(a[k] and not b[k] for k in a)
        aware_only = sum(b[k] and not a[k] for k in a)
        n = len(a)
        effect = (aware_only - muon_only) / n
        se = math.sqrt(((aware_only + muon_only) / n - effect**2) / (n - 1))
        rows.append(dict(radius=radius, questions=len(a), muon_rms=distances[0], input_aware_rms=distances[1],
                         muon_accuracy=sum(a.values())/len(a), input_aware_accuracy=sum(b.values())/len(b),
                         difference_pp=100*effect, muon_only=muon_only, input_aware_only=aware_only,
                         paired_ci95_low_pp=100*(effect-1.96*se), paired_ci95_high_pp=100*(effect+1.96*se)))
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
