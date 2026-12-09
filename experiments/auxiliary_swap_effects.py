"""Pair archived and reconstructed weight-group interventions on the same 5,000 MATH items."""
import argparse
import csv
import json
from pathlib import Path

from experiments.auxiliary_swap import PARENT_SHA256
from experiments.first_mlp_effects import effects, load_outcomes
from relex_replication.data import sha256_file


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(archived, reconstructed, hybrids, output):
    receipt = json.loads((hybrids / 'checkpoints.json').read_text())
    if receipt['parent_weights'] != PARENT_SHA256 or len(set(receipt['auxiliary_names'])) != 142:
        raise ValueError('Unexpected parents or swapped tensors')
    parents = dict(archived=archived, reconstructed=reconstructed)
    reference = None
    rows, cells, item_rows = [], [], {}
    for hidden in parents:
        for aux in parents:
            name = f'hidden-{hidden}-aux-{aux}'
            folder = parents[hidden] if hidden == aux else hybrids / name
            digest = PARENT_SHA256[hidden] if hidden == aux else receipt['hybrid_weights'][name]
            recipe, gold, outcomes = load_outcomes(folder, digest, repetition=True)
            if reference is None:
                reference = recipe, gold
                item_rows = {i: dict(question_id=i) for i in sorted(gold)}
            elif reference != (recipe, gold):
                raise ValueError(f'Mismatched evaluation assets, questions or gold answers at {folder}')
            for i, row in item_rows.items():
                for metric, values in outcomes.items():
                    row[f'{name}_{metric}'] = int(values[i])
            rows.append(dict(hidden=hidden, auxiliary=aux, questions=len(gold),
                             **{metric+'_count': sum(val.values()) for metric, val in outcomes.items()},
                             model_sha256=digest, scores_sha256=sha256_file(folder/'scores.jsonl'),
                             generations_sha256=sha256_file(folder/'generations.jsonl')))
            cells.append(outcomes)
    contrasts = ('aux_at_archived_hidden', 'aux_at_reconstructed_hidden', 'hidden_at_archived_aux',
                 'hidden_at_reconstructed_aux', 'interaction')
    comparisons = []
    for metric in cells[0]:
        matched = [[cell[metric][i] for i in item_rows] for cell in cells]
        comparisons.extend(dict(metric=metric, **r) for r in effects(matched, contrasts))
    output.mkdir(exist_ok=True, parents=True)
    write(output / 'checkpoints.tsv', rows)
    write(output / 'paired-effects.tsv', comparisons)
    write(output / 'item-outcomes.tsv', list(item_rows.values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('archived', 'reconstructed', 'hybrids', 'output'):
        p.add_argument('--' + arg, type=Path, required=True)
    args = p.parse_args()
    summarize(args.archived, args.reconstructed, args.hybrids, args.output)
