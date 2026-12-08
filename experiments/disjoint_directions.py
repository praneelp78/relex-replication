"""Compare checkpoint movements with and without a shared endpoint on the same inputs."""
import argparse
import csv
import math
from pathlib import Path


def compare(ab, bc, ac, precision):
    """A, B and C denote displacements from the same base, in checkpoint order."""
    def field(row, key):
        return float(row[f'{precision}_{key}'])

    a2, b2 = field(ab, 'prior_sq'), field(bc, 'prior_sq')
    ab2, bc2, ac2 = (field(row, 'interval_sq') for row in (ab, bc, ac))
    a_ab = field(ab, 'prior_interval_dot')
    b_bc = field(bc, 'prior_interval_dot')
    a_bc = field(ac, 'prior_interval_dot') - a_ab
    ab_bc = (ac2 - ab2 - bc2) / 2
    # The long interval supplies two independent inner products. Their identity
    # allows for the float32 layer projections performed before float64 reduction.
    scale = math.sqrt(b2 * bc2)
    if not (math.isclose(a2, field(ac, 'prior_sq'), rel_tol=1e-10) and
            abs(a_bc + ab_bc - b_bc) <= 1e-5 * scale):
        raise ValueError('Checkpoint measurements violate the inner-product identity')
    return a_bc, ab_bc, a2, b2, ab2, bc2, b_bc


def analyze(paths, checkpoints):
    a, b, c = checkpoints
    if not a < b < c:
        raise ValueError('Checkpoints must be in increasing order')
    edges = ((a, b), (b, c), (a, c))
    groups = {}
    for path in paths:
        with path.open() as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                edge = int(row['start_checkpoint']), int(row['end_checkpoint'])
                if edge not in edges:
                    continue
                key = (row['geometry'], int(row['metric_update']), int(row['probes']), int(row['seed']))
                layers = groups.setdefault(key, {}).setdefault(edge, {})
                if row['weight'] in layers:
                    raise ValueError(f'Duplicate matrix {row["weight"]} for {key} at {edge}')
                layers[row['weight']] = row
    for key, observed in sorted(groups.items()):
        # The bridge measurement determines which input metrics and probes to test.
        if (a, c) not in observed:
            continue
        ab, bc, ac = (observed[edge] for edge in edges)
        if ab.keys() != bc.keys() or ab.keys() != ac.keys():
            raise ValueError(f'Inconsistent matrix sets for {key}')
        for precision in ('master', 'policy'):
            products = [compare(ab[w], bc[w], ac[w], precision) for w in sorted(ac)]
            a_bc, ab_bc, a2, b2, ab2, bc2, b_bc = map(math.fsum, zip(*products))
            yield dict(early_end=a, late_start=b, late_end=c, geometry=key[0],
                       metric_update=key[1], probes=key[2], seed=key[3], precision=precision,
                       matrices=len(products), disjoint_cosine=a_bc / math.sqrt(a2 * bc2),
                       shared_endpoint_cosine=b_bc / math.sqrt(b2 * bc2),
                       adjacent_increments_cosine=ab_bc / math.sqrt(ab2 * bc2),
                       disjoint_negative_matrices=sum(row[0] < 0 for row in products))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--checkpoints', type=int, nargs=3, required=True, metavar=('A', 'B', 'C'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = list(analyze(args.inputs, args.checkpoints))
    if not rows:
        parser.error('No complete checkpoint comparison')
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
