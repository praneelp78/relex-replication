"""Pool matrix-wise path measurements before computing cosines, norm ratios and rounding terms."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path


FIRST_MLP = {'model.layers.0.mlp.up_proj.weight', 'model.layers.0.mlp.gate_proj.weight'}


def summarize(layers, scope):
    def total(column):
        return math.fsum(float(row[column]) for row in layers)

    ma, mb = total('master_prior_sq'), total('master_interval_sq')
    pa, pb = total('policy_prior_sq'), total('policy_interval_sq')
    mm = total('master_prior_interval_dot')
    pp = total('policy_prior_interval_dot')
    mp = total('master_prior_policy_interval_dot')
    pm = total('policy_prior_master_interval_dot')
    same_interval = total('interval_master_policy_dot')
    policy_scale = math.sqrt(pa * pb)
    row = layers[0]
    result = {key: row[key] for key in ('start_checkpoint', 'end_checkpoint', 'geometry', 'metric_update', 'probes', 'seed')}
    result.update(scope=scope, matrices=len(layers), master_prior_cosine=mm / math.sqrt(ma * mb),
                  policy_prior_cosine=pp / policy_scale, interval_master_policy_cosine=same_interval / math.sqrt(mb * pb),
                  policy_to_master_interval_rms=math.sqrt(pb / mb),
                  rounding_difference_to_policy_interval_rms=math.sqrt(max(0.0, pb + mb - 2 * same_interval) / pb),
                  master_interval_squared_norm=mb, policy_interval_squared_norm=pb,
                  master_negative_matrices=sum(float(r['master_prior_interval_dot']) < 0 for r in layers),
                  policy_negative_matrices=sum(float(r['policy_prior_interval_dot']) < 0 for r in layers),
                  elements=sum(int(r['elements']) for r in layers),
                  master_elements_changed=sum(int(r['master_changed']) for r in layers),
                  policy_elements_changed=sum(int(r['policy_changed']) for r in layers))
    if 'master_boundary_interval_sq' in row:
        result['master_middle_policy_end_cosine'] = None
        result['policy_middle_master_end_cosine'] = None
        if row['master_boundary_interval_sq'] != '':
            mixed_sq = total('master_boundary_interval_sq')
            mixed_dot = total('master_boundary_prior_interval_dot')
            result['master_middle_policy_end_cosine'] = mixed_dot / math.sqrt(ma * mixed_sq)
            # e = policy_middle - master_middle. With the opposite substitution,
            # the prior ends at policy_middle and the interval is master_interval - e.
            error_sq = mixed_sq - pb - 2 * (pp - mp)
            prior_master_by_error = mixed_dot - mp
            interval_sq = mb - 2 * (pm - mm) + error_sq
            result['policy_middle_master_end_cosine'] = (pm - prior_master_by_error - error_sq) / math.sqrt(pa * interval_sq)
    # Let R = policy - master. Expand <prior master + prior R, later master + later R>.
    result.update(master_dot_on_policy_scale=mm / policy_scale, prior_rounding_by_master_interval=(pm - mm) / policy_scale,
                  master_prior_by_interval_rounding=(mp - mm) / policy_scale,
                  prior_rounding_by_interval_rounding=(pp - pm - mp + mm) / policy_scale)
    return result


def collect(paths):
    seen = set()
    for path in paths:
        with path.open() as stream:
            rows = list(csv.DictReader(stream, delimiter='\t'))
        measurements = defaultdict(list)
        for row in rows:
            key = tuple(row[field] for field in ('start_checkpoint', 'end_checkpoint', 'metric_update', 'probes', 'seed'))
            measurements[key].append(row)
        if not measurements or seen.intersection(measurements):
            raise ValueError(f'Empty or duplicated measurement in {path}')
        seen.update(measurements)
        for measured in measurements.values():
            weights = [r for r in measured if r['geometry'] == 'weights']
            outputs = [r for r in measured if r['geometry'] == 'layer_outputs']
            names = [r['weight'] for r in weights]
            if (len(weights) + len(outputs) != len(measured) or not weights or len(set(names)) != len(weights) or
                    names != [r['weight'] for r in outputs]):
                raise ValueError(f'Inconsistent matrix names in {path}')
            for layers in (weights, outputs):
                yield summarize(layers, 'all')
                first = [r for r in layers if r['weight'] in FIRST_MLP]
                other = [r for r in layers if r['weight'] not in FIRST_MLP]
                if len(first) == len(FIRST_MLP) and other:
                    yield summarize(first, 'first_mlp_gate_up')
                    yield summarize(other, 'other_hidden')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path, nargs='+')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    results = list(collect(args.inputs))
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
