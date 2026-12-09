"""Audit an ordinary GRPO checkpoint and its retained trainer history on CPU."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch

from relex_replication.extrapolate import TensorStore, blocks

METRICS = ('loss', 'grad_norm', 'reward', 'kl', 'entropy', 'clip_ratio/region_mean',
           'completions/mean_length', 'completions/clipped_ratio', 'frac_reward_zero_std', 'learning_rate')


def count_nonfinite(tensor):
    lo, hi = torch.aminmax(tensor)
    if math.isfinite(lo.item()) and math.isfinite(hi.item()):
        return 0
    return tensor.numel() - torch.isfinite(tensor).sum().item()


def audit(run, step):
    checkpoint = run / 'resume' / f'checkpoint-{step}'
    trainer = json.loads((checkpoint / 'trainer_state.json').read_text())
    steps = [row for row in trainer['log_history'] if 'grad_norm' in row]
    metrics = METRICS
    if steps and all('kl' not in row for row in steps):
        config = json.loads((run / 'run.json').read_text())['config']['training']['grpo']
        if config['beta'] != 0:
            raise ValueError('Expected KL metrics when the KL penalty is active')
        metrics = tuple(key for key in METRICS if key != 'kl')
    history = [{k: row[k] for k in ('step', *metrics)} for row in steps]
    if trainer['global_step'] != step or [row['step'] for row in history] != list(range(1, step + 1)):
        raise ValueError('Expected a complete per-update training history through the requested checkpoint')
    base, trained = TensorStore(run / 'base_model'), TensorStore(checkpoint)
    if base.meta != trained.meta:
        raise ValueError('Base and checkpoint tensor names, shapes or dtypes differ')
    elements = changed = nonfinite = 0
    sum_squared_delta = sum_squared_base = 0.
    for name in trained.names:
        for start, end, _, _ in blocks(trained.shape(name)):
            initial = base.read_block(name, start, end).float()
            final = trained.read_block(name, start, end).float()
            nonfinite += count_nonfinite(final)
            delta = final - initial
            elements += final.numel()
            changed += torch.count_nonzero(delta).item()
            sum_squared_delta += delta.square().sum(dtype=torch.float64).item()
            sum_squared_base += initial.square().sum(dtype=torch.float64).item()
    saved = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=True, mmap=True)
    counts, sizes, bad = Counter(), Counter(), Counter()
    min_diagonal = None
    invalid_diagonals = 0
    for state in saved['state'].values():
        for key, tensor in state.items():
            if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
                counts[key] += 1
                sizes[key] += tensor.numel()
                bad[key] += count_nonfinite(tensor)
                if key == 'factor':
                    value = tensor.diagonal().min().item()
                    if not math.isfinite(value) or value <= 0:
                        invalid_diagonals += 1
                    else:
                        min_diagonal = value if min_diagonal is None else min(min_diagonal, value)
    bad_metrics = [[row['step'], key] for row in history for key in metrics if not math.isfinite(row[key])]
    for bad_step, key in bad_metrics:
        history[bad_step - 1][key] = None
    return {'step': step, 'model_tensors': len(trained.names), 'model_elements': elements,
            'nonfinite_model_elements': nonfinite, 'changed_model_elements': changed,
            'relative_weight_displacement': math.sqrt(sum_squared_delta / sum_squared_base)
            if not nonfinite and sum_squared_base > 0 else None,
            'optimizer_tensor_counts': dict(counts), 'optimizer_elements': dict(sizes),
            'nonfinite_optimizer_elements': dict(bad), 'minimum_factor_diagonal': min_diagonal,
            'invalid_factor_diagonals': invalid_diagonals,
            'nonfinite_training_metrics': bad_metrics, 'history': history}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(json.dumps(audit(args.run, args.step), indent=2, allow_nan=False) + '\n')
