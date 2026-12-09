"""Fit the multiplier to the evaluated checkpoint's activation RMS after the single serving cast."""
import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from experiments.fp32_sweep.directions import ARMS, RADII, REFERENCE_RMS
from relex_replication.extrapolate import TensorStore, copy_ancillary


def served_weight(base, direction, multiplier):
    return torch.add(base.float(), direction, alpha=multiplier).bfloat16()


def calibrate(measure, target, linear_scale, tol=0.0025):
    lo, hi = 0.0, None
    scale = linear_scale
    for _ in range(32):
        achieved = measure(scale)
        if not math.isfinite(achieved):
            raise FloatingPointError('nonfinite activation distance')
        if abs(achieved / target - 1) <= tol:
            return scale, achieved
        if achieved < target:
            lo = scale
        else:
            hi = scale
        scale = (lo + hi) / 2 if hi is not None else scale * 2
    raise ValueError(f'could not match {target}, last measured {achieved}')


@torch.no_grad()
def build(base_path, capture, directions, output, arm, device='cuda', *, round_first=False):
    meta = json.loads((capture / 'capture.json').read_text())
    geo = json.loads((directions / 'geometry.json').read_text())
    if geo['gradient_sha256'] != meta['gradient_sha256']:
        raise ValueError('directions and input metrics belong to different gradients')
    base = TensorStore(base_path)
    hidden, auxiliary = {}, {}
    for name, cfg in meta['parameters'].items():
        original = base.read_block(name, 0, base.shape(name)[0]).to(device)
        update = load_file(directions / f'{name}.safetensors')
        if cfg['hidden']:
            L = load_file(capture / f'{name}.safetensors')['L'].to(device)
            direction = update[arm].to(device)
            if round_first:
                if original.dtype != torch.bfloat16:
                    raise ValueError('The rounding control requires a BF16 base policy')
                direction = served_weight(original, direction, 1).float() - original.float()
            hidden[name] = (original, direction, L)
        else:
            auxiliary[name] = (original, update['shared'].to(device))

    def distance(scale):
        energy = torch.zeros((), device=device, dtype=torch.float64)
        for original, delta, L in hidden.values():
            moved = served_weight(original, delta, scale).float() - original.float()
            energy += torch.linalg.vector_norm(moved @ L, dtype=torch.float64).square()
        return (energy / geo['output_dims']).sqrt().item()

    out = []
    one_step = distance(1.0) if round_first else geo['activation'][arm + '_rms']
    if not one_step > 0:
        raise ValueError('The hidden direction has zero or invalid activation distance')
    for mult in ((1.0,) if round_first else RADII):
        target = mult * REFERENCE_RMS
        scale, achieved = calibrate(distance, target, target / one_step)
        dest = output / arm / str(mult)
        dest.mkdir(parents=True, exist_ok=True)
        copy_ancillary(base_path, dest)
        for shard in sorted(set(base.files.values())):
            tensors = {}
            for name in base.names:
                if base.files[name] != shard:
                    continue
                if name in hidden:
                    w, d, _ = hidden[name]
                    tensors[name] = served_weight(w, d, scale).cpu().contiguous()
                else:
                    w, d = auxiliary[name]
                    tensors[name] = served_weight(w, d, 1000 * mult).cpu().contiguous()
            save_file(tensors, dest / shard.name, metadata={'format': 'pt'})
        out.append({'arm': arm, 'radius_multiple': mult, 'target_rms': target, 'hidden_multiplier': scale,
                    'fp32_rms_before_cast': scale * one_step, 'served_rms': achieved,
                    'shared_aux_multiplier': 1000 * mult})
        if round_first:
            out[-1]['hidden_step_rounded_before_scaling'] = True
        print(out[-1], flush=True)
    (output / arm / 'distances.json').write_text(json.dumps(out, indent=2) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'capture', 'directions', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--round-first', action='store_true',
                        help='Central-radius control: round only the hidden unit step to BF16 before scaling')
    args = parser.parse_args(argv)
    torch.set_float32_matmul_precision('highest')
    build(args.base, args.capture, args.directions, args.output, args.arm, args.device, round_first=args.round_first)


if __name__ == '__main__':
    main()
