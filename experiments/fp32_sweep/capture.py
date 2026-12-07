"""Capture the DDP-reduced, clipped first GRPO gradient and its training input metric."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import TrainerCallback

from relex_replication import train
from relex_replication.input_aware_muon import InputAwareMuon


class Capture(TrainerCallback):
    def __init__(self, dest):
        self.dest = dest

    def on_optimizer_step(self, args, state, control, *, model, optimizer, **kwargs):
        if not state.is_world_process_zero or state.global_step != 0:
            return
        # Transformers calls this after optimizer.step and before model.zero_grad.
        opt = getattr(optimizer, 'optimizer', optimizer)
        if not isinstance(opt, InputAwareMuon):
            raise TypeError(type(opt))
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model = model.module
        names = {p: name for name, p in model.named_parameters()}
        self.dest.mkdir(parents=True, exist_ok=True)
        rows = {}
        digest = hashlib.sha256()
        for group in opt.param_groups:
            for p in group['params']:
                name = names[p]
                if p.grad is None:
                    raise ValueError(f'missing first gradient for {name}')
                grad = p.grad.detach().cpu().contiguous()
                digest.update(name.encode() + b'\0')
                digest.update(grad.view(torch.uint8).numpy())
                tensors = {'grad': grad}
                if group['iam']:
                    tensors['L'] = opt.state[p]['factor'].detach().cpu().contiguous()
                save_file(tensors, self.dest / f'{name}.safetensors')
                rows[name] = {'hidden': group['iam'], 'lr': group['lr'], 'decay': group['weight_decay']}
        manifest = {'parameters': rows, 'gradient_sha256': digest.hexdigest(), 'world_size': args.world_size,
                    'eps': args.adam_epsilon, 'damping': opt.param_groups[0]['damping']}
        tmp = self.dest / 'capture.pending'
        tmp.write_text(json.dumps(manifest, indent=2) + '\n')
        tmp.replace(self.dest / 'capture.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', type=Path, required=True)
    args, rest = parser.parse_known_args()
    train.main(rest, callbacks=[Capture(args.capture)])
