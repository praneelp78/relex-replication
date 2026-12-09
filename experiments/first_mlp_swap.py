"""Swap the first MLP gate and up matrices between two ordinary Qwen GRPO checkpoints."""
import argparse
import filecmp
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file


SWAPPED = {'model.layers.0.mlp.gate_proj.weight', 'model.layers.0.mlp.up_proj.weight'}
MODEL = 'model.safetensors'


def build(recipient, donor, output, swapped=SWAPPED):
    for checkpoint in (recipient, donor):
        if [p.name for p in checkpoint.glob('*.safetensors')] != [MODEL]:
            raise ValueError(f'Expected a single {MODEL} in {checkpoint}')
    if not filecmp.cmp(recipient / 'config.json', donor / 'config.json', shallow=False):
        raise ValueError('The source model configs differ')
    other = load_file(donor / MODEL)
    expected = load_file(recipient / MODEL)
    if expected.keys() != other.keys() or not swapped or not swapped <= expected.keys():
        raise ValueError('Incompatible checkpoint keys')
    for name in swapped:
        if expected[name].shape != other[name].shape or expected[name].dtype != other[name].dtype:
            raise ValueError(f'Incompatible source weights for {name}')
        expected[name] = other[name]
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.resolve() in (recipient.resolve(), donor.resolve()):
        raise ValueError('Output must differ from both sources')
    assets = [p for p in recipient.iterdir() if p.suffix in {'.json', '.jinja', '.model', '.txt'}]

    def verify(path):
        for p in assets:
            if not filecmp.cmp(p, path / p.name, shallow=False):
                raise ValueError(f'Hybrid asset mismatch at {p.name}')
        actual = load_file(path / MODEL)
        if actual.keys() != expected.keys():
            raise ValueError('Hybrid checkpoint has a different set of parameter names')
        for name, value in expected.items():
            saved = actual[name]
            if saved.dtype != value.dtype or saved.shape != value.shape or not torch.equal(saved, value):
                raise ValueError(f'Hybrid weight mismatch at {name}')

    if output.exists():
        verify(output)
        return
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'checkpoint'
        stage.mkdir()
        for p in assets:
            shutil.copyfile(p, stage / p.name)
        save_file(expected, stage / MODEL, metadata={'format': 'pt'})
        verify(stage)
        stage.rename(output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('recipient', 'donor', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    build(args.recipient, args.donor, args.output)
