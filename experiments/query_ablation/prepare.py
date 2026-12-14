"""Bind a control and two interventions to identical underlying policy files."""
import argparse
import json
import os
from pathlib import Path
import shutil

from relex_replication.data import sha256_file


def prepare(run, evaluations, parts, destination):
    for step in (100, 500):
        source = run / f'trajectory/global_step_{step}'
        expected = json.loads((evaluations / f'raw-{step}' / 'evaluation.json').read_text())['model']['files']
        if 'model.safetensors' not in expected or any(sha256_file(source / k) != v for k, v in expected.items()):
            raise ValueError(f'Policy {step} differs from the evaluated checkpoint')
        config = json.loads((source / 'config.json').read_text())
        if config['architectures'] != ['Qwen3ForCausalLM']:
            raise ValueError('Expected Qwen3')
        for fraction in (0, 50, 25):
            root = destination / f'step-{step}-remove-{fraction}'
            root.mkdir(parents=True, exist_ok=False)
            for name in expected:
                if name == 'model.safetensors':
                    # Keep the exact weights through intermediate trajectory compaction.
                    os.link(source / name, root / name)
                elif name != 'config.json':
                    shutil.copy2(source / name, root / name)
            component = (parts / f'low{fraction or 50}.pt').resolve(strict=True)
            config['architectures'] = ['ReplayQwen3ForCausalLM']
            config['query_ablation'] = dict(fraction=fraction, component=str(component), sha256=sha256_file(component))
            (root / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
            print(root, expected['model.safetensors'], config['query_ablation'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'evaluations', 'parts', 'destination'):
        p.add_argument(arg, type=Path)
    prepare(**vars(p.parse_args()))
