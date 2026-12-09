"""Cross the hidden and auxiliary weights of the archived and reconstructed IAM extrapolations."""
import argparse
import filecmp
import json
from pathlib import Path

from safetensors import safe_open

from experiments.first_mlp_swap import MODEL, build
from relex_replication.data import sha256_file

PARENT_SHA256 = dict(archived='0dd36c1c67664026a9cbd0cfeaa948a80fa5da3a24f1a0dcc652585624531629',
                     reconstructed='00802750bd856ea1516fab5a1ca02fec3e4d99a54052e917300d7e434c654706')

def cross(archived, reconstructed, capture, scratch, output):
    parents = dict(archived=archived, reconstructed=reconstructed)
    params = json.loads(capture.read_text())['parameters']
    auxiliary = {name for name, spec in params.items() if not spec['hidden']}
    if len(auxiliary) != 142 or len(params) - len(auxiliary) != 196:
        raise ValueError('Unexpected parameter groups for the two IAM parents')
    for name, path in parents.items():
        if sha256_file(path / MODEL) != PARENT_SHA256[name]:
            raise ValueError(f'Incorrect parent weight file at {path}')
        with safe_open(path / MODEL, framework='pt') as f:
            if set(f.keys()) != set(params):
                raise ValueError(f'Parent and capture have different weight names at {path}')
    for asset in ('config.json', 'generation_config.json', 'tokenizer_config.json', 'tokenizer.json',
                  'vocab.json', 'merges.txt'):
        if not filecmp.cmp(archived / asset, reconstructed / asset, shallow=False):
            raise ValueError(f'Parent models differ on {asset}')
    receipt = dict(parent_weights=PARENT_SHA256, auxiliary_names=sorted(auxiliary), hybrid_weights={})
    for h, a in [('archived', 'reconstructed'), ('reconstructed', 'archived')]:
        name = f'hidden-{h}-aux-{a}'
        model = scratch / name
        build(parents[h], parents[a], model, swapped=auxiliary)
        receipt['hybrid_weights'][name] = sha256_file(model / MODEL)
    output.write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('archived', 'reconstructed', 'capture', 'scratch', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    args = p.parse_args()
    cross(args.archived, args.reconstructed, args.capture, args.scratch, args.output)
