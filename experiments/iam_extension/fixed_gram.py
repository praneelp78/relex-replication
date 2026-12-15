"""Control the input, gradient and initial weights in a paired IAM refresh."""

import argparse
import copy
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from relex_replication.data import CONFIGS, load_config
from relex_replication.envs import KnightsKnaves
from relex_replication.input_aware_muon import InputAwareMuon


def pair(layer):
    arms = []
    for chunk in (1, 16):
        shadow = copy.deepcopy(layer)
        opt = InputAwareMuon(shadow, set(), lr=1e-6, weight_decay=0, cpu_state=True, gram_chunk=chunk)
        arms.append((shadow, opt))
    return arms


def compare(layer, arms):
    (a, eager), (b, staged) = arms
    for shadow, _ in arms:
        shadow.weight.grad = layer.weight.grad
    ref, count = eager._moments[a.weight]
    total, n = staged._moments[b.weight].finish(b.weight.device)
    torch.testing.assert_close(total.cpu().view(torch.int32), ref.view(torch.int32), atol=0, rtol=0)
    assert count == n and count > 0
    eager.step()
    staged.step()
    for name in ("master", "factor"):
        x, y = eager.state[a.weight][name], staged.state[b.weight][name]
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x.view(torch.int32), y.view(torch.int32), atol=0, rtol=0)
    torch.testing.assert_close(a.weight.view(torch.int16), b.weight.view(torch.int16), atol=0, rtol=0)
    movement = (a.weight != layer.weight).sum().item()
    assert movement > 0
    return dict(tokens=n, changed=movement, width=layer.in_features, exact=True)


def main(base):
    torch.manual_seed(1)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tok.pad_token = tok.eos_token
    data = KnightsKnaves().rows(load_config(CONFIGS / "qwen3_4b.json", "kk"), "train")
    ids = torch.randperm(len(data), generator=torch.Generator().manual_seed(1)).tolist()[:64]
    model = (
        AutoModelForCausalLM.from_pretrained(
            base, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        .eval()
        .cuda()
    )
    model.requires_grad_(False)
    layers = [model.model.layers[i].mlp.down_proj for i in (0, 17, 35)]
    pairs = [pair(layer.requires_grad_(True)) for layer in layers]

    def capture(arms):
        @torch.no_grad()
        def hook(module, args):
            for shadow, opt in arms:
                with opt.observe(mask):
                    shadow(args[0].detach())

        return hook

    handles = [layer.register_forward_pre_hook(capture(arms)) for layer, arms in zip(layers, pairs, strict=True)]
    for start in range(0, 64, 2):
        batch = tok([data[i]["prompt"] for i in ids[start : start + 2]], padding=True, return_tensors="pt").to("cuda")
        mask = batch.attention_mask.bool()
        labels = batch.input_ids.masked_fill(~mask, -100)
        loss = model(**batch, labels=labels, use_cache=False).loss
        (loss / 32).backward()
    for h in handles:
        h.remove()
    for i, layer, arms in zip((0, 17, 35), layers, pairs, strict=True):
        print(json.dumps(dict(layer=i, **compare(layer, arms))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    main(parser.parse_args().base)
