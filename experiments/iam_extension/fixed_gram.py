"""Control the input, gradient and initial weights in a paired IAM refresh."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from relex_replication.data import CONFIGS, load_config
from relex_replication.envs import KnightsKnaves
from relex_replication.input_aware_muon import InputAwareMuon


def pair(layer, lr=1e-6):
    arms = []
    for chunk in (1, 16):
        shadow = copy.deepcopy(layer)
        opt = InputAwareMuon(shadow, set(), lr=lr, weight_decay=0, cpu_state=True, gram_chunk=chunk)
        arms.append((shadow, opt))
    return arms


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def compare(layer, arms):
    (a, eager), (b, staged) = arms
    grad = layer.weight.grad
    if dist.is_initialized():
        # One reduction gives both arms precisely the same BF16 gradient.
        grad = grad.float()
        dist.all_reduce(grad)
        grad = grad.div_(dist.get_world_size()).to(layer.weight.dtype)
    for shadow, _ in arms:
        shadow.weight.grad = grad
    ref, count = eager._moments[a.weight]
    acc = staged._moments[b.weight]
    # Both schedules end on a full chunk. Calling finish here could consume a partial one.
    assert not acc.pending and count == acc.count and count > 0
    assert torch.equal(acc.total.view(torch.int32), ref.view(torch.int32))
    local_digest = digest(ref) if dist.is_initialized() else None
    eager.step()
    staged.step()
    for name in ("master", "factor"):
        x, y = eager.state[a.weight][name], staged.state[b.weight][name]
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x.view(torch.int32), y.view(torch.int32), atol=0, rtol=0)
    torch.testing.assert_close(a.weight.view(torch.int16), b.weight.view(torch.int16), atol=0, rtol=0)
    movement = (a.weight != layer.weight).sum().item()
    assert movement > 0
    row = dict(tokens=count, changed=movement, width=layer.in_features, exact=True)
    if dist.is_initialized():
        state = eager.state[a.weight]
        hashes = {key: digest(state[key]) for key in ("master", "factor")}
        hashes.update(gradient=digest(grad), weights=digest(a.weight))
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, (count, local_digest, hashes))
        if any(result != hashes for _, _, result in ranks):
            raise ValueError("Ranks disagree on the pooled update")
        counts = [n for n, _, _ in ranks]
        row.update(tokens=sum(counts), rank_tokens=counts, local_grams=[h for _, h, _ in ranks], hashes=hashes)
    return row


def main(base, size):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(1)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tok.pad_token = tok.eos_token
    cfg = load_config(CONFIGS / f"qwen3_{size}.json", "kk")
    data = KnightsKnaves().rows(cfg, "train")
    rank = dist.get_rank() if dist.is_initialized() else 0
    ids = torch.randperm(len(data), generator=torch.Generator().manual_seed(1)).tolist()[64 * rank : 64 * (rank + 1)]
    batch_size = 2 if size == "4b" else 1
    model = (
        AutoModelForCausalLM.from_pretrained(
            base, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        .eval()
        .cuda()
    )
    model.requires_grad_(False)
    layers = [model.model.layers[i].mlp.down_proj for i in (0, 17, 35)]
    lr = cfg["training"]["grpo"]["learning_rate"]
    pairs = [pair(layer.requires_grad_(True), lr) for layer in layers]

    def capture(arms):
        @torch.no_grad()
        def hook(module, args):
            for shadow, opt in arms:
                with opt.observe(mask):
                    shadow(args[0].detach())

        return hook

    handles = [layer.register_forward_pre_hook(capture(arms)) for layer, arms in zip(layers, pairs, strict=True)]
    for start in range(0, 64, batch_size):
        prompts = [data[i]["prompt"] for i in ids[start : start + batch_size]]
        batch = tok(prompts, padding=True, return_tensors="pt").to("cuda")
        mask = batch.attention_mask.bool()
        labels = batch.input_ids.masked_fill(~mask, -100)
        loss = model(**batch, labels=labels, use_cache=False).loss
        (loss / (64 // batch_size)).backward()
    for h in handles:
        h.remove()
    for i, layer, arms in zip((0, 17, 35), layers, pairs, strict=True):
        result = compare(layer, arms)
        if rank == 0:
            print(json.dumps(dict(layer=i, **result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--size", choices=("4b", "8b"), default="4b")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    try:
        main(args.base, args.size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
