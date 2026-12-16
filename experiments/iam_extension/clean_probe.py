"""Check for within-group reward variation on the first two training batches."""

import json
import sys
from pathlib import Path

from experiments.iam_extension.run import branch_recipe
from relex_replication.envs import ExactKnightsKnaves


def probe(model, output):
    import torch
    from vllm import LLM, SamplingParams

    cfg = branch_recipe("4b", True, 8192, 2048, 2)
    env = ExactKnightsKnaves()
    train = env.rows(cfg, "train")
    indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(1))[:64]
    rows = [train[i] for i in indices]
    engine = LLM(
        model=model,
        tokenizer=model,
        dtype="bfloat16",
        seed=1,
        max_model_len=4096,
        disable_custom_all_reduce=True,
        **cfg["evaluation"]["vllm"],
    )
    tokenizer = engine.get_tokenizer()
    prompts = [{"prompt_token_ids": tokenizer.encode(row["prompt"], add_special_tokens=False)} for row in rows]
    params = SamplingParams(n=8, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=2048)
    results = engine.generate(prompts, sampling_params=params)
    with Path(output).open("x") as f:
        for row, result in zip(rows, results, strict=True):
            assert len(result.outputs) == 8
            samples = [
                dict(**env.score(row, s.text), text=s.text, tokens=len(s.token_ids), finish=s.finish_reason)
                for s in result.outputs
            ]
            wins = sum(s["correct"] for s in samples)
            print(json.dumps(dict(id=row["question_id"], wins=wins, samples=samples)), file=f, flush=True)
            print(row["question_id"], wins, sum(s["format_valid"] for s in samples))


if __name__ == "__main__":
    probe(*sys.argv[1:])
