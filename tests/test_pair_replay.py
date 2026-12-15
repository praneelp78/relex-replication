import json

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from trl import GRPOConfig

from experiments.iam_extension.pair_replay import pair_by_length, replay
from relex_replication.train import build_trainer_class


def test_pairing_moves_all_fields_and_preserves_ties():
    total = torch.tensor(10)
    batches = [
        dict(
            completion_mask=torch.arange(4) < torch.tensor(lengths)[:, None],
            advantages=torch.tensor(ids),
            prompt_ids=torch.tensor(ids)[:, None],
            old_per_token_logps=None,
            num_items_in_batch=total,
        )
        for lengths, ids in [([4, 1], [0, 1]), ([2, 1], [2, 3])]
    ]
    a, b = pair_by_length(batches)
    assert a["advantages"].tolist() == [1, 3]
    assert b["prompt_ids"].flatten().tolist() == [2, 0]
    assert a["old_per_token_logps"] is None and b["num_items_in_batch"] is total
    assert batches[0]["advantages"].tolist() == [0, 1]
    with pytest.raises(ValueError, match="Misaligned"):
        pair_by_length([dict(batch, advantages=torch.ones(3)) for batch in batches])


def test_trl_replay_preserves_objective_and_policy(tmp_path):
    torch.manual_seed(4)
    vocab = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "q": 3, "a": 4, "b": 5}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=6,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=256,
            pad_token_id=0,
            eos_token_id=1,
        )
    )

    def rollout(prompts, trainer):
        answers = [[4, 1] if i % 2 else [5] * (140 + i) + [1] for i in range(len(prompts))]
        return {"prompt_ids": [[3]] * len(prompts), "completion_ids": answers, "logprobs": None}

    def reward(completion_ids, **kwargs):
        return [float(ids[0] == 4) for ids in completion_ids]

    args = GRPOConfig(
        output_dir=str(tmp_path),
        max_steps=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=2,
        max_completion_length=160,
        learning_rate=1e-3,
        use_cpu=True,
        use_vllm=False,
        bf16=False,
        fp16=False,
        gradient_checkpointing=True,
        report_to="none",
        save_strategy="no",
        disable_tqdm=True,
        optim="adamw_torch",
        loss_type="grpo",
    )
    cls, _ = build_trainer_class(set(), tmp_path / "trajectory", {}, {"refresh": 16}, trim_padding=True)
    trainer = cls(
        model=model,
        processing_class=tokenizer,
        args=args,
        reward_funcs=reward,
        rollout_func=rollout,
        train_dataset=Dataset.from_dict({"prompt": ["q"] * 4}),
    )
    trainer.train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    output = tmp_path / "pairing.json"
    replay(trainer, output)
    rows = json.loads(output.read_text())
    assert [r["paired"] for r in rows if not r["warmup"]] == [False, True, True, False]
    assert rows[1]["padding"]["completion_slots"] < rows[0]["padding"]["completion_slots"]
    for r in rows:
        assert r["padding"]["completion_tokens"] == rows[0]["padding"]["completion_tokens"]
        assert r["gradient"]["relative_l2"] < 1e-5
        assert r["loss"] == pytest.approx(rows[0]["loss"], abs=1e-6)
    assert trainer.iam.param_groups[0]["step_index"] == 1
    torch.testing.assert_close(before, model.state_dict(), atol=0, rtol=0)
