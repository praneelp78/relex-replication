"""Two real TRL updates with a deterministic offline rollout fixture and tiny Qwen2."""
import json

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from trl import GRPOConfig

from experiments.fp32_sweep.capture import Capture
from relex_replication.train import build_trainer_class


@pytest.mark.parametrize("checkpointing", [True, False])
def test_trl_checkpointed_updates(tmp_path, checkpointing):
    torch.manual_seed(1)
    vocab = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "q": 3, "a": 4, "b": 5}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
                                  eos_token="[EOS]", unk_token="[UNK]", pad_token="[PAD]")
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=6, hidden_size=16, intermediate_size=32,
                                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                          max_position_embeddings=32, pad_token_id=0, eos_token_id=1))
    original = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    def rollout(prompts, trainer):
        answers = [[4, 1] if i % 2 else [5, 5, 1] for i in range(len(prompts))]
        return {"prompt_ids": [[3]] * len(prompts), "completion_ids": answers, "logprobs": None}

    def reward(completion_ids, **kwargs):
        return [float(ids[0] == 4) for ids in completion_ids]

    cfg = GRPOConfig(output_dir=str(tmp_path / "resume"), max_steps=3, per_device_train_batch_size=2,
                     num_generations=2, max_completion_length=4, learning_rate=1e-3, use_cpu=True, use_vllm=False,
                     bf16=False, fp16=False, gradient_checkpointing=checkpointing, report_to="none", save_steps=3,
                     logging_steps=1, disable_tqdm=True)
    cls, callback = build_trainer_class({1, 2}, tmp_path / "trajectory", {}, {"refresh": 1, "damping": 1e-3,
                                                                  "cpu_state": checkpointing}, stop_after=2,
                                        extra_resume_steps=frozenset({2}))
    trainer = cls(model=model, processing_class=tok, args=cfg, reward_funcs=reward, rollout_func=rollout,
                  train_dataset=Dataset.from_dict({"prompt": ["q"] * 4}),
                  callbacks=[callback(), Capture(tmp_path / "capture")])
    result = trainer.train()
    captured = json.loads((tmp_path / "capture/capture.json").read_text())
    assert sum(row["hidden"] for row in captured["parameters"].values()) == 7
    assert len(captured["gradient_sha256"]) == 64
    assert result.global_step == 2
    weight = model.model.layers[0].mlp.down_proj.weight
    assert torch.isfinite(weight).all() and not torch.equal(original, weight)
    assert len([s for s in trainer.iam.state.values() if "factor" in s]) == 7
    assert (tmp_path / "trajectory/global_step_2/model.safetensors").is_file()
    assert (tmp_path / "resume/checkpoint-2/optimizer.pt").is_file()
    resumed = cls(model=Qwen2ForCausalLM(model.config), processing_class=tok, args=cfg,
                  reward_funcs=reward, rollout_func=rollout, train_dataset=trainer.train_dataset)
    resumed.train(resume_from_checkpoint=str(tmp_path / "resume/checkpoint-2"))
    assert resumed.state.global_step == 3
    assert all(g["step_index"] == 3 for g in resumed.iam.param_groups)
