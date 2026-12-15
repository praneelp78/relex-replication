"""Checkpoint and resume real TRL updates with deterministic rollouts and tiny Qwen2."""
import copy
import json

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from trl import GRPOConfig

from experiments.iam_extension.gram_trace import GramTrace
from relex_replication.train import build_trainer_class


@pytest.mark.parametrize(("checkpointing", "host_adamw"), [(True, False), (False, False), (True, True)])
def test_trl_checkpointed_updates(tmp_path, checkpointing, host_adamw):
    torch.manual_seed(1)
    vocab = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "q": 3, "a": 4, "b": 5}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
                                  eos_token="[EOS]", unk_token="[UNK]", pad_token="[PAD]")
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=6, hidden_size=16, intermediate_size=32,
                                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                          max_position_embeddings=32, pad_token_id=0, eos_token_id=1))
    if host_adamw:
        reference = copy.deepcopy(model)
    original = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    def rollout(prompts, trainer):
        answers = [[4, 1] if i % 2 else [5, 5, 1] for i in range(len(prompts))]
        return {"prompt_ids": [[3]] * len(prompts), "completion_ids": answers, "logprobs": None}

    def reward(completion_ids, **kwargs):
        return [float(ids[0] == 4) for ids in completion_ids]

    cfg = GRPOConfig(output_dir=str(tmp_path / "resume"), max_steps=3, per_device_train_batch_size=2,
                     num_generations=2, max_completion_length=4, learning_rate=1e-3, use_cpu=True, use_vllm=False,
                     bf16=False, fp16=False, gradient_checkpointing=checkpointing, report_to="none", save_steps=3,
                     logging_steps=1, disable_tqdm=True, optim="adamw_torch")
    iam = None if host_adamw else {"refresh": 1, "damping": 1e-3, "cpu_state": checkpointing}
    trace = GramTrace(tmp_path)
    cls, callback = build_trainer_class({1, 2}, tmp_path / "trajectory", {}, iam, stop_after=2,
                                       extra_resume_steps=frozenset({2}), record_checkpoint_time=True,
                                       adamw_cpu_state=host_adamw, observe_loss_inputs=trace.observe)
    trainer = cls(model=model, processing_class=tok, args=cfg, reward_funcs=reward, rollout_func=rollout,
                  train_dataset=Dataset.from_dict({"prompt": ["q"] * 4}), callbacks=[callback(), trace])
    result = trainer.train()
    assert result.global_step == 2
    record = json.loads((tmp_path / "trace.json").read_text())
    first, second = record["updates"]
    assert first["policy"] != record["initial_policy"] and len(first["gradients"]) == 64
    assert first["step"] == 1 and second["step"] == 2 and "policy" not in second
    assert set(first["batches"][0]) == {"prompts", "completions", "advantages"}
    if not host_adamw:
        assert len(first["factor"]) == 64
    weight = model.model.layers[0].mlp.down_proj.weight
    assert torch.isfinite(weight).all() and not torch.equal(original, weight)
    if not host_adamw:
        assert len([s for s in trainer.iam.state.values() if "factor" in s]) == 7
    assert (tmp_path / "trajectory/global_step_2/model.safetensors").is_file()
    assert (tmp_path / "resume/checkpoint-2/optimizer.pt").is_file()
    resumed = cls(model=Qwen2ForCausalLM(model.config), processing_class=tok, args=cfg,
                  reward_funcs=reward, rollout_func=rollout, train_dataset=trainer.train_dataset,
                  callbacks=[callback()])
    resumed.train(resume_from_checkpoint=str(tmp_path / "resume/checkpoint-2"))
    assert resumed.state.global_step == 3
    if host_adamw:
        states = list(resumed.optimizer.state.values())
        assert states and all(s["step"].item() == 3 for s in states)
        # Compare the resumed third update to an uninterrupted stock Trainer run.
        ordinary, save = build_trainer_class(set(), tmp_path / "ordinary-trajectory", {})
        ordinary_cfg = copy.deepcopy(cfg)
        ordinary_cfg.output_dir = str(tmp_path / "ordinary")
        control = ordinary(model=reference, processing_class=tok, args=ordinary_cfg, reward_funcs=reward,
                           rollout_func=rollout, train_dataset=trainer.train_dataset, callbacks=[save()])
        control.train()
        torch.testing.assert_close(resumed.model.state_dict(), reference.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(resumed.optimizer.state_dict()["state"], control.optimizer.state_dict()["state"],
                                   rtol=0, atol=0)
    else:
        assert all(g["step_index"] == 3 for g in resumed.iam.param_groups)
    clock = tmp_path / "checkpoint-times"
    assert 0 < json.loads((clock / "2.json").read_text()) < json.loads((clock / "3.json").read_text())
