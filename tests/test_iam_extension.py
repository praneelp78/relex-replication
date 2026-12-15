"""Check the timing decision, recipe, and immutable seed before a long GPU run."""

import json
from itertools import islice
from types import SimpleNamespace

import pytest
from transformers import TrainerState

from experiments.iam_extension import clock, sweep
from experiments.iam_extension.run import branch_recipe, manifest, prepare, recipe
from experiments.iam_extension.sweep import choose, summarize
from relex_replication.train import RestartStableRepeatSampler, training_arguments


@pytest.mark.parametrize("size,start", [("4b", 10), ("8b", 500)])
def test_pilot_windows(size, start):
    refresh = 17 if size == "4b" else 513
    rows = [
        dict(
            step=i,
            refresh=i == refresh,
            ranks=4,
            optimizer_seconds=1,
            tokens=200,
            generated=100,
            seconds=500 if i == start + 1 else (100 if i == refresh else 10),
            mfu=0.12,
            loss=0.0,
            grad_norm=1.0,
            reward=0.5,
            reward_std=0.1,
            learning_rate=1e-5,
            peak_allocated_gib=40,
            peak_reserved_gib=45,
            elapsed=i * 10,
        )
        for i in range(start + 1, refresh + 5)
    ]
    report = summarize(rows, size)
    assert report["ordinary"]["seconds"] == 50
    assert report["with_refresh"]["seconds"] == 140
    assert report["cycle_seconds"] == 250
    assert report["tokens_per_second"] == 16 * 200 / 250
    with pytest.raises(ValueError):
        summarize(rows[:-1], size)
    rows[-1]["grad_norm"] = float("nan")
    with pytest.raises(ValueError):
        summarize(rows, size)


def test_require_faster_updates_and_more_tokens_per_second():
    base = dict(name="baseline", cycle_seconds=100, tokens_per_second=70, prompt_tokens=[10, 20])
    faster = dict(base, name="shared", cycle_seconds=95, tokens_per_second=74)
    short = dict(base, name="batch2", cycle_seconds=91, tokens_per_second=67)
    assert choose([base, short]) == base
    assert choose([base, faster, short]) == faster
    with pytest.raises(ValueError, match="prompt"):
        choose([base, dict(faster, prompt_tokens=[20, 10])])


def test_handle_failure_requires_allocator_evidence():
    warning = "memory allocation failed with OOM"
    error = "RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR, when calling `cusolverDnCreate(handle)`."
    assert sweep.pilot_failure(warning) is None
    assert sweep.pilot_failure(error) is None
    assert sweep.pilot_failure(warning + "\n" + error.replace("cusolverDnCreate(handle)", "potrf")) is None
    assert sweep.pilot_failure("torch.OutOfMemoryError: CUDA out of memory")


def test_failed_optional_pilot_keeps_last_complete_winner(tmp_path, monkeypatch):
    folder = tmp_path / "8b"
    (folder / "shared").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    base = dict(name="baseline", cycle_seconds=100, tokens_per_second=70, prompt_tokens=[10], reserved_gib=71)
    shared = dict(base, name="shared", cycle_seconds=85, tokens_per_second=80)
    reports = {"baseline": base, "shared": shared}
    monkeypatch.setattr(sweep, "read_pilot", lambda directory, size: reports[directory.name])
    calls = []

    def fail(cmd, stdout, stderr):
        calls.append(cmd)
        stdout.write("memory allocation failed with OOM\n")
        stdout.write(
            "RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR, when calling `cusolverDnCreate(handle)`."
        )
        return sweep.subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(sweep.subprocess, "run", fail)
    for _ in range(2):
        sweep.tune(tmp_path, "8b")
        assert json.loads((folder / "winner.json").read_text()) == dict(shared, trials=[base, shared])
    assert len(calls) == 1 and "batch2" in calls[0]
    assert "cuSOLVER" in json.loads((folder / "batch2-failed.json").read_text())["reason"]


@pytest.mark.parametrize("size", ["4b", "8b"])
def test_generation_stream(size):
    streams = []
    for b in (1, 2, 4):
        cfg = branch_recipe(size, True, 1024, 512, b)
        args = training_arguments(cfg, 4)
        assert args["max_steps"] == 1000 and args["save_steps"] == 25
        repeat = args["gradient_accumulation_steps"]
        assert repeat * b * 4 == args["generation_batch_size"] == 256
        assert args["learning_rate"] == recipe(size)["training"]["grpo"]["learning_rate"]
        sampler = RestartStableRepeatSampler(
            data_source=range(4480),
            mini_repeat_count=8,
            batch_size=32,
            repeat_count=repeat,
            shuffle=True,
            seed=args["seed"],
        )
        sampler.set_epoch(3)
        stream = iter(sampler)
        streams.append([list(islice(stream, 256)) for _ in range(repeat * 3)][::repeat])
    assert streams[0] == streams[1] == streams[2]


def test_seed_survives_checkpoint_rotation(tmp_path):
    seed = tmp_path / "seed-8b"
    ckpt = seed / "resume" / "checkpoint-500"
    ckpt.mkdir(parents=True)
    (seed / "base_model").mkdir()
    (seed / "run.json").write_text(json.dumps(manifest(recipe("8b"))))
    (ckpt / "trainer_state.json").write_text(json.dumps(dict(global_step=500, log_history=[{}] * 500)))
    for f in ["optimizer.pt", "scheduler.pt", "model.safetensors", *(f"rng_state_{i}.pth" for i in range(4))]:
        (ckpt / f).write_bytes(b"state")
    path = prepare(tmp_path, "8b", "long", share=True, batch=2, production=True)
    assert json.loads(path.read_text())["end"] == 1000
    with pytest.raises(ValueError, match="different recipe"):
        prepare(tmp_path, "8b", "long", production=True, restart=525)
    (path.parent / "resume" / "checkpoint-500" / "optimizer.pt").unlink()
    assert (ckpt / "optimizer.pt").read_bytes() == b"state"
    (ckpt / "rng_state_2.pth").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        prepare(tmp_path, "8b", "baseline")


def test_resume_cadence_and_mfu(tmp_path, monkeypatch):
    telemetry = clock.UpdateClock(tmp_path / "timing.jsonl", 500)
    state = TrainerState(global_step=500, max_steps=1000, save_steps=10)
    args = SimpleNamespace(
        world_size=4,
        gradient_accumulation_steps=32,
        per_device_train_batch_size=2,
        save_steps=25,
        logging_steps=1,
        eval_steps=None,
    )
    model = clock.torch.nn.Sequential(clock.torch.nn.Embedding(4, 2), clock.torch.nn.Linear(2, 3, bias=False))
    model.get_input_embeddings = lambda: model[0]
    optimizer = SimpleNamespace(param_groups=[dict(step_index=500, refresh=16)])
    monkeypatch.setattr(clock.torch.cuda, "get_device_name", lambda: "NVIDIA H100 PCIe")
    telemetry.on_train_begin(args, state, None, model, optimizer)
    assert state.save_steps == 25 and telemetry.params == 6
    assert clock.mfu(100000, 7e9, 50, 4, telemetry.peak) == pytest.approx(5.6e15 / (50 * 4 * 756.5e12))


def test_trimming_preserves_qwen_policy_gradients_and_input_moments():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from relex_replication.input_aware_muon import InputAwareMuon
    from relex_replication.train import trim_completion_padding

    torch.manual_seed(17)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
            attention_dropout=0.0,
        )
    )
    data = dict(
        prompt_ids=torch.tensor([[0, 1, 3], [1, 2, 3]]),
        prompt_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
        completion_ids=torch.randint(0, 32, (2, 256)),
        advantages=torch.tensor([-1.0, 1.0]),
        completion_mask=torch.arange(256)[None, :] < torch.tensor([[93], [45]]),
        sampling_per_token_logps=torch.zeros(2, 256),
    )
    opt = InputAwareMuon(model, set(), lr=1e-5, weight_decay=0.0, cpu_state=True, share_metrics=True)

    def measure(batch):
        model.zero_grad()
        opt._moments.clear()
        ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], 1)
        mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], 1)
        n = batch["completion_ids"].size(1)
        with opt.observe(mask):
            logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=n + 1, use_cache=False).logits
            per_token = logits[:, :-1].log_softmax(-1).gather(-1, batch["completion_ids"].unsqueeze(-1)).squeeze(-1)
            ratio = (per_token - per_token.detach()).exp()
            weight = batch["completion_mask"] * batch["advantages"][:, None]
            loss = -((weight * ratio).sum(1) / batch["completion_mask"].sum(1)).mean()
        loss.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        moments = [(g.clone(), count) for g, count in opt._moments.values()]
        assert moments and all(count == 143 for _, count in moments)
        return grads, moments

    trimmed = trim_completion_padding(data)
    assert trimmed["sampling_per_token_logps"].shape == (2, 128)
    assert trimmed["advantages"] is data["advantages"] and trimmed["prompt_ids"] is data["prompt_ids"]
    assert data["completion_ids"].shape == (2, 256)
    torch.testing.assert_close(measure(data), measure(trimmed), atol=2e-5, rtol=1e-5)
    data["completion_mask"][1, 255] = True
    assert trim_completion_padding(data) is data


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_resume_skips_inside_the_right_distributed_epoch(monkeypatch, batch):
    import torch
    from accelerate import skip_first_batches
    from accelerate.data_loader import prepare_data_loader
    from trl import GRPOTrainer

    from relex_replication.train import build_trainer_class

    # A 500-step checkpoint is 80 updates into epoch 3. Exercise the actual
    # Shard -> SkipBatchSampler nesting, including the four disjoint rank slices.
    dataset = range(4500)
    repeat = 64 // batch
    generator = torch.Generator().manual_seed(1)
    for _ in range(4):
        order = torch.randperm(len(dataset), generator=generator)
    expected = order[80 * 32 : 81 * 32].repeat_interleave(8)
    trainer, _ = build_trainer_class(set(), None, {})

    def first_batch(self, model, epoch, train_dataloader):
        shard = skip_first_batches(train_dataloader, 80 * repeat)
        shard.set_epoch(epoch)
        return next(iter(shard))

    monkeypatch.setattr(GRPOTrainer, "_run_epoch", first_batch)
    actual = []
    for rank in range(4):
        sampler = RestartStableRepeatSampler(dataset, 8, batch_size=32, repeat_count=repeat, seed=1)
        loader = torch.utils.data.DataLoader(dataset, batch_size=64, sampler=sampler)
        shard = prepare_data_loader(loader, num_processes=4, process_index=rank)
        actual.append(trainer.__new__(trainer)._run_epoch(None, 3, shard))
    torch.testing.assert_close(torch.cat(actual), expected)


@pytest.mark.parametrize("size,batch", [("4b", 2), ("8b", 1)])
@pytest.mark.parametrize("split", [False, True])
def test_continue_past_1000_without_overwriting_the_parent(tmp_path, size, batch, split):
    from experiments.iam_extension.continue_training import prepare as extend
    from relex_replication.train import prepare_output

    def state_at(folder, step):
        ckpt = folder / "long" / "resume" / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        (ckpt / "trainer_state.json").write_text(json.dumps(dict(global_step=step, log_history=[{}] * step)))
        for f in ["optimizer.pt", "scheduler.pt", "model.safetensors", *(f"rng_state_{i}.pth" for i in range(4))]:
            (ckpt / f).write_bytes(b"state")
        return ckpt

    parent = tmp_path / size
    dest = tmp_path / "next"
    original = state_at(parent, 1000)
    (parent / "long/base_model").mkdir()
    cfg = branch_recipe(size, True, 8192 if size == "4b" else 0, 0, batch)
    run = parent / "long/run.json"
    run.write_text(json.dumps(manifest(cfg)))
    with pytest.raises(ValueError):
        extend(parent, dest, size, 1000)
    with pytest.raises(ValueError):
        extend(parent, dest, "8b" if size == "4b" else "4b", 1500)
    name = "resume" if size == "4b" else "trajectory"
    volume = tmp_path / "alternate" / name
    storage = {f"{name}_dir": volume} if split else {}
    path = extend(parent, dest, size, 1500, chunk=8, **storage)
    if split:
        assert (path.parent / name).samefile(volume)
        with pytest.raises(FileExistsError):
            extend(parent, tmp_path / "collision", size, 1500, **storage)
    spec = json.loads(path.read_text())
    assert spec["start"] == 1000 and spec["end"] == spec["horizon"] == 1500
    assert spec["gram_chunk"] == 8 and spec["batch"] == batch
    assert json.loads(run.read_text()) == manifest(cfg)
    assert (path.parent / "resume/checkpoint-1000/optimizer.pt").samefile(original / "optimizer.pt")
    config = json.loads((path.parent / "run.json").read_text())["config"]
    prepare_output(config, "kk", 4, path.parent, path.parent / "resume/checkpoint-1000")
    next_train = config["training"]
    assert next_train["snapshot_steps"] == "1100,1200,1300,1400,1500"
    assert next_train["grpo"]["learning_rate"] == cfg["training"]["grpo"]["learning_rate"]
    with pytest.raises(FileExistsError):
        extend(parent, dest, size, 1500)
    state_at(dest, 1150)
    with pytest.raises(ValueError):
        extend(parent, dest, size, 1500, restart=1150, chunk=16, **storage)
    if split:
        with pytest.raises(ValueError):
            extend(parent, dest, size, 1500, restart=1150, chunk=8)
        link = path.parent / name
        link.unlink()
        link.symlink_to(parent, target_is_directory=True)
        with pytest.raises(ValueError, match="changed its"):
            extend(parent, dest, size, 1500, restart=1150, chunk=8, **storage)
        link.unlink()
        link.symlink_to(volume, target_is_directory=True)
    again = extend(parent, dest, size, 1500, restart=1150, chunk=8, **storage)
    assert json.loads(again.read_text())["start"] == 1150
    state_at(dest, 1500)
    path = extend(dest, tmp_path / "last", size, 1700)
    assert json.loads(path.read_text())["gram_chunk"] == 8


def test_adamw_continuation_with_ten_step_followup(tmp_path):
    from experiments.iam_extension.continue_training import prepare as extend
    from relex_replication.train import prepare_output

    parent = tmp_path / "original"
    prior = parent / "long"
    (prior / "base_model").mkdir(parents=True)
    cfg = recipe("8b")
    del cfg["training"]["input_aware_muon"]
    cfg["training"]["adamw_cpu_state"] = True
    (prior / "run.json").write_text(json.dumps(manifest(cfg)))
    prompts = tmp_path / "prompts.tsv"
    prompts.write_text("step\tprompt_tokens\n501\t128\n")
    native = prior / "resume/checkpoint-500"
    native.mkdir(parents=True)
    for name in ["optimizer.pt", "scheduler.pt", "model.safetensors", *(f"rng_state_{i}.pth" for i in range(4))]:
        (native / name).write_bytes(b"state")
    (native / "trainer_state.json").write_text(json.dumps(dict(global_step=500, log_history=[{}] * 500)))
    dest = tmp_path / "extension"
    with pytest.raises(ValueError):
        extend(parent, dest, "8b", 710)
    with pytest.raises(ValueError):
        extend(parent, dest, "8b", 710, adamw=True, prompts=prompts, chunk=2)
    spec = json.loads(extend(parent, dest, "8b", 710, adamw=True, prompts=prompts).read_text())
    assert (spec["start"], spec["end"], spec["optimizer"]) == (500, 710, "adamw")
    out = dest / "long"
    copied = out / "resume/checkpoint-500"
    assert (native / "optimizer.pt").samefile(copied / "optimizer.pt")
    assert json.loads((prior / "run.json").read_text()) == manifest(cfg)
    cfg["training"]["grpo"]["max_steps"] = 710
    cfg["training"]["snapshot_steps"] = "600,700,710"
    prepare_output(cfg, "kk", 4, out, copied)


def test_plateau_requires_two_intervals_and_followup():
    from experiments.iam_extension.ceiling import status

    scores = {100: 322, 200: 423, 300: 451, 400: 466, 500: 478}
    assert status(scores) == "continue"
    scores.update({600: 479, 700: 481})
    assert status(scores) == "check ten more updates"
    assert status({**scores, 710: 480}) == "plateau"
    assert status({**scores, 710: 485}) == "continue"
    assert status({**scores, 710: 460}) == "check regression"
    assert status({**scores, 800: 479}) == "plateau"
    del scores[600]
    with pytest.raises(ValueError, match="Incomplete"):
        status(scores)


def test_control_checks_moments_and_prompt_totals(tmp_path):
    telemetry = clock.UpdateClock(tmp_path / "timing", 500, 710, adamw=True, prompts={501: 100})
    optimizer = SimpleNamespace(state={1: {"step": 500}}, param_groups=[{"params": [1]}])
    telemetry.check_optimizer(optimizer, 500)
    with pytest.raises(ValueError, match="moment steps"):
        telemetry.check_optimizer(optimizer, 501)
    telemetry.ready = True
    telemetry.row = {"tokens": 355}
    logs = dict.fromkeys(["loss", "grad_norm", "reward", "reward_std", "learning_rate"], 0.0)
    logs["completions/mean_length"] = 1
    with pytest.raises(ValueError, match="prompt"):
        telemetry.on_log(None, SimpleNamespace(global_step=501), None, logs)


def test_across_volume_checkpoint_copy(tmp_path, monkeypatch):
    import errno

    from experiments.iam_extension import continue_training as continuation

    source = tmp_path / "optimizer.pt"
    source.write_bytes(b"original")

    def cross_volume(*args):
        raise OSError(errno.EXDEV, "different devices")

    monkeypatch.setattr(continuation.os, "link", cross_volume)
    target = tmp_path / "copy.pt"
    continuation.seed_file(source, target)
    assert target.read_bytes() == source.read_bytes() and not target.samefile(source)
    monkeypatch.setattr(continuation.shutil, "copyfile", lambda src, dst: dst.write_bytes(b"corrupt!"))
    with pytest.raises(ValueError, match="failed verification"):
        continuation.seed_file(source, tmp_path / "bad.pt")
    assert source.read_bytes() == b"original"


def test_gram_trial_with_trainer_events(tmp_path, monkeypatch):
    import torch
    from transformers import TrainerControl
    from transformers.trainer_callback import CallbackHandler, DefaultFlowCallback

    from experiments.iam_extension.gram_trial import Clock

    model = torch.nn.Sequential(torch.nn.Embedding(4, 2), torch.nn.Linear(2, 2))
    model.get_input_embeddings = lambda: model[0]
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA H100 PCIe")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 1024)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 512)
    args = SimpleNamespace(world_size=1, gradient_accumulation_steps=32, per_device_train_batch_size=2)
    state, control = TrainerState(), TrainerControl()
    cb = Clock(tmp_path, 64)
    handler = CallbackHandler([DefaultFlowCallback, cb], model, None, None, None)
    handler.on_train_begin(args, state, control)
    handler.on_step_begin(args, state, control)
    handler.on_pre_optimizer_step(args, state, control)
    state.global_step = 1
    # Avoid the default scheduling callback, which expects the full TrainingArguments.
    handler.remove_callback(DefaultFlowCallback)
    handler.on_step_end(args, state, control)
    logs = dict(loss=0, reward=0.5, reward_std=0.3, grad_norm=3, num_tokens=512)
    logs["completions/mean_length"] = 2
    handler.on_log(args, state, control, logs)
    handler.on_train_end(args, state, control)
    assert json.loads((tmp_path / "measurements.json").read_text())[0]["generated"] == 128
    assert json.loads((tmp_path / "final.json").read_text())["steps"] == 1
