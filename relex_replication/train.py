"""500-step GRPO (TRL + colocated vLLM) on one environment, saving the checkpoints RELEX needs.

Launch on the config's world size (2 nodes x 8 H200 for 1.5B/4B, 1 node x 8 B200 for 8B), e.g.
    accelerate launch --multi_gpu --num_machines 2 --num_processes 16 --machine_rank R \
        --main_process_ip HOST --mixed_precision bf16 --dynamo_backend no \
        -m relex_replication.train --config configs/qwen3_4b.json --env kk --output runs/4b-kk

Writes base_model/ (the pinned base), trajectory/global_step_N/ (model-only
snapshots) and resume/checkpoint-N/ (full Trainer state every 10 steps).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.utils.data import Sampler

from .data import DEFAULT_CONFIG, ENV_NAMES, completion_cap, load_config
from .envs import get_env
from .host_adamw import HostStateAdamW
from .input_aware_muon import InputAwareMuon


def parse_steps(spec: str) -> set[int]:
    """'1-3,10' -> {1, 2, 3, 10}."""
    steps = set()
    for part in spec.split(","):
        first, _, last = part.partition("-")
        steps.update(range(int(first), int(last or first) + 1))
    return steps


def training_arguments(config: dict, world_size: int) -> dict:
    training = config["training"]
    grpo = dict(training["grpo"])
    # Transformers 5 always saves safetensors and removed this argument.
    grpo.pop("save_safetensors", None)
    per_update = grpo["per_device_train_batch_size"] * world_size
    if world_size < 1 or training["completions_per_update"] % per_update:
        raise ValueError(f"{training['completions_per_update']} completions do not split over {world_size} ranks")
    if world_size % grpo["vllm_tensor_parallel_size"]:
        raise ValueError("world size must be divisible by vllm_tensor_parallel_size")
    grpo["gradient_accumulation_steps"] = training["completions_per_update"] // per_update
    if world_size != training["world_size"]:
        print(f"warning: world size {world_size} != {training['world_size']} used for the reference run")
    return grpo


def prepare_output(config: dict, env_name: str, world_size: int, output: Path, resume: Path | None) -> None:
    """Prevent accidental fresh training over a saved trajectory or incompatible resume."""
    manifest = {"config": config, "env": env_name, "world_size": world_size}
    path = output / "run.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("training output belongs to a different recipe; use a new --output")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("training output has no run identity; use a new --output")
    if resume is not None:
        if not path.exists() or resume.resolve().parent != (output / "resume").resolve():
            raise ValueError("--resume must be a checkpoint in this run's resume directory")
        if not (resume / "trainer_state.json").is_file():
            raise ValueError("--resume has no trainer_state.json")
    elif any((output / name).exists() for name in ("trajectory", "resume")):
        raise ValueError("training has already started; use --resume or a new --output")
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


class RestartStableRepeatSampler(Sampler[int]):
    """TRL 1.11 ``RepeatSampler`` ordering that also honours ``set_epoch``.

    Upstream keeps one generator that advances every epoch but has no
    ``set_epoch``, so a resumed Trainer would replay epoch 0's permutation.
    Replaying the preceding ``randperm`` calls from the seed restores the
    exact upstream order for any epoch; a fresh run is identical to upstream.
    """

    def __init__(self, data_source, mini_repeat_count: int, batch_size: int = 1, repeat_count: int = 1,
                 shuffle: bool = True, seed: int | None = None) -> None:
        self.num_samples = len(data_source)
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _permutation(self, epoch: int) -> list[int]:
        if not self.shuffle:
            return list(range(self.num_samples))
        generator = torch.Generator()
        if self.seed is not None:
            generator.manual_seed(self.seed)
        for _ in range(epoch + 1):
            indexes = torch.randperm(self.num_samples, generator=generator).tolist()
        return indexes

    def __iter__(self) -> Iterator[int]:
        indexes = self._permutation(self.epoch)
        self.epoch += 1
        for start in range(0, len(indexes) - self.batch_size + 1, self.batch_size):
            chunk = indexes[start:start + self.batch_size]
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return (self.num_samples // self.batch_size) * self.batch_size * self.mini_repeat_count * self.repeat_count


@contextmanager
def without_fused_allreduce_rms(*, disable_custom_all_reduce: bool = False):
    """vLLM 0.19 auto-enables a FlashInfer all-reduce/RMSNorm fusion that, under
    TRL's offset tensor-parallel groups, uses the TP-relative rank as the CUDA
    device. TRL exposes no vLLM kwargs, so inject the opt-out at construction."""
    from trl.generation import vllm_generation

    original = vllm_generation.LLM

    def llm(*args, **kwargs):
        if disable_custom_all_reduce:
            kwargs["disable_custom_all_reduce"] = True
        return original(*args, compilation_config={"pass_config": {"fuse_allreduce_rms": False}}, **kwargs)

    vllm_generation.LLM = llm
    try:
        yield
    finally:
        vllm_generation.LLM = original


def install_completion_caps(trainer, requested: int, context: int, prompt_limit: int) -> None:
    """Give each rollout min(requested, context - prompt_tokens) tokens instead of
    TRL's single max_completion_length, so long prompts never overflow context."""
    llm = trainer.vllm_generation.llm
    original = llm.generate

    def generate(prompts, *args, sampling_params, **kwargs):
        if sampling_params.max_tokens != requested:
            raise RuntimeError("TRL changed the requested completion length")
        capped = []
        for prompt in prompts:
            params = sampling_params.clone()
            params.max_tokens = completion_cap(len(prompt["prompt_token_ids"]), requested, context, prompt_limit)
            capped.append(params)
        return original(list(prompts), *args, sampling_params=capped, **kwargs)

    llm.generate = generate


def trim_completion_padding(inputs: dict) -> dict:
    """Drop only all-masked trailing columns of a text GRPO microbatch.

    TRL pads before splitting the rollout into microbatches. Retain every
    prompt column (including left padding) to keep position indices fixed.
    """
    mask = inputs["completion_mask"]
    positions = torch.arange(1, mask.size(1) + 1, device=mask.device)
    last = int((positions * mask.bool().any(dim=0)).max())
    width = max(128, ((last + 127) // 128) * 128)
    if width >= mask.size(1):
        return inputs
    if "token_type_ids" in inputs or "pixel_values" in inputs:
        raise ValueError("Completion trimming only supports text-only GRPO")
    result = inputs.copy()
    for key in ("completion_ids", "completion_mask", "old_per_token_logps", "ref_per_token_logps",
                "sampling_per_token_logps", "importance_sampling_ratio", "tool_mask", "advantages"):
        if key in result and result[key].shape == mask.shape:
            result[key] = result[key][:, :width]
    return result


def build_trainer_class(snapshot_steps: set[int], trajectory: Path, data: Mapping, iam: dict | None = None,
                        stop_after: int | None = None, extra_resume_steps: frozenset[int] = frozenset(),
                        record_checkpoint_time: bool = False, adamw_cpu_state: bool = False,
                        trim_padding: bool = False, observe_loss_inputs=None):
    from transformers import TrainerCallback
    from trl import GRPOTrainer

    class SnapshotTrainer(GRPOTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.args.use_vllm:
                install_completion_caps(self, self.args.max_completion_length, data["context_tokens"],
                                        data["max_prompt_tokens"])

        def create_optimizer(self, model=None):
            if iam is None:
                if adamw_cpu_state and self.optimizer is None:
                    self.optimizer = HostStateAdamW(super().create_optimizer(model))
                    return self.optimizer
                return super().create_optimizer(model)
            if self.optimizer is None:
                opt_model = self.model if model is None else model
                self.iam = InputAwareMuon(
                    opt_model, set(self.get_decay_parameter_names(opt_model)), lr=self.args.learning_rate,
                    weight_decay=self.args.weight_decay, betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon, **iam,
                )
                self.optimizer = self.iam
            return self.optimizer

        def compute_loss(self, model, inputs, *args, **kwargs):
            if trim_padding and model.training:
                inputs = trim_completion_padding(inputs)
            if observe_loss_inputs is not None and model.training:
                observe_loss_inputs(inputs)
            if iam is None or not model.training:
                return super().compute_loss(model, inputs, *args, **kwargs)
            mask = torch.cat((inputs["prompt_mask"], inputs["completion_mask"]), dim=1)
            with self.iam.observe(mask):
                return super().compute_loss(model, inputs, *args, **kwargs)

        def _load_optimizer_and_scheduler(self, checkpoint):
            if checkpoint is None or (iam is None and not adamw_cpu_state):
                return super()._load_optimizer_and_scheduler(checkpoint)
            # Page each matrix into its optimizer destination, avoiding an additional
            # full GPU checkpoint allocation in both resident and offloaded runs.
            saved = Path(checkpoint)
            self.optimizer.load_state_dict(torch.load(saved / "optimizer.pt", map_location="cpu",
                                                      weights_only=True, mmap=True))
            self.lr_scheduler.load_state_dict(torch.load(saved / "scheduler.pt", map_location="cpu", weights_only=True))

        def _tokenize_prompts(self, prompts: list[str]):
            # Prompts are already rendered with the chat markup; tokenize them literally.
            encoded = self.processing_class(text=prompts, add_special_tokens=False, truncation=False, padding=False)
            return encoded["input_ids"], None, {}

        def _get_train_sampler(self, dataset=None):
            return RestartStableRepeatSampler(
                data_source=self.train_dataset if dataset is None else dataset,
                mini_repeat_count=self.num_generations,
                batch_size=self.args.generation_batch_size // self.num_generations,
                repeat_count=self.num_iterations * self.args.steps_per_generation,
                shuffle=self.shuffle_dataset,
                seed=self.args.seed,
            )

        def _run_epoch(self, model, epoch, train_dataloader, *args, **kwargs):
            # Trainer wraps a mid-epoch restart in SkipBatchSampler before it calls
            # set_epoch. Under DDP the extra wrapper hides the underlying repeat
            # sampler from Accelerate. Set its epoch on the original loader first.
            if hasattr(train_dataloader, "set_epoch"):
                train_dataloader.set_epoch(epoch)
            return super()._run_epoch(model, epoch, train_dataloader, *args, **kwargs)

        def _save_checkpoint(self, model, trial):
            step = self.state.global_step
            if step in snapshot_steps:
                self.save_model(str(trajectory / f"global_step_{step}"))
            if step % self.args.save_steps == 0 or step == self.args.max_steps or step in extra_resume_steps:
                super()._save_checkpoint(model, trial)

    class SaveAtSnapshots(TrainerCallback):
        def on_train_begin(self, args, state, control, **_):
            if record_checkpoint_time and state.is_world_process_zero:
                self.clock_dir = trajectory.parent / "checkpoint-times"
                self.clock_dir.mkdir(parents=True, exist_ok=True)
                previous = self.clock_dir / f"{state.global_step}.json"
                self.elapsed = json.loads(previous.read_text()) if state.global_step else 0.
                self.started = time.monotonic()

        def on_save(self, args, state, control, **_):
            if not record_checkpoint_time:
                return
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            if state.is_world_process_zero:
                elapsed = self.elapsed + time.monotonic() - self.started
                path = self.clock_dir / f"{state.global_step}.json"
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(elapsed) + "\n")
                tmp.replace(path)

        def on_step_end(self, args, state, control, **_):
            if state.global_step in snapshot_steps or state.global_step in extra_resume_steps:
                control.should_save = True
            if stop_after is not None and state.global_step >= stop_after:
                control.should_training_stop = True
            return control

    return SnapshotTrainer, SaveAtSnapshots


def main(argv: list[str] | None = None, *, callbacks=(), local_base=False, observe_loss_inputs=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--env", choices=ENV_NAMES, default="math")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="resume/checkpoint-N directory to continue from")
    parser.add_argument("--optimizer", choices=("adamw", "input-aware-muon"), default="adamw")
    parser.add_argument("--iam-damping", type=float, default=1e-3)
    parser.add_argument("--iam-refresh", type=int, default=16)
    parser.add_argument("--iam-hidden-lr-scale", type=float, default=1.0,
                        help="multiply only the hidden IAM update, leaving auxiliary AdamW and decay alone")
    parser.add_argument("--iam-momentum", type=float, default=0.0,
                        help="accumulate clipped hidden gradients before applying the current input metric")
    parser.add_argument("--iam-cpu-state", action="store_true", help="stage dense matrix state in host RAM")
    parser.add_argument("--iam-share-metrics", action="store_true", help="share identical projection input metrics")
    parser.add_argument("--iam-gram-chunk", type=int, default=1,
                        help="stage this many microbatches per offloaded Gram update")
    parser.add_argument("--iam-gpu-gram-mb", type=int, default=0)
    parser.add_argument("--iam-gpu-master-mb", type=int, default=0)
    parser.add_argument("--adamw-cpu-state", action="store_true", help="stage AdamW moments in host RAM")
    parser.add_argument("--disable-vllm-custom-all-reduce", action="store_true",
                        help="use NCCL for colocated vLLM tensor-parallel reductions")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="recompute policy activations during backward to reduce peak memory")
    parser.add_argument("--stop-after", type=int, help="end after this update with the original scheduler horizon")
    parser.add_argument("--extra-resume-step", type=int, action="append", default=[],
                        help="also write full recovery state at this step")
    args = parser.parse_args(argv)

    multiprocessing.set_start_method("spawn", force=True)
    from accelerate import PartialState
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from trl import GRPOConfig

    config = load_config(args.config, args.env)
    if args.adamw_cpu_state:
        if args.optimizer != "adamw" or config["training"]["grpo"]["optim"] != "adamw_torch":
            parser.error("--adamw-cpu-state requires the PyTorch AdamW baseline")
        config["training"]["adamw_cpu_state"] = True
    if args.gradient_checkpointing:
        config["training"]["grpo"]["gradient_checkpointing"] = True
        config["training"]["grpo"]["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    iam = None
    placement = {"share_metrics": args.iam_share_metrics, "gpu_gram_budget_mb": args.iam_gpu_gram_mb,
                 "gpu_master_budget_mb": args.iam_gpu_master_mb}
    if args.iam_gram_chunk < 1:
        parser.error("--iam-gram-chunk requires a positive integer")
    if args.iam_gram_chunk > 1:
        placement["gram_chunk"] = args.iam_gram_chunk
    if any(placement.values()) and (args.optimizer != "input-aware-muon" or not args.iam_cpu_state):
        parser.error("IAM placement options require --optimizer input-aware-muon --iam-cpu-state")
    if args.optimizer != "input-aware-muon" and (args.iam_hidden_lr_scale != 1 or args.iam_momentum):
        parser.error("IAM scale and momentum require --optimizer input-aware-muon")
    if args.optimizer == "input-aware-muon":
        iam = {"damping": args.iam_damping, "refresh": args.iam_refresh}
        if args.iam_hidden_lr_scale != 1:
            iam["hidden_lr_scale"] = args.iam_hidden_lr_scale
        if args.iam_momentum:
            iam["momentum"] = args.iam_momentum
        if args.iam_cpu_state:
            iam["cpu_state"] = True
        iam.update({k: v for k, v in placement.items() if v})
        config["training"]["input_aware_muon"] = iam
    env = get_env(args.env, config)
    model, data, training = config["model"], config["data"], config["training"]
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    grpo = training_arguments(config, world_size)
    if args.stop_after is not None and not 1 <= args.stop_after <= grpo["max_steps"]:
        parser.error("--stop-after must be within the training recipe's step range")
    state = PartialState()
    if state.is_main_process:
        prepare_output(config, args.env, world_size, args.output, args.resume)
    state.wait_for_everyone()
    base_path = args.output / "base_model"
    with state.local_main_process_first():
        if not local_base:
            snapshot_download(repo_id=model["id"], revision=model["revision"], local_dir=base_path,
                              allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "LICENSE"])
        tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
        rows = env.train_rows(config, tokenizer)
    if args.env != "math":
        # As in the original non-MATH runs.
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
    dataset = Dataset.from_list(rows)
    longest = max(len(ids) for ids in tokenizer(list(dataset["prompt"]), add_special_tokens=False)["input_ids"])
    if longest > data["max_prompt_tokens"]:
        raise ValueError(f"a training prompt has {longest} tokens; limit is {data['max_prompt_tokens']}")

    grpo_config = GRPOConfig(
        output_dir=str(args.output / "resume"),
        model_init_kwargs={"dtype": model["dtype"], "attn_implementation": model["attn_implementation"],
                           "local_files_only": True, "trust_remote_code": False},
        **grpo,
    )
    trainer_class, callback_class = build_trainer_class(
        parse_steps(training["snapshot_steps"]), args.output / "trajectory", data, iam, args.stop_after,
        frozenset(args.extra_resume_step), record_checkpoint_time=training.get("record_checkpoint_time", False),
        adamw_cpu_state=args.adamw_cpu_state, trim_padding=training.get("trim_completion_padding", False),
        observe_loss_inputs=observe_loss_inputs)
    with without_fused_allreduce_rms(disable_custom_all_reduce=args.disable_vllm_custom_all_reduce):
        trainer = trainer_class(
            model=str(base_path),
            reward_funcs=env.reward,
            args=grpo_config,
            train_dataset=dataset,
            processing_class=tokenizer,
            callbacks=[callback_class(), *callbacks],
        )
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    return trainer


if __name__ == "__main__":
    main()
