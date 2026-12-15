"""Input-aware Muon for replicated PyTorch Linear weights [out, in]."""
from __future__ import annotations

import logging
import weakref
from contextlib import contextmanager
from math import isfinite, sqrt

import torch
import torch.distributed as dist
from torch import nn

from .staged_gram import StagedGram


def metric_factor(moment, damping, label="input matrix"):
    """Cholesky whitening differs from symmetric whitening by an orthogonal rotation."""
    regularized = (moment + moment.T) * 0.5
    ridge = damping * regularized.diagonal().mean().clamp_min(1e-6)
    regularized.diagonal().add_(ridge)
    factor, info = torch.linalg.cholesky_ex(regularized)
    if info.item() == 0 and torch.isfinite(factor.diagonal()).all():
        return factor

    # A wide, nearly singular empirical Gram can exhaust FP32 precision. Use
    # host FP64 on this exceptional path to avoid a second large GPU workspace.
    exact = moment.to(device="cpu", dtype=torch.float64)
    exact = 0.5 * (exact + exact.T)
    if not torch.isfinite(exact).all():
        raise FloatingPointError(f"nonfinite input second moment for {label}")
    ridge64 = damping * exact.diagonal().mean().clamp_min(1e-6)
    exact.diagonal().add_(ridge64)
    recovered, info = torch.linalg.cholesky_ex(exact)
    shift = 0.0
    if info.item() != 0:
        # FP32 accumulation can introduce a small negative eigenvalue. Retain
        # the requested positive floor along the affected eigendirection.
        minimum = torch.linalg.eigvalsh(exact)[0].item()
        shift = max(0.0, -minimum) + ridge64.item()
        exact.diagonal().add_(shift)
        recovered = torch.linalg.cholesky(exact)
    if not dist.is_initialized() or dist.get_rank() == 0:
        logging.getLogger(__name__).warning("FP64 metric recovery for %s: requested ridge %.8g, extra shift %.8g",
                                            label, ridge64.item(), shift)
    return recovered.to(device=moment.device, dtype=moment.dtype)


def polar(matrix):
    # Modula's six polynomial iterations, followed by cubic refinement to bring
    # the singular values back inside the unit ball. FP32, including under AMP.
    x = matrix if matrix.shape[0] <= matrix.shape[1] else matrix.T
    x = x / x.norm().clamp_min(torch.finfo(x.dtype).tiny)
    for a, b, c in ((3955, -8306, 5008), (3735, -6681, 3463), (3799, -6499, 3211),
                    (4019, -6385, 2906), (2677, -3029, 1162), (2172, -1833, 682)):
        gram = x @ x.T
        x = (a / 1024) * x + ((b / 1024) * gram + (c / 1024) * (gram @ gram)) @ x
    for _ in range(2):
        x = 1.5 * x - 0.5 * (x @ x.T) @ x
    return x if matrix.shape[0] <= matrix.shape[1] else x.T


def dualize(grad, factor):
    white = torch.linalg.solve_triangular(factor, grad.T.contiguous(), upper=False).T
    result = torch.linalg.solve_triangular(factor.T, polar(white).T.contiguous(), upper=True)
    return result.T * sqrt(grad.shape[0] / grad.shape[1])


def _metric_sources(model, matrices):
    """Candidate Qwen projections. The observer must also check the actual inputs."""
    sources = {}
    for block in model.modules():
        for names in (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")):
            layers = [getattr(block, name, None) for name in names]
            if all(isinstance(layer, nn.Linear) and layer.weight in matrices for layer in layers):
                sources.update((layer.weight, layers[0].weight) for layer in layers)
    if not sources:
        raise ValueError("share_metrics requires Q/K/V or gate/up projections")
    return sources


def _resident(params, budget_mb, elements):
    """Choose complete FP32 buffers, covering as many transfers as fit."""
    remaining = budget_mb * 1024**2
    selected = set()
    for p in sorted(params, key=elements):
        size = 4 * elements(p)
        if size > remaining:
            break
        selected.add(p)
        remaining -= size
    return selected


class InputAwareMuon(torch.optim.Optimizer):
    """Full input metric on hidden linear maps, recipe AdamW on the remaining weights.

    In host mode the additive MiB budgets reserve device space for refresh sums
    and persistent FP32 masters, excluding per-matrix workspaces. Both are local
    execution choices and can be changed when restarting from a checkpoint.
    """

    def __init__(self, model, decay_names, *, lr, weight_decay, betas=(0.9, 0.999), eps=1e-8,
                 damping=1e-3, refresh=16, cpu_state=False, gpu_gram_budget_mb=0,
                 gpu_master_budget_mb=0, share_metrics=False, hidden_lr_scale=1.0, momentum=0.0,
                 gram_chunk=1):
        if not isfinite(damping) or damping <= 0 or refresh < 1:
            raise ValueError("damping and refresh must be positive")
        if not isfinite(hidden_lr_scale) or hidden_lr_scale <= 0 or not 0 <= momentum < 1:
            raise ValueError("expected positive hidden_lr_scale and momentum in [0, 1)")
        if any(type(n) is not int or n < 0 for n in (gpu_gram_budget_mb, gpu_master_budget_mb)):
            raise ValueError("GPU budgets must be nonnegative integers in MiB")
        if not cpu_state and (gpu_gram_budget_mb or gpu_master_budget_mb or share_metrics):
            raise ValueError("GPU budgets and share_metrics require cpu_state=True")
        output = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        modules = [m for m in model.modules() if isinstance(m, nn.Linear) and m is not output
                   and m.weight.requires_grad]
        matrices = {m.weight for m in modules}
        self._names = {p: n for n, p in model.named_parameters() if p in matrices}
        if not matrices or len(matrices) != len(modules):
            raise ValueError("expected distinct trainable hidden Linear matrices")
        grouped = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                key = (param in matrices, weight_decay if name in decay_names else 0.0)
                grouped.setdefault(key, []).append(param)
        groups = [dict(params=params, iam=iam, weight_decay=decay) for (iam, decay), params in grouped.items()]
        for group in groups:
            if group["iam"]:
                group.update(hidden_lr_scale=hidden_lr_scale, momentum=momentum)
        super().__init__(groups, dict(lr=lr, step_index=0, refresh=refresh, damping=damping))
        auxiliary = [g for g in self.param_groups if not g["iam"]]
        self.adam = torch.optim.AdamW(auxiliary, lr=lr, betas=betas, eps=eps) if auxiliary else None
        self.cpu_state = cpu_state
        if type(gram_chunk) is not int or gram_chunk < 1 or (gram_chunk > 1 and not cpu_state):
            raise ValueError("gram_chunk must be positive and staging requires host state")
        self._gram_chunk = gram_chunk
        self._sources = _metric_sources(model, matrices) if share_metrics else {}
        grams = (p for p in self._names if self._sources.get(p, p) is p)
        masters = (p for p in self._names if p.dtype != torch.float32)
        self._device_grams = _resident(grams, gpu_gram_budget_mb, lambda p: p.size(1) ** 2)
        self._device_masters = _resident(masters, gpu_master_budget_mb, torch.Tensor.numel)
        self._observed = {}
        self._mask = None
        self._indices = None
        self._moments = {}
        self._hooks = [m.register_forward_pre_hook(self._observe) for m in modules]

    @contextmanager
    def observe(self, mask):
        """Wrap only the policy loss forward. Backward recomputation and generation run outside."""
        group = self.param_groups[0]
        active = group["step_index"] % group["refresh"] == 0
        self._mask = mask.bool() if active else None
        try:
            if active and (self._device_grams or self._sources):
                # Boolean indexing otherwise synchronizes nonzero once per projection.
                self._indices = self._mask.flatten().nonzero(as_tuple=True)[0]
            yield
            if active and len(self._observed) != len(self._sources):
                raise ValueError("missing projection while sharing input metrics")
        finally:
            self._mask = None
            self._indices = None
            self._observed.clear()

    @torch.no_grad()
    def _observe(self, module, args):
        if self._mask is None:
            return
        x = args[0]
        if x.shape[:-1] != self._mask.shape:
            raise ValueError(f"activation and token mask disagree: {x.shape} vs {self._mask.shape}")
        p = module.weight
        if p in self._sources:
            owner = self._sources[p]
            if p in self._observed:
                raise ValueError(f"repeated shared projection {self._names[p]}")
            self._observed[p] = weakref.ref(x), x._version
            if owner is not p:
                source = self._observed.get(owner)
                if source is None or source[0]() is not x or source[1] != x._version:
                    raise ValueError(f"shared input mismatch for {self._names[p]}")
                self.state.get(p, {}).pop("factor", None)
                return
        x = x.detach()
        with torch.autocast(device_type=x.device.type, enabled=False):
            valid = (x[self._mask] if self._indices is None else
                     x.reshape(-1, x.size(-1)).index_select(0, self._indices))
            if self._gram_chunk > 1 and p not in self._device_grams:
                if p not in self._moments:
                    self.state.get(p, {}).pop("factor", None)
                    self._moments[p] = StagedGram(self._gram_chunk)
                self._moments[p].add(valid)
                return
            valid = valid.float()
            if self.cpu_state:
                # Keep the same per-microbatch product followed by a separate FP32 add.
                # A fused addmm can change rounding before the Cholesky factorization.
                gram = valid.T @ valid
                if p not in self._device_grams:
                    gram = gram.cpu()
                if p in self._moments:
                    item = self._moments[p]
                    item[0].add_(gram)
                    item[1] += valid.shape[0]
                else:
                    self.state.get(p, {}).pop("factor", None)
                    self._moments[p] = [gram, valid.shape[0]]
            elif module.weight not in self._moments:
                # A refresh replaces the old factor. Reuse its square allocation
                # while accumulating this step's moment on large MLP inputs.
                previous = self.state.get(module.weight, {}).pop("factor", None)
                if previous is not None and not previous.is_contiguous():
                    # Cholesky may return column-major storage. Reuse the same bytes
                    # in row-major order so the next NCCL reduction accepts the Gram.
                    previous = previous.T.contiguous()
                total = torch.mm(valid.T, valid, out=previous)
                self._moments[module.weight] = [total, valid.shape[0]]
            else:
                item = self._moments[module.weight]
                item[0].addmm_(valid.T, valid)
                item[1] += valid.shape[0]

    def _refresh(self, p, group):
        moment = self._moments.pop(p)
        if isinstance(moment, StagedGram):
            total, count = moment.finish(p.device)
        else:
            total, count = moment
            total = total.to(p.device)
        count = total.new_tensor(count)
        if dist.is_initialized():
            dist.all_reduce(total)
            dist.all_reduce(count)
        if count.item() == 0:
            raise ValueError("no valid tokens in input metric")
        return metric_factor(total.div_(count), group["damping"], self._names[p])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        gradients = [p.grad for group in self.param_groups for p in group["params"] if p.grad is not None]
        if gradients and not torch.isfinite(torch.stack(torch._foreach_norm(gradients, dtype=torch.float32))).all():
            raise FloatingPointError("nonfinite gradient in input-aware optimizer step")
        refreshed = {}
        last_factor = None
        for group in self.param_groups:
            if not group["iam"]:
                continue
            # Older checkpoints predate the two optional hidden-matrix ablations.
            scale = group.get("hidden_lr_scale", 1.0)
            momentum = group.get("momentum", 0.0)
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if group["step_index"] % group["refresh"] == 0:
                    owner = self._sources.get(p, p)
                    if owner in refreshed:
                        state["factor"] = refreshed[owner]
                    else:
                        factor = self._refresh(owner, group)
                        state["factor"] = factor.cpu() if self.cpu_state else factor
                        last_factor = state["factor"]
                        if owner in self._sources:
                            refreshed[owner] = last_factor
                # Only reuse the most recent GPU factor when the actual stored
                # tensor is shared. Older checkpoints can have separate factors.
                if state["factor"] is not last_factor:
                    factor = state["factor"].to(p.device)
                    last_factor = state["factor"]
                if momentum:
                    # Accumulate raw gradients in a common basis across metric
                    # refreshes. The polar map removes any positive scalar bias
                    # correction. The first update is identical to plain IAM.
                    if "momentum_buffer" not in state:
                        direction = p.grad.to(dtype=torch.float32, copy=True)
                        state["momentum_buffer"] = direction.cpu() if self.cpu_state else direction
                    else:
                        buffer = state["momentum_buffer"]
                        direction = buffer.to(p.device).mul_(momentum).add_(p.grad)
                        if direction is not buffer:
                            buffer.copy_(direction)
                    delta = dualize(direction, factor)
                    del direction
                else:
                    delta = dualize(p.grad.float(), factor)
                # BF16 recipe rates can be below one weight ULP. Preserve successive increments.
                if p.dtype == torch.float32:
                    master = p
                else:
                    if "master" not in state:
                        destination = "cpu" if self.cpu_state and p not in self._device_masters else p.device
                        state["master"] = p.detach().to(device=destination, dtype=torch.float32, copy=True)
                    master = state["master"].to(p.device)
                master.mul_(1 - group["lr"] * group["weight_decay"]).add_(delta, alpha=-group["lr"] * scale)
                if master is not p:
                    p.copy_(master)
                    if master is not state["master"]:
                        state["master"].copy_(master)
        if self.adam is not None:
            self.adam.param_groups = [g for g in self.param_groups if not g["iam"]]
            self.adam.state = self.state
            self.adam.step()
        self._moments.clear()
        for group in self.param_groups:
            group["step_index"] += 1
        return loss

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict normally casts floating state to the parameter dtype.
        # Separate dense matrix state before the base class can materialize it all
        # on the GPU (and round FP32 masters to BF16) during a host-offloaded resume.
        matrix_ids = {i for g in state_dict["param_groups"] if g["iam"] for i in g["params"]}
        auxiliary_state = {i: v for i, v in state_dict["state"].items() if i not in matrix_ids}
        super().load_state_dict({**state_dict, "state": auxiliary_state})
        used_factors = set()
        for saved, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            if group["iam"]:
                for idx, p in zip(saved["params"], group["params"], strict=True):
                    for key, value in state_dict["state"].get(idx, {}).items():
                        host = self.cpu_state and not (key == "master" and p in self._device_masters)
                        value = value.to(device="cpu" if host else p.device, dtype=torch.float32)
                        if key == "factor" and not self.cpu_state:
                            # Resident mode overwrites factors with individual moment sums.
                            if value.data_ptr() in used_factors:
                                value = value.clone()
                            used_factors.add(value.data_ptr())
                        self.state[p][key] = value
        # An older run stored each factor separately. Compare once on the host
        # so that even the steps before the next refresh can reuse exact copies.
        for p, owner in self._sources.items():
            original = self.state.get(owner, {}).get("factor")
            other = self.state.get(p, {}).get("factor")
            if (original is not other and original is not None and other is not None
                    and torch.equal(original.view(torch.int32), other.view(torch.int32))):
                self.state[p]["factor"] = original
        self._moments.clear()
