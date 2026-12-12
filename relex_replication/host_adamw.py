"""Stage PyTorch AdamW moments in host RAM for replicated 8B training."""

import torch


class HostStateAdamW(torch.optim.Optimizer):
    """Run the Trainer's AdamW on the parameter device, one tensor at a time."""

    def __init__(self, adamw):
        if type(adamw) is not torch.optim.AdamW or adamw.state:
            raise ValueError("Expected a fresh torch.optim.AdamW from Trainer")
        if any(g["capturable"] or g["fused"] or g["differentiable"] for g in adamw.param_groups):
            raise ValueError("Host staging requires ordinary AdamW with CPU step counters")
        super().__init__(adamw.param_groups, adamw.defaults)
        self.adamw = adamw

    def _update(self, group, param):
        # Gradients have already been reduced and clipped across the whole model.
        # Keep step counters on CPU and use the original CUDA kernels for both moments.
        host = self.state[param]
        working = self.adamw.state[param]
        for key, tensor in host.items():
            working[key] = tensor if key == "step" else tensor.to(param.device, copy=True)
        self.adamw.param_groups = [dict(group, params=[param])]
        self.adamw.step()
        for key, tensor in self.adamw.state.pop(param).items():
            if key not in host:
                host[key] = tensor.cpu()
            elif key != "step":
                host[key].copy_(tensor)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    self._update(group, param)
        return loss

    def load_state_dict(self, state_dict):
        # Let PyTorch validate the groups without moving every saved moment to CUDA.
        super().load_state_dict({**state_dict, "state": {}})
        for saved, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            for idx, param in zip(saved["params"], group["params"], strict=True):
                if idx not in state_dict["state"]:
                    continue
                state = state_dict["state"][idx]
                for key in ("exp_avg", "exp_avg_sq"):
                    if state[key].shape != param.shape or state[key].dtype != param.dtype:
                        raise ValueError(f"AdamW checkpoint {key} differs in shape or dtype at parameter {idx}")
                self.state[param] = {key: tensor.cpu() for key, tensor in state.items()}
