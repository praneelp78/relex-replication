"""Require bitwise parity with the resident PyTorch optimizer before starting the 8B control."""

import torch

from relex_replication.host_adamw import HostStateAdamW


def check(device, dtype=torch.bfloat16, foreach=None):
    torch.manual_seed(1)
    reference = [torch.randn(shape, device=device, dtype=dtype) * 0.001 for shape in [(512, 257), (31, 17), (257,)]]
    staged = [p.clone() for p in reference]
    initial = reference[0].clone()

    def optimizer(params):
        groups = [{"params": params[:2]}, {"params": params[2:], "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=1e-5, weight_decay=0.0, foreach=foreach)

    resident = optimizer(reference)
    host = HostStateAdamW(optimizer(staged))
    for step in range(4):
        if step == 2:
            restored = HostStateAdamW(optimizer(staged))
            restored.load_state_dict(host.state_dict())
            host = restored
        for i, (left, right) in enumerate(zip(reference, staged, strict=True)):
            left.grad = None if i == 1 and step == 1 else torch.randn_like(left)
            right.grad = None if left.grad is None else left.grad.clone()
        resident.step()
        host.step()
        for left, right in zip(reference, staged, strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
            for key, value in resident.state[left].items():
                torch.testing.assert_close(value.cpu(), host.state[right][key], rtol=0, atol=0)
    if torch.equal(reference[0], initial):
        raise ValueError("AdamW parity check did not change the weights")


if __name__ == "__main__":
    check("cuda")
    print("AdamW host staging matched CUDA BF16 weights, moments and step counters through resume.", flush=True)
