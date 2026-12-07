"""Run the Modula and PyTorch updates on identical anisotropic regression problems."""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np
import torch

from .input_aware_muon import dualize, metric_factor
from .modula_iam import InputAwareLinear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    x = jnp.asarray((rng.standard_normal((256, 8)) * np.geomspace(1, 0.1, 8)) @ q.T, dtype=jnp.float32)
    atom = InputAwareLinear(1, 8)
    truth = jnp.asarray(rng.standard_normal((1, 8)), dtype=x.dtype)
    y = atom(x, [truth])
    w0 = atom.initialize(jax.random.PRNGKey(1))
    cov = x.T @ x / len(x)

    def loss(w):
        return jnp.mean((atom(x, w) - y) ** 2) / 2

    grad = jax.grad(loss)(w0)
    results = {"initial_mse_over_two": float(loss(w0))}
    for mode, moment in (("muon", jnp.eye(8)), ("input_aware_muon", cov)):
        metric_atom = InputAwareLinear(1, 8, second_moment=moment, damping=1e-4)
        direction = metric_atom.dualize(grad)[0]
        # Exact line search isolates direction quality from LR on this quadratic.
        responses = atom(x, [direction])
        step = jnp.sum(grad[0] * direction) / jnp.mean(responses**2)

        def tensor(a):
            return torch.tensor(np.asarray(a).copy(), device=args.device)

        d = dualize(tensor(grad[0]), metric_factor(tensor(moment), 1e-4))
        error = np.linalg.norm(d.cpu().numpy() - direction) / np.linalg.norm(direction)
        results[mode] = {
            "loss_after_line_search": float(loss([w0[0] - step * direction])),
            "relative_torch_direction_error": float(error),
            "step_length": float(step),
        }
        assert error < 2e-4
    assert results["input_aware_muon"]["loss_after_line_search"] < 1e-4 * results["initial_mse_over_two"]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
