"""Independent Modula reference, with exact spectral operations for small models."""
import jax.numpy as jnp
from modula.atom import Linear


class InputAwareLinear(Linear):
    """A Modula Linear atom in a fixed input metric; dualize_at also accepts dynamic metrics."""

    def __init__(self, fanout, fanin, *, second_moment=None, damping=1e-3):
        super().__init__(fanout, fanin)
        self.second_moment = jnp.eye(fanin) if second_moment is None else second_moment
        if self.second_moment.shape != (fanin, fanin) or damping <= 0:
            raise ValueError("expected a square input moment and positive damping")
        self.damping = damping

    def dualize(self, grad_w, target_norm=1.0):
        return self.dualize_at(grad_w, self.second_moment, target_norm, self.damping)

    def dualize_at(self, grad_w, second_moment, target_norm=1.0, damping=1e-3):
        grad = grad_w[0]
        eig, basis = jnp.linalg.eigh(second_moment)
        # A relative ridge handles rank-deficient batches. The floor also covers silent layers.
        ridge = damping * jnp.maximum(jnp.mean(eig), 1e-6)
        inv_root = (basis * jnp.maximum(eig + ridge, ridge) ** -0.5) @ basis.T
        white = grad @ inv_root
        u, s, vh = jnp.linalg.svd(white, full_matrices=False)
        cutoff = jnp.finfo(white.dtype).eps * max(white.shape) * s.max()
        polar = (u * (s > cutoff)) @ vh
        return [target_norm * (self.fanout / self.fanin) ** 0.5 * polar @ inv_root]
