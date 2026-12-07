"""Independent Modula reference, with exact spectral operations for small models."""
import jax.numpy as jnp
from modula.atom import Linear


class InputAwareLinear(Linear):
    """Supply the current input second moment explicitly when dualizing."""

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
