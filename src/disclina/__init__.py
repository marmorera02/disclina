"""Disclina: mechanics of two-protein capsids on Archimedean lattices."""

import jax

jax.config.update("jax_enable_x64", True)
assert jax.config.jax_enable_x64, "Disclina requires float64 JAX"

__version__ = "0.1.0"
