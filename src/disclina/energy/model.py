"""Jitted energy, gradient and Hessian-vector product for one Shell.

Topology is closed over; stiffness arrays and pressure are runtime arguments, so a parameter
scan on one shell compiles once.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..geometry.triangulate import Shell
from . import terms
from .assign import Params, dihedral_stiffness, edge_stiffness


@dataclass(frozen=True)
class Stiffness:
    """Runtime arrays fed to the compiled functions."""

    k: jnp.ndarray
    l0: jnp.ndarray
    kappa: jnp.ndarray
    p: float
    cos0: jnp.ndarray
    sin0: jnp.ndarray

    @classmethod
    def from_params(cls, shell: Shell, params: Params) -> Stiffness:
        # spontaneous curvature: hinges prefer c0 times their angle on the reference sphere
        th0 = params.c0 * np.asarray(terms.signed_bend_angle(jnp.asarray(shell.X0),
                                                             jnp.asarray(shell.dihedrals)))
        return cls(
            jnp.asarray(edge_stiffness(shell, params)),
            jnp.asarray(shell.edge_l0),
            jnp.asarray(dihedral_stiffness(shell, params)),
            float(params.p),
            jnp.asarray(np.cos(th0)),
            jnp.asarray(np.sin(th0)),
        )

    def args(self):
        return self.k, self.l0, self.kappa, self.p, self.cos0, self.sin0


class EnergyModel:
    def __init__(self, shell: Shell):
        if np.asarray(terms.volume(jnp.asarray(shell.X0), jnp.asarray(shell.tris))) <= 0:
            raise ValueError("shell triangles are not outward oriented")
        self.shell = shell
        edges = jnp.asarray(shell.edges)
        dih = jnp.asarray(shell.dihedrals)
        tris = jnp.asarray(shell.tris)
        n = shell.N

        def parts(x, k, l0, kappa, p, cos0, sin0):
            X = x.reshape(n, 3)
            s = terms.stretching(X, edges, k, l0)
            b = terms.bending(X, dih, kappa, cos0, sin0)
            v = terms.volume(X, tris)
            return s, b, v

        def energy(x, k, l0, kappa, p, cos0, sin0):
            s, b, v = parts(x, k, l0, kappa, p, cos0, sin0)
            return s + b - p * v

        self.raw_energy = energy  # un-jitted, for composing with extra terms (indentation)
        self._parts = jax.jit(parts)
        self._energy = jax.jit(energy)
        self._vg = jax.jit(jax.value_and_grad(energy))
        grad = jax.grad(energy)
        self._hvp = jax.jit(lambda x, v, *a: jax.jvp(lambda y: grad(y, *a), (x,), (v,))[1])
        self._hess = jax.jit(jax.hessian(energy))

    def energy(self, x, st: Stiffness) -> float:
        return float(self._energy(jnp.ravel(x), *st.args()))

    def value_and_grad(self, x, st: Stiffness):
        e, g = self._vg(jnp.ravel(x), *st.args())
        return float(e), np.asarray(g)

    def parts(self, x, st: Stiffness) -> dict:
        s, b, v = self._parts(jnp.ravel(x), *st.args())
        return dict(E_stretch=float(s), E_bend=float(b), volume=float(v))

    def hvp(self, x, v, st: Stiffness) -> np.ndarray:
        return np.asarray(self._hvp(jnp.ravel(x), jnp.asarray(v), *st.args()))

    def hessian(self, x, st: Stiffness) -> np.ndarray:
        if self.shell.N > 3000:
            raise MemoryError("dense Hessian above 3000 nodes; use hvp + eigsh")
        return np.asarray(self._hess(jnp.ravel(x), *st.args()))
