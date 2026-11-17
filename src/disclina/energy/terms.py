"""Energy terms as pure JAX functions of positions X (N, 3)."""

from __future__ import annotations

import jax.numpy as jnp


def edge_lengths(X, edges):
    d = X[edges[:, 1]] - X[edges[:, 0]]
    return jnp.sqrt(jnp.sum(d * d, axis=1))


def stretching(X, edges, k, l0):
    return 0.5 * jnp.sum(k * (edge_lengths(X, edges) - l0) ** 2)


def dihedral_normals(X, dihedrals):
    xi, xj, xk, xl = (X[dihedrals[:, c]] for c in range(4))
    na = jnp.cross(xj - xi, xk - xi)
    nb = jnp.cross(xi - xj, xl - xj)
    na = na / jnp.linalg.norm(na, axis=1, keepdims=True)
    nb = nb / jnp.linalg.norm(nb, axis=1, keepdims=True)
    return na, nb


def bending(X, dihedrals, kappa, cos0=None, sin0=None):
    """sum kappa (1 - cos(theta - theta0)); theta0 = 0 (flat-preferring) when cos0 is None.

    theta is the signed bend angle across the hinge edge (positive = convex, outward normals)."""
    na, nb = dihedral_normals(X, dihedrals)
    c = jnp.sum(na * nb, axis=1)
    if cos0 is None:
        return jnp.sum(kappa * (1.0 - c))
    xi, xj = X[dihedrals[:, 0]], X[dihedrals[:, 1]]
    e = (xj - xi) / jnp.linalg.norm(xj - xi, axis=1, keepdims=True)
    s = jnp.sum(jnp.cross(na, nb) * e, axis=1)
    return jnp.sum(kappa * (1.0 - c * cos0 - s * sin0))


def signed_bend_angle(X, dihedrals):
    na, nb = dihedral_normals(X, dihedrals)
    xi, xj = X[dihedrals[:, 0]], X[dihedrals[:, 1]]
    e = (xj - xi) / jnp.linalg.norm(xj - xi, axis=1, keepdims=True)
    return jnp.arctan2(jnp.sum(jnp.cross(na, nb) * e, axis=1), jnp.sum(na * nb, axis=1))


def volume(X, tris):
    """Enclosed volume by the divergence theorem; positive for outward orientation."""
    a, b, c = X[tris[:, 0]], X[tris[:, 1]], X[tris[:, 2]]
    return jnp.sum(jnp.einsum("ij,ij->i", a, jnp.cross(b, c))) / 6.0
