"""Per-tile in-plane stiffness from an elastic network on the atomic model.

A tile group's CA atoms form a unit-spring network (cutoff 8 A). Its effective in-plane
modulus is the energy of an affine in-plane probe strain after relaxing all internal degrees
of freedom, i.e. minimising over displacements orthogonal to the rigid + affine fields.
Everything is in the tile's local tangent frame.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull, cKDTree


def enm_hessian(X: np.ndarray, cutoff: float = 8.0):
    """Sparse ANM Hessian (unit springs) and the spring pair list."""
    n = len(X)
    pairs = cKDTree(X).query_pairs(cutoff, output_type="ndarray")
    d = X[pairs[:, 1]] - X[pairs[:, 0]]
    L = np.linalg.norm(d, axis=1)
    keep = L > 1e-6
    pairs, d, L = pairs[keep], d[keep], L[keep]
    u = d / L[:, None]
    # block H_ij = -u u^T for each spring, H_ii accumulates +u u^T
    blocks = np.einsum("ki,kj->kij", u, u)
    rows, cols, vals = [], [], []
    for a in range(3):
        for b in range(3):
            v = blocks[:, a, b]
            rows += [3 * pairs[:, 0] + a, 3 * pairs[:, 1] + a,
                     3 * pairs[:, 0] + a, 3 * pairs[:, 1] + a]
            cols += [3 * pairs[:, 0] + b, 3 * pairs[:, 1] + b,
                     3 * pairs[:, 1] + b, 3 * pairs[:, 0] + b]
            vals += [v, v, -v, -v]
    H = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(3 * n, 3 * n)).tocsr()
    return H, pairs


def affine_basis(Xc: np.ndarray) -> np.ndarray:
    """12 fields: 3 translations, 3 rotations (linearised), 6 symmetric affine strains."""
    n = len(Xc)
    B = []
    for a in range(3):
        t = np.zeros((n, 3))
        t[:, a] = 1.0
        B.append(t)
    for a in range(3):
        w = np.zeros(3)
        w[a] = 1.0
        B.append(np.cross(np.broadcast_to(w, (n, 3)), Xc))
    for a in range(3):
        for b in range(a, 3):
            E = np.zeros((3, 3))
            E[a, b] = E[b, a] = 1.0
            B.append(Xc @ E)
    B = np.stack([b.ravel() for b in B], axis=1)
    q, _ = np.linalg.qr(B)
    return q


def tile_moduli(X: np.ndarray, delta: float = 0.01, cutoff: float = 8.0) -> dict:
    """In-plane probe stiffnesses of one tile group of CA atoms (Angstrom units)."""
    c = X.mean(axis=0)
    Xc = X - c
    # tangent frame: normal = radial direction of the tile centroid (caller centres the shell)
    nrm = c / np.linalg.norm(c)
    t1 = np.cross(nrm, [0.0, 0.0, 1.0] if abs(nrm[2]) < 0.9 else [1.0, 0.0, 0.0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(nrm, t1)
    H, _ = enm_hessian(X, cutoff)
    xy = np.stack([Xc @ t1, Xc @ t2], axis=1)
    hull = ConvexHull(xy)
    A = hull.volume  # 2D hull area
    # clamped-boundary homogenisation: atoms within
    # 5 A of the hull boundary follow the affine field exactly; the interior relaxes
    V = xy[hull.vertices]
    dmin = np.full(len(xy), np.inf)
    for i in range(len(V)):
        p, q = V[i], V[(i + 1) % len(V)]
        pq = q - p
        t = np.clip((xy - p) @ pq / (pq @ pq), 0.0, 1.0)
        dmin = np.minimum(dmin, np.linalg.norm(xy - (p + t[:, None] * pq), axis=1))
    inner = dmin > 5.0
    n = len(X)
    idx_I = np.where(inner)[0]
    if len(idx_I) < 10 or len(idx_I) > n - 3:
        raise ValueError(f"degenerate boundary split: {len(idx_I)} of {n} interior")
    dof_I = (3 * idx_I[:, None] + np.arange(3)).ravel()
    from scipy.sparse.linalg import splu

    H_II = H[dof_I][:, dof_I].tocsc()
    lu = splu(H_II)
    probes = {
        "xx": np.outer(xy[:, 0], t1),
        "yy": np.outer(xy[:, 1], t2),
        "xy": np.outer(xy[:, 1], t1) + np.outer(xy[:, 0], t2),
    }
    out = {"area": float(A), "n_atoms": int(n), "n_interior": int(len(idx_I))}
    for name, a in probes.items():
        a = delta * a.ravel()
        rhs = (H @ a)[dof_I]
        u = np.zeros(3 * n)
        u[dof_I] = lu.solve(-rhs)
        E = 0.5 * float((a + u) @ (H @ (a + u)))
        out[name] = 2.0 * E / (delta**2 * A)
    out["Y_mean"] = float(np.mean([out["xx"], out["yy"], out["xy"]]))
    return out
