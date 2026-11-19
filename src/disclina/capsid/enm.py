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


def pair_stiffness(A: np.ndarray, B: np.ndarray, cutoff: float = 8.0, anchor: float = 12.0,
                   ridge: float = 1e-6, min_anchor: int = 6):
    """Effective 3x3 stiffness between two subunits, from an elastic network of their atoms.

    All C-alpha pairs closer than `cutoff` (inside and between the two chains) are unit springs
    (Angstrom units, as `enm_hessian`). Atoms of A farther than `anchor` from B (the bulk of the
    subunit) are translated rigidly by -d/2, those of B by +d/2, and the atoms near the interface
    relax; the energy is E = 1/2 d.K.d. This is the clamped-boundary probe of `tile_moduli`: without
    the anchors an elastic network of a long, helical subunit is nearly a mechanism and absorbs any
    relative displacement of the centroids at almost no cost. At least `min_anchor` atoms per chain
    are anchored (the farthest ones). K is symmetric positive semi-definite; for a unit vector u
    from A to B, u.K.u is the stiffness of the bond along u; K is zero if no spring joins the
    chains.

    Returns (K, n_contacts) with n_contacts the number of inter-chain springs."""
    from scipy.sparse import identity
    from scipy.sparse.linalg import splu

    X = np.concatenate([A, B])
    n, na = len(X), len(A)
    H, pairs = enm_hessian(X, cutoff)
    n_contacts = int(np.sum((pairs[:, 0] < na) != (pairs[:, 1] < na)))
    if n_contacts == 0:
        return np.zeros((3, 3)), 0
    dA = cKDTree(B).query(A)[0]
    dB = cKDTree(A).query(B)[0]

    def anchors(d):
        idx = np.where(d > anchor)[0]
        k = min(min_anchor, len(d))
        return idx if len(idx) >= k else np.argsort(-d)[:k]

    ancA, ancB = anchors(dA), anchors(dB) + na
    P = np.concatenate([ancA, ancB])
    isP = np.zeros(n, bool)
    isP[P] = True
    F = np.where(~isP)[0]
    dofP = (3 * P[:, None] + np.arange(3)).ravel()
    dofF = (3 * F[:, None] + np.arange(3)).ravel()
    U = np.zeros((3 * n, 3))
    for k in range(3):
        U[3 * ancA + k, k] = -0.5
        U[3 * ancB + k, k] = 0.5
    if len(F):
        HFF = H[dofF][:, dofF].tocsc()
        lu = splu(HFF + ridge * H.diagonal().mean() * identity(len(dofF), format="csc"))
        rhs = -(H[dofF][:, dofP] @ U[dofP])
        U[dofF] = np.column_stack([lu.solve(rhs[:, k]) for k in range(3)])
    K = U.T @ (H @ U)
    return 0.5 * (K + K.T), n_contacts


KB_KCAL_PER_MOL_K = 0.0019872041
KCAL_PER_MOL_A2_TO_N_PER_M = 4184.0 / 6.02214076e23 / 1e-20


def anm_fluctuations(ca: np.ndarray, cutoff: float = 8.0):
    """x_i = trace of the 3x3 block of the pseudo-inverse of the unit-spring Hessian, in Angstrom^2
    per (kT / k): the mean-square displacement of CA i in a network of springs k. None if the
    network is not connected (more than the six rigid-body zero modes)."""
    H = enm_hessian(ca, cutoff)[0].toarray()
    w, v = np.linalg.eigh(H)
    keep = w > 1e-6 * w.max()
    if (~keep).sum() != 6:
        return None
    inv = (v[:, keep] / w[keep]) @ v[:, keep].T
    n = len(ca)
    return np.array([np.trace(inv[3 * i:3 * i + 3, 3 * i:3 * i + 3]) for i in range(n)])


def spring_from_bfactors(ca: np.ndarray, b: np.ndarray, cutoff: float = 8.0, T: float = 295.0):
    """Unit-spring constant (kcal/mol/A^2) that scales the network's fluctuations to the deposited
    B-factors: B_i = (8 pi^2 / 3) (kT / k) x_i, least squares through the origin. Returns
    (k, correlation of x with b) or None for a disconnected network."""
    x = anm_fluctuations(ca, cutoff)
    if x is None:
        return None
    c = float(x @ b / (x @ x))
    return (8 * np.pi**2 / 3) * KB_KCAL_PER_MOL_K * T / c, float(np.corrcoef(x, b)[0, 1])

