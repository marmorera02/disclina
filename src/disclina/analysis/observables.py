"""Shape and strain observables that apply equally to simulated shells and to atomic
models of real capsids, so the two can be compared on the same footing."""

from __future__ import annotations

import numpy as np

from ..geometry.icosa import icosahedron
from ..geometry.triangulate import SPOKE_EDGE, Shell


def asphericity(X: np.ndarray) -> float:
    """<(R - <R>)^2> / <R>^2 over all nodes, R measured from the centroid (Lidmar et al. 2003)."""
    R = np.linalg.norm(X - X.mean(axis=0), axis=1)
    return float(np.var(R) / np.mean(R) ** 2)


def fivefold_axes(frame: np.ndarray | None = None) -> np.ndarray:
    """The 6 five-fold axis directions (one per antipodal pair) of the reference icosahedron,
    optionally rotated by `frame` (3x3)."""
    V, _ = icosahedron()
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    axes = []
    for v in V:
        if not any(abs(v @ a) > 0.99 for a in axes):
            axes.append(v)
    A = np.array(axes)
    return A if frame is None else A @ frame.T


def icosahedral_invariant(n: np.ndarray, axes5: np.ndarray) -> np.ndarray:
    """F(n) = sum_k (a_k . n)^6 over the six 5-fold axes. Icosahedral symmetry kills the l = 2, 4
    parts, so F = const + (l = 6 icosahedral harmonic). Normalised so F(5-fold) - F(3-fold) = 1."""
    def raw(u):
        return np.sum((u @ axes5.T) ** 6, axis=-1)

    a5 = axes5[0]
    a3 = threefold_axes(axes5)[0]
    scale = raw(a5[None])[0] - raw(a3[None])[0]
    return raw(n) / scale


def threefold_axes(axes5: np.ndarray | None = None) -> np.ndarray:
    """The 20 three-fold axis directions in the frame defined by `axes5`."""
    V, F = icosahedron()
    a3 = V[F].mean(axis=1)
    a3 /= np.linalg.norm(a3, axis=1, keepdims=True)
    return a3 if axes5 is None else a3 @ _frame_from_axes(axes5).T


def faceting(X: np.ndarray, axes5: np.ndarray | None = None, center: np.ndarray | None = None
             ) -> dict:
    """Least-squares fit R(n) = R_mean (1 + zeta (F(n) - <F>)).

    zeta is the fitted relative radius excess of the 5-fold vertices over the 3-fold face centres:
    0 for a sphere, ~0.26 for a sharp icosahedron. Robust for atoms and nodes alike.
    """
    axes5 = fivefold_axes() if axes5 is None else axes5
    c = X.mean(axis=0) if center is None else center
    d = X - c
    R = np.linalg.norm(d, axis=1)
    F = icosahedral_invariant(d / R[:, None], axes5)
    Fc = F - F.mean()
    b = (Fc @ (R - R.mean())) / (Fc @ Fc)
    return dict(zeta=float(b / R.mean()), R_mean=float(R.mean()))


def axis_radii(X: np.ndarray, axes5: np.ndarray | None = None, cone_deg: float = 6.0) -> dict:
    """Mean radius of points within a cone around the 5-fold and 3-fold axes."""
    axes5 = fivefold_axes() if axes5 is None else axes5
    d = X - X.mean(axis=0)
    R = np.linalg.norm(d, axis=1)
    u = d / R[:, None]
    cosc = np.cos(np.deg2rad(cone_deg))
    a5 = np.concatenate([axes5, -axes5])
    r5 = R[np.max(u @ a5.T, axis=1) > cosc]
    r3 = R[np.max(u @ threefold_axes(axes5).T, axis=1) > cosc]
    return dict(R5=float(np.mean(r5)) if len(r5) else np.nan,
                R3=float(np.mean(r3)) if len(r3) else np.nan)


def _frame_from_axes(axes5: np.ndarray) -> np.ndarray:
    """Rotation taking the reference 5-fold axes onto `axes5` (best fit, sign-agnostic)."""
    ref = fivefold_axes()
    best, Rbest = np.inf, np.eye(3)
    for i in range(6):
        for s in (1, -1):
            for j in range(6):
                if j == i:
                    continue
                for s2 in (1, -1):
                    a, b = s * axes5[i], s2 * axes5[j]
                    if abs(a @ b - ref[0] @ ref[1]) > 1e-3:
                        continue
                    M = np.stack([a, b, np.cross(a, b)], 1) @ np.linalg.inv(
                        np.stack([ref[0], ref[1], np.cross(ref[0], ref[1])], 1))
                    err = np.sum(np.min(1 - np.abs(ref @ M.T @ axes5.T), axis=1))
                    if err < best:
                        best, Rbest = err, M
    return Rbest


def edge_strains(shell: Shell, X: np.ndarray) -> np.ndarray:
    L = np.linalg.norm(X[shell.edges[:, 1]] - X[shell.edges[:, 0]], axis=1)
    return L / shell.edge_l0 - 1.0


def strain_summary(shell: Shell, X: np.ndarray, k_e: np.ndarray | None = None) -> dict:
    """Max |strain| and max tension by edge class; location of the most strained edge."""
    eps = edge_strains(shell, X)
    sp = np.sort(shell.edge_species, axis=1)
    out = {}
    names = {0: "L", 1: "S", 2: "V"}
    for kind, kname in ((0, "tiling"), (SPOKE_EDGE, "spoke")):
        for a in range(3):
            for b in range(a, 3):
                m = (shell.edge_kind == kind) & (sp[:, 0] == a) & (sp[:, 1] == b)
                if m.any():
                    out[f"eps_max_{kname}_{names[a]}{names[b]}"] = float(np.max(np.abs(eps[m])))
    i = int(np.argmax(np.abs(eps)))
    out["eps_max"] = float(np.abs(eps[i]))
    out["eps_max_edge"] = i
    out["eps_max_site"] = classify_site(shell, X, i)
    return out


def face_rotation(shell: Shell, X: np.ndarray, species: int | None = 0,
                  interior_only: bool = True) -> dict:
    """Signed in-plane rotation of each polygon relative to its reference orientation (H3).

    For each face, the vertex fans around the centroid in the reference and current states are
    compared after aligning the face normals; the optimal rigid in-plane angle is
    atan2(sum (p0 x p) . n, sum p0 . p). Sign convention: positive = counter-clockwise seen
    from outside the shell. Returns per-face angles (radians) and their mean/std over the
    selected faces (default: interior faces of the large species, i.e. the hexamers)."""
    angles = np.full(len(shell.faces), np.nan)
    for f, verts in enumerate(shell.faces):
        if len(verts) < 3:
            continue
        P0 = shell.X0[verts] - shell.X0[verts].mean(axis=0)
        P = X[verts] - X[verts].mean(axis=0)
        n0 = np.cross(P0[0], P0[1])
        c0 = shell.X0[verts].mean(axis=0)
        if n0 @ c0 < 0:
            n0 = -n0
        n0 /= np.linalg.norm(n0)
        # current normal: average cross of consecutive fan vectors, oriented outward
        n = np.zeros(3)
        for i in range(len(P)):
            n += np.cross(P[i], P[(i + 1) % len(P)])
        n /= np.linalg.norm(n)
        # rotate reference fan so n0 -> n (minimal rotation), then in-plane angle
        v = np.cross(n0, n)
        s, c = np.linalg.norm(v), float(n0 @ n)
        if s < 1e-12:
            R = np.eye(3)
        else:
            K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
            R = np.eye(3) + s * K + (1 - c) * K @ K
        Q0 = P0 @ R.T
        Q0 -= np.outer(Q0 @ n, n)
        Q = P - np.outer(P @ n, n)
        angles[f] = np.arctan2(np.sum(np.cross(Q0, Q) @ n), np.sum(Q0 * Q))
    sel = ~np.isnan(angles)
    if species is not None:
        sel &= shell.face_species == species
    if interior_only:
        sel &= ~shell.face_is_corner
    a = angles[sel]
    return dict(angles=angles, mean=float(np.mean(a)), std=float(np.std(a)), n=int(len(a)))


def classify_site(shell: Shell, X: np.ndarray, edge: int) -> str:
    """Nearest icosahedral symmetry element to an edge midpoint: '5', '3' or '2'-fold region."""
    mid = X[shell.edges[edge]].mean(axis=0) - X.mean(axis=0)
    u = mid / np.linalg.norm(mid)
    V, F = icosahedron()
    a5 = V / np.linalg.norm(V, axis=1, keepdims=True)
    a3 = V[F].mean(axis=1)
    a3 /= np.linalg.norm(a3, axis=1, keepdims=True)
    E = {tuple(sorted(e)) for f in F for e in ((f[0], f[1]), (f[1], f[2]), (f[0], f[2]))}
    a2 = np.array([V[i] + V[j] for i, j in E])
    a2 /= np.linalg.norm(a2, axis=1, keepdims=True)
    best = {k: np.max(u @ a.T) for k, a in (("5", a5), ("3", a3), ("2", a2))}
    return max(best, key=best.get)
