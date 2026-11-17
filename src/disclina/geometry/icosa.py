"""Fold a planar Archimedean tiling onto an icosahedron via the (h, k) construction.

The planar triangle (0, P, Q) with P = h a1 + k a2 and Q = rot60 P has 6-fold centres at its
corners. It is 3-fold symmetric about its centroid and neighbouring triangles of the net are
related by 2-fold rotations about edge midpoints, both of which are symmetries of the tiling.
So mapping the same triangle onto each of the 20 outward-oriented icosahedron faces with an
orientation-preserving affine map gives a consistent closed shell. No face is ever mirrored,
which preserves chirality.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import bonds_by_length, merge_points, rotation_system, trace_faces
from .tilings import Tiling, get_tiling, rot2

PHI = (1.0 + np.sqrt(5.0)) / 2.0

# Bond length window on the folded icosahedron. A unit bond crossing a fold edge shrinks to at
# least sin(dihedral/2) ~ 0.934; the shortest non-bond distance in any tiling used is sqrt(2)
# (square diagonal in 4.6.12), which folds to >= 1.32.
BOND_LO, BOND_HI = 0.80, 1.0 + 1e-6


def icosahedron(edge: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (12, 3) and outward counter-clockwise faces (20, 3) of a regular icosahedron."""
    V = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            V += [(0, s1, s2 * PHI), (s1, s2 * PHI, 0), (s2 * PHI, 0, s1)]
    V = np.array(V, dtype=float)
    faces = []
    for i in range(12):
        for j in range(i + 1, 12):
            for k in range(j + 1, 12):
                if all(
                    np.isclose(np.linalg.norm(V[a] - V[b]), 2.0)
                    for a, b in ((i, j), (j, k), (i, k))
                ):
                    f = [i, j, k]
                    n = np.cross(V[j] - V[i], V[k] - V[i])
                    if n @ V[i] < 0:
                        f = [i, k, j]
                    faces.append(f)
    assert len(faces) == 20
    return V * (edge / 2.0), np.array(faces)


def icosahedral_rotations() -> np.ndarray:
    """The 60 proper rotations of the icosahedron returned by `icosahedron()`, shape (60, 3, 3)."""
    V, F = icosahedron()
    nb0 = [j for j in range(12) if np.isclose(np.linalg.norm(V[0] - V[j]), 2.0)]

    def frame(i: int, j: int) -> np.ndarray:
        a, b = V[i], V[j]
        return np.stack([a, b, np.cross(a, b)], axis=1)

    F0inv = np.linalg.inv(frame(0, nb0[0]))
    Rs = []
    for i in range(12):
        for j in range(12):
            if np.isclose(np.linalg.norm(V[i] - V[j]), 2.0):
                R = frame(i, j) @ F0inv
                Rs.append(R)
    Rs = np.array(Rs)
    assert len(Rs) == 60 and np.allclose(np.linalg.det(Rs), 1.0)
    return Rs


def triangulation_number(h: int, k: int) -> int:
    return h * h + h * k + k * k


@dataclass(frozen=True)
class FoldedGraph:
    """Tiling graph on the icosahedron surface (before sphere projection and center insertion)."""

    tiling: Tiling
    h: int
    k: int
    X: np.ndarray  # (N, 3) on the icosahedron surface
    edges: np.ndarray  # (E, 2)
    faces: list[np.ndarray]  # polygons, counter-clockwise seen from outside
    face_ngon: np.ndarray  # actual polygon size on the shell
    face_type: np.ndarray  # planar polygon size (corner faces have ngon = 5/6 of type)
    face_is_corner: np.ndarray  # bool, the 12 polygons centred on 5-fold axes
    provenance: np.ndarray  # (N, 4) = (icosa face, n1, n2, basis index) of first copy
    icosa_vertices: np.ndarray  # (12, 3), same scale as X

    @property
    def T(self) -> int:
        return triangulation_number(self.h, self.k)

    @property
    def L(self) -> float:
        """Icosahedron edge length."""
        return self.tiling.A * np.sqrt(self.T)


def _sites_in_triangle(tiling: Tiling, P: np.ndarray, Q: np.ndarray, h: int, k: int):
    corners = np.array([[0, 0], [h, k], [-k, h + k]])
    lo = corners.min(axis=0) - 2
    hi = corners.max(axis=0) + 2
    xy, ids = tiling.points(range(lo[0], hi[0] + 1), range(lo[1], hi[1] + 1))
    M = np.stack([P, Q], axis=1)
    lam12 = np.linalg.solve(M, xy.T).T
    lam = np.c_[1.0 - lam12.sum(axis=1), lam12]
    keep = np.all(lam >= -1e-9, axis=1)
    return lam[keep], ids[keep]


def fold(tiling: Tiling | str, h: int, k: int, merge_tol: float = 1e-6) -> FoldedGraph:
    """Build the closed tiling graph on an icosahedron for the (h, k) net."""
    if isinstance(tiling, str):
        tiling = get_tiling(tiling)
    if h < 0 or k < 0 or h + k == 0:
        raise ValueError("need h, k >= 0, not both zero")
    P = h * tiling.a1 + k * tiling.a2
    Q = rot2(np.pi / 3) @ P
    lam, ids = _sites_in_triangle(tiling, P, Q, h, k)

    L = float(np.linalg.norm(P))
    V, F = icosahedron(edge=L)
    X_all = np.concatenate([lam @ V[f] for f in F])
    prov_all = np.concatenate([np.c_[np.full(len(ids), fi), ids] for fi in range(len(F))])

    reps, _ = merge_points(X_all, merge_tol * tiling.A)
    X = X_all[reps]
    prov = prov_all[reps]

    edges = bonds_by_length(X, BOND_LO, BOND_HI)
    rot = rotation_system(X, edges, X)
    faces = trace_faces(rot)
    ngon = np.array([len(f) for f in faces])

    # Corner polygons sit on the 12 five-fold axes (icosahedron vertices).
    if tiling.center_ngon == 1:
        is_corner = np.zeros(len(faces), dtype=bool)
        ftype = ngon.copy()
    else:
        cent = np.array([X[f].mean(axis=0) for f in faces])
        cdir = cent / np.linalg.norm(cent, axis=1, keepdims=True)
        vdir = V / np.linalg.norm(V, axis=1, keepdims=True)
        is_corner = np.max(cdir @ vdir.T, axis=1) > 1.0 - 1e-9
        # The 60 degree wedge removes n/6 sides: hexagon -> pentagon, 12-gon -> decagon.
        assert np.all(ngon[is_corner] == tiling.center_ngon * 5 // 6)
        ftype = np.where(is_corner, tiling.center_ngon, ngon)
    return FoldedGraph(tiling, h, k, X, edges, faces, ngon, ftype, is_corner, prov, V)
