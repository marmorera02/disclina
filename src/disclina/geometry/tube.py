"""Roll a planar Archimedean tiling into an open tube (helical lattice).

The chiral vector C = n a1 + m a2 closes the strip around the axis, exactly as (h, k) closes the
net around an icosahedron. Circumference |C|, radius R0 = |C| / 2 pi. (n, 0) and (n, n) are the
achiral tubes, any other (n, m) is a helical lattice: the protein rows wind around the axis with
a pitch set by (n, m). Helical capsids (TMV, filamentous phages), flagellar filaments, microtubules
and nanotubes are all of this kind.

The map (u, v) -> (R0 cos t, R0 sin t, v), t = 2 pi u / |C|, is a proper rotation of the planar
frame (u along C, v along the axis), so no face is ever mirrored and the chirality of the lattice
is kept. Bonds are detected in the unrolled plane (exact unit length) with the wrap-around taken
into account, faces are traced on the cylinder, and only complete polygons are kept. The two ends
are therefore free rims, ragged where the strip cuts through the tiling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .graph import rotation_system, trace_faces
from .tilings import Tiling, get_tiling

MIN_CIRCUMFERENCE = 2.5  # in edge lengths; below this a bond can wrap twice
CHIRAL_TOL = 0.05  # a strained lattice counts as mirror symmetric within this (lattice units)


@dataclass(frozen=True)
class TubeGraph:
    """Tiling graph on an open cylinder. Same role as `icosa.FoldedGraph` for closed shells."""

    tiling: Tiling
    n: int
    m: int
    length: float  # axial extent of the strip, in edge lengths
    R0: float
    X: np.ndarray  # (N, 3) on the cylinder, axis = z, z from 0 to ~length
    uv: np.ndarray  # (N, 2) unrolled planar coordinates
    edges: np.ndarray  # (E, 2)
    faces: list[np.ndarray]  # complete polygons, counter-clockwise seen from outside
    face_ngon: np.ndarray
    provenance: np.ndarray  # (N, 3) = (n1, n2, basis index)
    F: np.ndarray = field(default_factory=lambda: np.eye(2))  # lattice strain, planar -> strained
    a1: np.ndarray | None = None  # strained lattice vectors (the tiling's own when unstrained)
    a2: np.ndarray | None = None
    bond_dirs: np.ndarray | None = None  # (3, 2) bond vectors a1, a2, a2 - a1 in the tube frame
    # (triangular lattice only): the three bond direction classes

    @property
    def strained(self) -> bool:
        return not np.allclose(self.F, np.eye(2))

    @property
    def face_type(self) -> np.ndarray:
        """Polygon size of the planar tiling; a tube has no disclinations, so it equals ngon."""
        return self.face_ngon

    @property
    def face_is_corner(self) -> np.ndarray:
        return np.zeros(len(self.faces), dtype=bool)

    @property
    def circumference(self) -> float:
        return 2.0 * np.pi * self.R0

    @property
    def chiral(self) -> bool:
        """True if the tube is not its own mirror image. For a strained lattice the lattice itself
        must be mirror symmetric about the chiral vector (an oblique lattice is not), to within
        CHIRAL_TOL lattice units (measured lattices are never exactly symmetric)."""
        if self.tiling.chiral or (self.m != 0 and self.m != self.n):
            return True
        if not self.strained:
            return False
        C = self.n * self.a1 + self.m * self.a2
        c = C / np.linalg.norm(C)
        refl = 2.0 * np.outer(c, c) - np.eye(2)
        M = np.stack([self.a1, self.a2], axis=1)
        f = np.linalg.solve(M, refl @ M)
        return bool(np.max(np.abs(f - np.rint(f))) > CHIRAL_TOL)

    @property
    def helix_angle_deg(self) -> float:
        """Angle between the chiral vector and the a1 direction (0 for (n, 0), 30 for (n, n) in
        the ideal lattice)."""
        a1 = self.tiling.a1 if self.a1 is None else self.a1
        a2 = self.tiling.a2 if self.a2 is None else self.a2
        C = self.n * a1 + self.m * a2
        return float(np.degrees(np.arccos(np.clip(C @ a1 / (np.linalg.norm(C) * np.linalg.norm(a1)),
                                                  -1, 1))))


def chiral_vector(tiling: Tiling, n: int, m: int) -> np.ndarray:
    return n * tiling.a1 + m * tiling.a2


def _wrapped_bonds(xy0: np.ndarray, C0: np.ndarray, reps: int = 3) -> np.ndarray:
    """Unit-length pairs of the ideal (unstrained) planar tiling, with the chiral vector C0 as a
    period. Topology is decided in the ideal lattice, so a strained lattice has the same bonds."""
    N = len(xy0)
    shifts = range(-reps, reps + 1)
    ext = np.concatenate([xy0 + s * C0 for s in shifts])
    owner = np.tile(np.arange(N), len(shifts))
    hits = cKDTree(xy0).query_ball_tree(cKDTree(ext), 1.0 + 1e-6)
    out = set()
    for i, js in enumerate(hits):
        seen = set()
        for j in js:
            j0 = int(owner[j])
            if j0 == i or abs(np.linalg.norm(xy0[i] - ext[j]) - 1.0) > 1e-6:
                continue
            if j0 in seen:
                raise ValueError("circumference too small: a bond wraps around the tube twice")
            seen.add(j0)
            out.add((min(i, j0), max(i, j0)))
    return np.array(sorted(out), dtype=np.int64).reshape(-1, 2)


def _winding(theta: np.ndarray, face: np.ndarray) -> int:
    d = np.diff(np.r_[theta[face], theta[face[0]]])
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return int(np.rint(d.sum() / (2 * np.pi)))


def lattice_basis_strain(tiling: Tiling, a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """The planar map F that takes the tiling's own lattice vectors to (a1, a2)."""
    return np.stack([a1, a2], axis=1) @ np.linalg.inv(np.stack([tiling.a1, tiling.a2], axis=1))


def roll(tiling: Tiling | str, n: int, m: int, length: float,
         basis: tuple | None = None) -> TubeGraph:
    """Roll `tiling` into the (n, m) tube and keep a strip of axial length `length` (edge units).

    `basis` = (a1, a2), optional: strained lattice vectors that replace the tiling's own, in the
    same units (tiling edge = 1). The map F taking the ideal vectors to them is applied to every
    site, so the topology is the tiling's but bond lengths, angles and the circumference follow the
    strained lattice. C = n a1 + m a2 is then the chiral vector, in the strained lattice; this is
    the (a1, a2) basis that `capsid/helical.py` measures from a deposited structure. Rest lengths
    of the shell are taken from the strained geometry (no pre-stress)."""
    if isinstance(tiling, str):
        tiling = get_tiling(tiling)
    if n < 0 or m < 0 or n + m == 0:
        raise ValueError("need n, m >= 0, not both zero")
    if basis is None:
        F, a1, a2 = np.eye(2), tiling.a1, tiling.a2
    else:
        a1, a2 = (np.asarray(v, float) for v in basis)
        F = lattice_basis_strain(tiling, a1, a2)
        if np.linalg.det(F) <= 0:
            raise ValueError("the strained basis must keep the orientation of the lattice "
                             "(a2 counter-clockwise from a1): no mirror image")
    C0 = chiral_vector(tiling, n, m)
    C = n * a1 + m * a2
    Cn = float(np.linalg.norm(C))
    if Cn < MIN_CIRCUMFERENCE:
        raise ValueError(f"(n, m) = ({n}, {m}) gives circumference {Cn:.2f} a; need >= "
                         f"{MIN_CIRCUMFERENCE}")
    if length <= 0:
        raise ValueError("length must be positive")
    c_hat = C / Cn
    t_hat = np.array([-c_hat[1], c_hat[0]])  # +90 degrees: (c_hat, t_hat) is right-handed
    scale = float(np.linalg.norm(np.linalg.inv(F), 2))
    reach = int(np.ceil(scale * (Cn + length) / (tiling.A * np.sqrt(3) / 2))) + 3
    xy_ideal, ids = tiling.points(range(-reach, reach + 1), range(-reach, reach + 1))
    xy = xy_ideal @ F.T
    u, v = xy @ c_hat, xy @ t_hat
    eps = 1e-9
    keep = (u >= -eps) & (u < Cn - eps) & (v >= -eps) & (v <= length + eps)
    uv = np.c_[u[keep], v[keep]]
    xy0 = xy_ideal[keep]
    prov = ids[keep]
    uv[:, 0] = np.clip(uv[:, 0], 0.0, None)

    R0 = Cn / (2.0 * np.pi)
    theta = 2.0 * np.pi * uv[:, 0] / Cn
    X = np.c_[R0 * np.cos(theta), R0 * np.sin(theta), uv[:, 1]]
    edges = _wrapped_bonds(xy0, C0)
    rot = rotation_system(X, edges, np.c_[np.cos(theta), np.sin(theta), np.zeros(len(X))])
    faces = [f for f in trace_faces(rot)
             if len(f) in tiling.face_types and _winding(theta, f) == 0]
    if not faces:
        raise ValueError("strip too short: no complete polygon fits")

    # keep only vertices and edges that belong to a complete polygon
    used = np.unique(np.concatenate(faces))
    remap = -np.ones(len(X), dtype=np.int64)
    remap[used] = np.arange(len(used))
    faces = [remap[f] for f in faces]
    e = set()
    for f in faces:
        for i in range(len(f)):
            a, b = int(f[i]), int(f[(i + 1) % len(f)])
            e.add((min(a, b), max(a, b)))
    bond_dirs = None
    if tiling.name == "triangular":
        rot = np.array([[c_hat[0], c_hat[1]], [-c_hat[1], c_hat[0]]])  # C direction -> +x
        bond_dirs = np.array([rot @ a1, rot @ a2, rot @ (a2 - a1)])
    return TubeGraph(
        bond_dirs=bond_dirs,
        tiling=tiling, n=n, m=m, length=float(length), R0=R0, X=X[used], uv=uv[used],
        edges=np.array(sorted(e), dtype=np.int64), faces=faces,
        face_ngon=np.array([len(f) for f in faces]), provenance=prov[used],
        F=F, a1=a1, a2=a2,
    )
