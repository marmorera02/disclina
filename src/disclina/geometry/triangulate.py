"""Turn a folded tiling into a triangulated shell.

Every polygon with more than three sides gets a centre node joined by spokes to its vertices.
Species are attached to polygons; stiffness is assigned later from species (energy/assign.py),
so one Shell serves a whole parameter scan.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .icosa import FoldedGraph, fold
from .tilings import circumradius

SPECIES = ("large", "small", "void")
LARGE, SMALL, VOID = 0, 1, 2
TILING_EDGE, SPOKE_EDGE = 0, 1

# Planar polygon type -> species. User decision 2026-11-11 for 4.6.12.
DEFAULT_SPECIES: dict[str, dict[int, str]] = {
    "triangular": {3: "large"},
    "honeycomb": {6: "large"},
    "kagome": {6: "large", 3: "small"},
    "3.12.12": {12: "large", 3: "small"},
    "4.6.12": {12: "large", 6: "small", 4: "void"},
    "snub": {6: "large", 3: "small"},
}


@dataclass(frozen=True)
class Shell:
    """Triangulated icosahedral shell. Arrays are numpy; JAX conversion happens in energy/."""

    X0: np.ndarray  # (N, 3) reference positions on the sphere of radius R0
    R0: float
    n_vertices: int  # tiling vertices come first, polygon centres after
    node_face: np.ndarray  # (N,) polygon index for centre nodes, -1 for tiling vertices
    edges: np.ndarray  # (E, 2)
    edge_kind: np.ndarray  # (E,) TILING_EDGE or SPOKE_EDGE
    edge_faces: np.ndarray  # (E, 2) polygons on either side (equal for spokes)
    edge_l0: np.ndarray  # (E,) rest length
    tris: np.ndarray  # (F, 3) outward counter-clockwise
    tri_face: np.ndarray  # (F,) polygon each triangle belongs to
    dihedrals: np.ndarray  # (D, 4) = (i, j, k, l): tris (i, j, k) and (j, i, l)
    dihedral_edge: np.ndarray  # (D,) index into edges
    faces: list[np.ndarray]  # polygons as vertex index lists (counter-clockwise from outside)
    face_type: np.ndarray  # planar polygon size
    face_species: np.ndarray  # LARGE / SMALL / VOID
    face_is_corner: np.ndarray
    face_center: np.ndarray  # (P,) centre node index or -1 (triangles)
    meta: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return len(self.X0)

    @property
    def edge_species(self) -> np.ndarray:
        """(E, 2) species of the polygons on either side of each edge."""
        return self.face_species[self.edge_faces]

    def has_species(self, s: int) -> bool:
        return bool(np.any(self.face_species == s))


def sphere_radius(A: float, T: int) -> float:
    """Radius of the sphere with the same area as the planar net."""
    return A * np.sqrt(5.0 * np.sqrt(3.0) * T / (4.0 * np.pi))


def build_shell(
    lattice: str | FoldedGraph,
    h: int | None = None,
    k: int | None = None,
    species_map: dict[int, str] | None = None,
) -> Shell:
    fg = lattice if isinstance(lattice, FoldedGraph) else fold(lattice, h, k)
    name = fg.tiling.name
    smap = species_map if species_map is not None else DEFAULT_SPECIES[name]
    missing = set(np.unique(fg.face_type).tolist()) - set(smap)
    if missing:
        raise ValueError(f"species_map for {name} lacks polygon types {sorted(missing)}")

    nv = len(fg.X)
    R0 = sphere_radius(fg.tiling.A, fg.T)
    Xv = fg.X / np.linalg.norm(fg.X, axis=1, keepdims=True) * R0

    face_species = np.array([SPECIES.index(smap[int(t)]) for t in fg.face_type])
    face_center = -np.ones(len(fg.faces), dtype=np.int64)
    centers = []
    for p, f in enumerate(fg.faces):
        if len(f) > 3:
            face_center[p] = nv + len(centers)
            c = Xv[f].mean(axis=0)
            centers.append(c / np.linalg.norm(c) * R0)
    X0 = np.concatenate([Xv, np.array(centers).reshape(-1, 3)])
    node_face = -np.ones(len(X0), dtype=np.int64)
    node_face[face_center[face_center >= 0]] = np.where(face_center >= 0)[0]

    tris, tri_face = [], []
    for p, f in enumerate(fg.faces):
        if face_center[p] < 0:
            tris.append(f.copy())
            tri_face.append(p)
        else:
            c = face_center[p]
            for i in range(len(f)):
                tris.append(np.array([c, f[i], f[(i + 1) % len(f)]]))
                tri_face.append(p)
    tris = np.array(tris, dtype=np.int64)
    tri_face = np.array(tri_face, dtype=np.int64)

    # Directed half-edges -> triangle; every undirected edge must have exactly two.
    half: dict[tuple[int, int], tuple[int, int]] = {}
    for t, (a, b, c) in enumerate(tris):
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            key = (int(u), int(v))
            if key in half:
                raise RuntimeError(f"half-edge {key} used twice: mesh not oriented")
            half[key] = (t, int(w))

    edges, kind, efaces, l0, dihed, dedge = [], [], [], [], [], []
    for (u, v), (t1, w1) in half.items():
        if u > v:
            continue
        if (v, u) not in half:
            raise RuntimeError(f"edge {(u, v)} has only one triangle: mesh not closed")
        t2, w2 = half[(v, u)]
        e = len(edges)
        edges.append((u, v))
        p1, p2 = tri_face[t1], tri_face[t2]
        is_spoke = u >= nv or v >= nv
        kind.append(SPOKE_EDGE if is_spoke else TILING_EDGE)
        efaces.append((p1, p2))
        l0.append(circumradius(int(fg.face_type[p1])) if is_spoke else 1.0)
        dihed.append((u, v, w1, w2))
        dedge.append(e)

    meta = dict(
        lattice=name, h=fg.h, k=fg.k, T=fg.T, A=fg.tiling.A, R0=R0,
        chiral=bool(fg.tiling.chiral or (fg.h != fg.k and fg.h * fg.k != 0)),
        species_map={int(a): b for a, b in smap.items()},
        n_vertices=nv, n_centers=len(centers),
    )
    return Shell(
        X0=X0, R0=R0, n_vertices=nv, node_face=node_face,
        edges=np.array(edges, dtype=np.int64), edge_kind=np.array(kind, dtype=np.int8),
        edge_faces=np.array(efaces, dtype=np.int64), edge_l0=np.array(l0),
        tris=tris, tri_face=tri_face,
        dihedrals=np.array(dihed, dtype=np.int64), dihedral_edge=np.array(dedge, dtype=np.int64),
        faces=fg.faces, face_type=fg.face_type.copy(), face_species=face_species,
        face_is_corner=fg.face_is_corner.copy(), face_center=face_center, meta=meta,
    )
