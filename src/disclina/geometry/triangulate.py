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
from .tube import TubeGraph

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
    """Triangulated shell, closed (icosahedral) or open (tube). Arrays are numpy; JAX conversion
    happens in energy/."""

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
    # bond direction class (0, 1, 2) of every tiling edge of a triangular tube, -1 elsewhere
    edge_class: np.ndarray | None = None

    @property
    def N(self) -> int:
        return len(self.X0)

    @property
    def edge_species(self) -> np.ndarray:
        """(E, 2) species of the polygons on either side of each edge."""
        return self.face_species[self.edge_faces]

    def has_species(self, s: int) -> bool:
        return bool(np.any(self.face_species == s))

    @property
    def boundary_halfedges(self) -> np.ndarray:
        """(B, 2) directed half-edges (i -> j, interior on the left) that have no twin: the free
        rims of an open shell. Empty for a closed shell."""
        have = {(int(a), int(b)) for t in self.tris for a, b in ((t[0], t[1]), (t[1], t[2]),
                                                                  (t[2], t[0]))}
        out = [(a, b) for a, b in have if (b, a) not in have]
        return np.array(sorted(out), dtype=np.int64).reshape(-1, 2)

    @property
    def is_open(self) -> bool:
        return len(self.boundary_halfedges) > 0

    @property
    def edge_is_boundary(self) -> np.ndarray:
        """(E,) True for tiling edges with a polygon on one side only."""
        return (self.edge_kind == TILING_EDGE) & (self.edge_faces[:, 0] == self.edge_faces[:, 1])


def sphere_radius(A: float, T: int) -> float:
    """Radius of the sphere with the same area as the planar net."""
    return A * np.sqrt(5.0 * np.sqrt(3.0) * T / (4.0 * np.pi))


def build_shell(
    lattice: str | FoldedGraph | TubeGraph,
    h: int | None = None,
    k: int | None = None,
    species_map: dict[int, str] | None = None,
) -> Shell:
    """Triangulated shell from a folded icosahedral graph, or from a rolled `TubeGraph` (open)."""
    tube = isinstance(lattice, TubeGraph)
    fg = lattice if isinstance(lattice, FoldedGraph | TubeGraph) else fold(lattice, h, k)
    name = fg.tiling.name
    smap = species_map if species_map is not None else DEFAULT_SPECIES[name]
    missing = set(np.unique(fg.face_type).tolist()) - set(smap)
    if missing:
        raise ValueError(f"species_map for {name} lacks polygon types {sorted(missing)}")

    nv = len(fg.X)
    if tube:
        R0 = fg.R0

        def project(P):  # radially onto the cylinder, axial coordinate kept
            r = np.linalg.norm(P[:, :2], axis=1, keepdims=True)
            return np.c_[P[:, :2] / r * R0, P[:, 2]]
    else:
        R0 = sphere_radius(fg.tiling.A, fg.T)

        def project(P):
            return P / np.linalg.norm(P, axis=1, keepdims=True) * R0
    Xv = project(fg.X)

    face_species = np.array([SPECIES.index(smap[int(t)]) for t in fg.face_type])
    face_center = -np.ones(len(fg.faces), dtype=np.int64)
    centers = []
    for p, f in enumerate(fg.faces):
        if len(f) > 3:
            face_center[p] = nv + len(centers)
            centers.append(project(Xv[f].mean(axis=0)[None])[0])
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

    if tube:
        Cn = 2.0 * np.pi * R0

        def wrapped(d):
            d = np.array(d, float)
            d[0] -= Cn * np.rint(d[0] / Cn)
            return d

        def tile_len(a, b):  # strained planar distance (no pre-stress: rest length = geometry)
            return float(np.hypot(*wrapped(fg.uv[b] - fg.uv[a])))

        def spoke_len(p, vtx):
            f = fg.faces[p]
            ref = fg.uv[f[0]]
            pts = np.array([ref + wrapped(fg.uv[w] - ref) for w in f])
            return float(np.hypot(*(pts[list(f).index(vtx)] - pts.mean(axis=0))))
    else:
        def tile_len(a, b):
            return 1.0

        def spoke_len(p, vtx):
            return circumradius(int(fg.face_type[p]))

    bond_dirs = fg.bond_dirs if tube else None
    eclass = []

    def bond_class(a, b):
        if bond_dirs is None:
            return -1
        d = wrapped(fg.uv[b] - fg.uv[a])
        cos = np.abs(bond_dirs @ d) / (np.linalg.norm(bond_dirs, axis=1) * np.linalg.norm(d))
        return int(np.argmax(cos))

    edges, kind, efaces, l0, dihed, dedge = [], [], [], [], [], []
    for (u, v), (t1, w1) in half.items():
        if (v, u) not in half:
            # free rim of an open shell: one polygon, no hinge
            if not tube:
                raise RuntimeError(f"edge {(u, v)} has only one triangle: mesh not closed")
            edges.append((min(u, v), max(u, v)))
            kind.append(TILING_EDGE)
            efaces.append((tri_face[t1], tri_face[t1]))
            l0.append(tile_len(u, v))
            eclass.append(bond_class(u, v))
            continue
        if u > v:
            continue
        t2, w2 = half[(v, u)]
        e = len(edges)
        edges.append((u, v))
        p1, p2 = tri_face[t1], tri_face[t2]
        is_spoke = u >= nv or v >= nv
        kind.append(SPOKE_EDGE if is_spoke else TILING_EDGE)
        efaces.append((p1, p2))
        l0.append(spoke_len(p1, min(u, v)) if is_spoke else tile_len(u, v))
        eclass.append(-1 if is_spoke else bond_class(u, v))
        dihed.append((u, v, w1, w2))
        dedge.append(e)

    if tube:
        meta = dict(
            lattice=name, shape="tube", n=fg.n, m=fg.m, length=fg.length, A=fg.tiling.A, R0=R0,
            chiral=fg.chiral, species_map={int(a): b for a, b in smap.items()},
            n_vertices=nv, n_centers=len(centers),
        )
    else:
        meta = dict(
            lattice=name, shape="sphere", h=fg.h, k=fg.k, T=fg.T, A=fg.tiling.A, R0=R0,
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
        edge_class=np.array(eclass, dtype=np.int64) if tube and bond_dirs is not None else None,
    )
