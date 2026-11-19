"""Shell variants: deleting tiles (e.g. the 12 pentons of a herpesvirus capsid)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .triangulate import Shell


def pentamer_ids(shell: Shell) -> np.ndarray:
    """Polygons at the 12 icosahedral vertices (hexagons / 12-gons that became pentagons /
    decagons)."""
    return np.where(shell.face_is_corner)[0]


def neighbour_triangles(shell: Shell, face_ids) -> np.ndarray:
    """Triangular polygons sharing an edge with any of `face_ids`."""
    fs = set(int(f) for f in face_ids)
    out = set()
    for a, b in shell.edge_faces:
        a, b = int(a), int(b)
        if a != b and (a in fs) != (b in fs):
            other = b if a in fs else a
            if shell.face_type[other] == 3:
                out.add(other)
    return np.array(sorted(out), dtype=np.int64)


def remove_faces(shell: Shell, face_ids) -> Shell:
    """Shell with the given polygons deleted, leaving holes.

    Removed: the polygons' triangles, the spokes inside them, hinges across any edge that touches
    a removed polygon, and nodes left unused (typically the polygon centres). Rim edges shared
    with a kept polygon stay as free edges. Node indices are renumbered; `faces` keeps polygon
    ids (removed polygons keep empty vertex lists)."""
    rem = np.zeros(len(shell.faces), bool)
    rem[np.asarray(list(face_ids), dtype=np.int64)] = True
    tkeep = ~rem[shell.tri_face]
    ekeep = ~(rem[shell.edge_faces[:, 0]] & rem[shell.edge_faces[:, 1]])
    dkeep = ~(rem[shell.edge_faces[shell.dihedral_edge, 0]]
              | rem[shell.edge_faces[shell.dihedral_edge, 1]])
    used = np.zeros(shell.N, bool)
    used[shell.tris[tkeep].ravel()] = True
    used[shell.edges[ekeep].ravel()] = True
    nmap = -np.ones(shell.N, dtype=np.int64)
    nmap[used] = np.arange(used.sum())
    emap = -np.ones(len(shell.edges), dtype=np.int64)
    emap[ekeep] = np.arange(ekeep.sum())
    faces = [nmap[f] if not rem[i] else np.array([], dtype=np.int64)
             for i, f in enumerate(shell.faces)]
    fc = np.where(shell.face_center >= 0, nmap[np.maximum(shell.face_center, 0)], -1)
    fc[rem] = -1
    return replace(
        shell, X0=shell.X0[used], n_vertices=int(used[:shell.n_vertices].sum()),
        node_face=shell.node_face[used], edges=nmap[shell.edges[ekeep]],
        edge_kind=shell.edge_kind[ekeep], edge_faces=shell.edge_faces[ekeep],
        edge_l0=shell.edge_l0[ekeep], tris=nmap[shell.tris[tkeep]], tri_face=shell.tri_face[tkeep],
        dihedrals=nmap[shell.dihedrals[dkeep]], dihedral_edge=emap[shell.dihedral_edge[dkeep]],
        faces=faces, face_center=fc, meta=dict(shell.meta, removed=int(rem.sum())),
        edge_class=None if shell.edge_class is None else shell.edge_class[ekeep])
