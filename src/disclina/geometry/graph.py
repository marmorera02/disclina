"""Graph helpers shared by planar tilings and folded shells: bonds, merging, faces."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def bonds_by_length(X: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """All pairs (i < j) with lo <= |x_i - x_j| <= hi, sorted."""
    pairs = cKDTree(X).query_pairs(hi, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    d = np.linalg.norm(X[pairs[:, 0]] - X[pairs[:, 1]], axis=1)
    pairs = np.sort(pairs[d >= lo], axis=1)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def merge_points(X: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Cluster points closer than `tol`. Returns (representative per cluster, label per point).

    Labels are ordered by first occurrence, so provenance of the first copy is kept.
    """
    n = len(X)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(X).query_pairs(tol, output_type="ndarray"):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n)])
    reps, labels = np.unique(roots, return_inverse=True)
    return reps, labels


def adjacency(n: int, edges: np.ndarray) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(int(j))
        adj[j].append(int(i))
    return adj


def rotation_system(X: np.ndarray, edges: np.ndarray, normals: np.ndarray) -> list[np.ndarray]:
    """Neighbours of every node sorted counter-clockwise about its normal."""
    adj = adjacency(len(X), edges)
    out = []
    for i, nb in enumerate(adj):
        nb = np.array(nb, dtype=np.int64)
        n = normals[i] / np.linalg.norm(normals[i])
        d = X[nb] - X[i]
        d = d - np.outer(d @ n, n)
        e1 = d[0] / np.linalg.norm(d[0])
        e2 = np.cross(n, e1)
        ang = np.arctan2(d @ e2, d @ e1)
        out.append(nb[np.argsort(ang)])
    return out


def trace_faces(rot: list[np.ndarray]) -> list[np.ndarray]:
    """Trace all faces of an embedded graph; faces come out counter-clockwise about the normal.

    For half-edge u -> v the next half-edge is v -> w, with w the neighbour of v that precedes u
    in v's counter-clockwise order.
    """
    pos = [{int(w): k for k, w in enumerate(r)} for r in rot]
    seen: set[tuple[int, int]] = set()
    faces = []
    for u in range(len(rot)):
        for v in rot[u]:
            v = int(v)
            if (u, v) in seen:
                continue
            face = []
            a, b = u, v
            while (a, b) not in seen:
                seen.add((a, b))
                face.append(a)
                r = rot[b]
                w = int(r[(pos[b][a] - 1) % len(r)])
                a, b = b, w
            faces.append(np.array(face, dtype=np.int64))
    return faces
