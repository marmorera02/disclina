"""Planar triangular-lattice disk with one 5-fold disclination.

Five 60-degree sectors of the triangular lattice are glued around an apex, giving the apex
coordination 5. The flat embedding (polar angle scaled by 6/5) carries the disclination's
in-plane strain; relaxing it tests the buckling threshold gamma ~ 154.
"""

from __future__ import annotations

import numpy as np


def disk_disclination(N: int):
    """Mesh of 5 glued 60-deg sectors, radius N bonds.

    Returns (X0, edges, dihedrals): X0 flat strained positions (n, 3), edges (E, 2), interior
    dihedrals (D, 4) as (i, j, k, l) with triangles (i, j, k) and (j, i, l). All rest lengths
    are 1 (unit lattice constant)."""
    ids: dict[tuple[int, int, int] | str, int] = {}

    def canon(k, a, b):
        while True:
            if a < 0:
                k, a, b = (k + 1) % 5, a + b, -a
            elif b < 0:
                k, a, b = (k - 1) % 5, -b, a + b
            elif b == 0 and a == 0:
                return "apex"
            elif b == 0:
                k, a, b = (k - 1) % 5, 0, a
            else:
                return (k, a, b)

    def node(key):
        if key not in ids:
            ids[key] = len(ids)
        return ids[key]

    node("apex")
    e1, e2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])
    pos = {"apex": np.zeros(2)}
    for k in range(5):
        for b in range(1, N + 1):
            for a in range(0, N - b + 1):
                v = a * e1 + b * e2
                r, phi = np.hypot(*v), np.arctan2(v[1], v[0])
                phi_flat = k * np.pi / 3 + phi
                pos[(k, a, b)] = r * np.array(
                    [np.cos(phi_flat * 6 / 5), np.sin(phi_flat * 6 / 5)])
                node((k, a, b))

    tris = set()
    for k in range(5):
        for b in range(0, N):
            for a in range(0, N - b):
                tris.add(tuple(node(canon(k, *ab))
                               for ab in ((a, b), (a + 1, b), (a, b + 1))))
                if a + b + 2 <= N:
                    tris.add(tuple(node(canon(k, *ab))
                                   for ab in ((a + 1, b), (a + 1, b + 1), (a, b + 1))))
    tris = np.array(sorted(tris), dtype=np.int64)

    half = {}
    for a, b, c in tris:
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            assert (u, v) not in half, "mesh not consistently oriented"
            half[(int(u), int(v))] = int(w)
    edges, dihedrals = [], []
    for (u, v), w1 in half.items():
        if (v, u) in half:
            if u > v:
                continue
            edges.append((u, v))
            dihedrals.append((u, v, w1, half[(v, u)]))
        else:  # boundary edge: present in one orientation only
            edges.append((min(u, v), max(u, v)))
    X0 = np.zeros((len(ids), 3))
    for key, i in ids.items():
        X0[i, :2] = pos[key]
    return X0, np.array(edges, dtype=np.int64), np.array(dihedrals, dtype=np.int64)
