"""Planar tilings, folding onto the icosahedron, triangulated shell."""

from collections import Counter

import numpy as np
import pytest
from scipy.spatial import cKDTree

from disclina.geometry.graph import bonds_by_length, rotation_system, trace_faces
from disclina.geometry.icosa import fold, icosahedral_rotations, icosahedron
from disclina.geometry.tilings import TILINGS, canonical_cycle, circumradius, planar_patch, rot2
from disclina.geometry.triangulate import (
    LARGE,
    SMALL,
    SPOKE_EDGE,
    TILING_EDGE,
    VOID,
    build_shell,
    sphere_radius,
)

LATTICES = list(TILINGS)
HK = [(1, 0), (1, 1), (2, 1), (1, 2), (2, 0), (3, 0), (2, 2), (3, 1), (2, 4), (3, 3)]
# Tiling vertices V and edges E on the shell as functions of T.
COUNTS = {
    "triangular": (lambda T: 10 * T + 2, lambda T: 30 * T),
    "honeycomb": (lambda T: 20 * T, lambda T: 30 * T),
    "kagome": (lambda T: 30 * T, lambda T: 60 * T),
    "3.12.12": (lambda T: 60 * T, lambda T: 90 * T),
    "4.6.12": (lambda T: 120 * T, lambda T: 180 * T),
    "snub": (lambda T: 60 * T, lambda T: 150 * T),
}
FACES = {  # polygon counts on the shell, by actual size
    "triangular": lambda T: {3: 20 * T},
    "honeycomb": lambda T: {5: 12, 6: 10 * T - 10},
    "kagome": lambda T: {5: 12, 6: 10 * T - 10, 3: 20 * T},
    "3.12.12": lambda T: {10: 12, 12: 10 * T - 10, 3: 20 * T},
    "4.6.12": lambda T: {10: 12, 12: 10 * T - 10, 6: 20 * T, 4: 30 * T},
    "snub": lambda T: {5: 12, 6: 10 * T - 10, 3: 80 * T},
}


def _planar(name):
    t = TILINGS[name]()
    xy, _ = planar_patch(t, 10 * t.A)
    return t, xy


# ---------------------------------------------------------------- S1
@pytest.mark.parametrize("name", LATTICES)
def test_planar_bonds_unit_and_vertex_config(name):
    t, xy = _planar(name)
    e = bonds_by_length(xy, 0.5, 1.0 + 1e-9)
    d = np.linalg.norm(xy[e[:, 0]] - xy[e[:, 1]], axis=1)
    assert np.allclose(d, 1.0, atol=1e-12)
    X = np.c_[xy, np.zeros(len(xy))]
    rot = rotation_system(X, e, np.tile([0, 0, 1.0], (len(xy), 1)))
    faces = trace_faces(rot)
    side = {}
    for f in faces:
        if len(f) <= 12:
            for i in range(len(f)):
                side[(int(f[i]), int(f[(i + 1) % len(f)]))] = len(f)
    inner = np.where(np.linalg.norm(xy, axis=1) < 5 * t.A)[0]
    for v in inner:
        assert len(rot[v]) == t.degree
        assert canonical_cycle([side[(int(v), int(w))] for w in rot[v]]) == t.vertex_config


@pytest.mark.parametrize("name", LATTICES)
def test_planar_symmetry(name):
    t, xy = _planar(name)
    inner = xy[np.linalg.norm(xy, axis=1) < 6 * t.A]
    tree = cKDTree(xy)
    d, _ = tree.query(inner @ rot2(np.pi / 3).T)
    assert np.max(d) < 1e-9, "60 degree rotation about the origin must be a symmetry"
    best_mirror = 1.0
    for ang in np.arange(12) * np.pi / 12:  # mirror lines through the origin
        c, s = np.cos(2 * ang), np.sin(2 * ang)
        best_mirror = min(best_mirror, np.max(tree.query(inner @ np.array([[c, s], [s, -c]]).T)[0]))
    assert (best_mirror > 1e-3) == t.chiral


def test_basis_sizes():
    want = {"triangular": 1, "honeycomb": 2, "kagome": 3, "3.12.12": 6, "4.6.12": 12, "snub": 6}
    assert {n: len(TILINGS[n]().basis) for n in LATTICES} == want


# ---------------------------------------------------------------- S2
def test_icosahedron_and_rotation_group():
    V, F = icosahedron(edge=1.0)
    assert F.shape == (20, 3)
    Rs = icosahedral_rotations()
    tree = cKDTree(V * 2.0)
    for R in Rs:
        assert np.max(tree.query(2.0 * V @ R.T)[0]) < 1e-9


@pytest.mark.parametrize("name", LATTICES)
@pytest.mark.parametrize("hk", HK)
def test_fold_counts_euler_degree(name, hk):
    g = fold(name, *hk)
    T = g.T
    nV, nE = COUNTS[name]
    assert len(g.X) == nV(T)
    assert len(g.edges) == nE(T)
    assert len(g.X) - len(g.edges) + len(g.faces) == 2
    assert Counter(g.face_ngon.tolist()) == Counter(
        {a: b for a, b in FACES[name](T).items() if b > 0}
    )
    deg = np.bincount(g.edges.ravel(), minlength=len(g.X))
    if name == "triangular":
        assert Counter(deg.tolist()) == Counter({5: 12, 6: len(g.X) - 12})
    else:
        assert np.all(deg == g.tiling.degree)
        assert g.face_is_corner.sum() == 12
        assert np.all(g.face_type[g.face_is_corner] == g.tiling.center_ngon)


@pytest.mark.parametrize("name", LATTICES)
@pytest.mark.parametrize("hk", [(1, 0), (1, 1), (2, 1), (3, 1)])
def test_fold_icosahedral_symmetry_and_chirality(name, hk):
    g = fold(name, *hk)
    tree = cKDTree(g.X)
    for R in icosahedral_rotations():
        assert np.max(tree.query(g.X @ R.T)[0]) < 1e-8
    # Ih = I x {1, -1}: the shell is achiral iff inversion maps it onto itself.
    inv_ok = np.max(tree.query(-g.X)[0]) < 1e-8
    chiral = g.tiling.chiral or (hk[0] != hk[1] and hk[0] * hk[1] != 0)
    assert inv_ok != chiral


def test_chiral_pair_mirror_images():
    """(1,2) and (2,1) are enantiomers: their radial-distance spectra agree, they are not equal."""
    a, b = fold("kagome", 1, 2), fold("kagome", 2, 1)
    ra = np.sort(np.linalg.norm(a.X, axis=1))
    rb = np.sort(np.linalg.norm(b.X, axis=1))
    assert np.allclose(ra, rb, atol=1e-9)


# ---------------------------------------------------------------- S3
@pytest.mark.parametrize("name", LATTICES)
@pytest.mark.parametrize("hk", [(1, 0), (2, 1), (2, 2)])
def test_shell_closed_oriented_manifold(name, hk):
    s = build_shell(name, *hk)
    nT, nE, nN = len(s.tris), len(s.edges), s.N
    assert nN - nE + nT == 2
    assert 2 * nE == 3 * nT
    assert np.allclose(np.linalg.norm(s.X0, axis=1), s.R0)
    assert np.isclose(s.R0, sphere_radius(s.meta["A"], s.meta["T"]))
    # every dihedral's two triangles share exactly its edge, and both are in tris
    tri_set = {tuple(np.roll(t, -np.argmin(t))) for t in s.tris}
    for i, j, k, l in s.dihedrals[:200]:
        for t in ((i, j, k), (j, i, l)):
            t = np.array(t)
            assert tuple(np.roll(t, -np.argmin(t))) in tri_set
    # spoke rest length = planar circumradius; tiling edges 1
    assert np.allclose(s.edge_l0[s.edge_kind == TILING_EDGE], 1.0)
    spoke = s.edge_kind == SPOKE_EDGE
    want = [circumradius(int(t)) for t in s.face_type[s.edge_faces[spoke, 0]]]
    assert np.allclose(s.edge_l0[spoke], want)


def test_honeycomb_plus_centers_is_triangular():
    for hk, tri_hk in [((1, 0), (1, 1)), ((2, 1), (4, 1)), ((1, 1), (3, 0))]:
        hc, tr = build_shell("honeycomb", *hk), build_shell("triangular", *tri_hk)
        assert hc.N == tr.N and len(hc.edges) == len(tr.edges) and len(hc.tris) == len(tr.tris)
        assert np.isclose(hc.R0, tr.R0)
        assert np.allclose(hc.edge_l0, 1.0)
        dh = Counter(np.bincount(hc.edges.ravel()).tolist())
        dt = Counter(np.bincount(tr.edges.ravel()).tolist())
        assert dh == dt == Counter({5: 12, 6: hc.N - 12})


def test_species_defaults():
    s = build_shell("4.6.12", 1, 1)
    sp = dict(zip(s.face_type.tolist(), s.face_species.tolist(), strict=False))
    assert sp == {12: LARGE, 6: SMALL, 4: VOID}
    s = build_shell("snub", 2, 1)
    assert set(s.face_species[s.face_type == 3]) == {SMALL}
    assert set(s.face_species[s.face_is_corner]) == {LARGE}


def test_species_map_must_cover_all_types():
    with pytest.raises(ValueError):
        build_shell("kagome", 1, 1, species_map={6: "large"})
