"""Deleting tiles from a shell (geometry/variants.py)."""

import numpy as np

from disclina.energy.assign import Params
from disclina.energy.model import EnergyModel
from disclina.geometry.triangulate import build_shell
from disclina.geometry.variants import neighbour_triangles, pentamer_ids, remove_faces
from disclina.solve.minimize import relax


def test_pentons_removed_consistently():
    s = build_shell("kagome", 2, 1)
    pent = pentamer_ids(s)
    assert len(pent) == 12
    w = remove_faces(s, pent)
    assert w.N < s.N and len(w.tris) < len(s.tris)
    # every index valid, no edge or triangle refers to a removed node
    assert w.edges.min() >= 0 and w.tris.min() >= 0 and w.dihedrals.min() >= 0
    assert w.edges.max() < w.N and w.tris.max() < w.N
    assert w.dihedral_edge.max() < len(w.edges)
    # a hinge must reference exactly the edge it sits on
    for (i, j, _, _), e in zip(w.dihedrals[:50], w.dihedral_edge[:50], strict=True):
        assert set(w.edges[e]) == {i, j}
    # no isolated nodes remain
    assert len(np.unique(np.concatenate([w.edges.ravel(), w.tris.ravel()]))) == w.N


def test_removal_keeps_a_stress_free_reference_state():
    s = build_shell("kagome", 2, 1)
    w = remove_faces(s, pentamer_ids(s))
    m = EnergyModel(w)
    r = relax(m, Params(rho=1.0, kappa_large=0.05), seed=0)
    assert r.converged and not r.diverged
    # without pentamers the disclinations are gone, so the strain energy is lower than intact
    r0 = relax(EnergyModel(s), Params(rho=1.0, kappa_large=0.05), seed=0)
    assert r.energy < r0.energy


def test_neighbour_triangles_of_pentamers():
    s = build_shell("kagome", 2, 1)
    nb = neighbour_triangles(s, pentamer_ids(s))
    assert len(nb) == 12 * 5  # each pentagon touches five triangles, all distinct for T = 7
    assert np.all(s.face_type[nb] == 3)
