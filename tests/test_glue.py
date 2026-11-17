"""Tile-and-glue model (energy/glue.py)."""

import numpy as np
import pytest

from disclina.energy.glue import (
    GLUE_D,
    GLUE_N,
    RIM,
    SPOKE,
    GlueModel,
    GlueParams,
    build_glue_shell,
)
from disclina.geometry.icosa import icosahedral_rotations
from disclina.solve.minimize import relax


@pytest.fixture(scope="module")
def kag():
    return build_glue_shell("kagome", 2, 1, gap=0.1)


def test_closed_oriented_and_counts(kag):
    s = kag
    T = s.meta["T"]
    assert len(s.tile_nodes) == 32 * 0 + (12 + 10 * T - 10 + 20 * T)  # pent + hex + tri
    nE = 3 * len(s.tris) // 2
    assert s.N - nE + len(s.tris) == 2
    # one glue strip (4 springs) per lattice edge (60 T edges)
    assert np.sum(s.spring_kind == GLUE_N) == 2 * 60 * T
    assert np.sum(s.spring_kind == GLUE_D) == 2 * 60 * T
    assert np.all(s.spring_l0 > 0)


def test_gradient_and_rigid_invariance(kag):
    m = GlueModel(kag)
    st = m.stiffness(GlueParams(p=0.01))
    rng = np.random.default_rng(0)
    x = kag.X0.ravel() + 0.02 * rng.standard_normal(3 * kag.N)
    _, g = m.value_and_grad(x, st)
    for i in rng.choice(len(x), 15, replace=False):
        e = np.zeros_like(x)
        e[i] = 1e-6
        fd = (m.energy(x + e, st) - m.energy(x - e, st)) / 2e-6
        assert abs(fd - g[i]) <= 1e-5 * max(1.0, abs(g[i]))
    X = x.reshape(-1, 3)
    e0 = m.energy(X, st)
    R = icosahedral_rotations()[5]
    assert np.isclose(m.energy(X @ R.T + 3.0, st), e0, rtol=1e-11)


def test_plate_scaling():
    p = GlueParams(h=(0.4, 0.8, 0.4))
    assert p.tile_k(0) == pytest.approx(1.0)
    assert p.tile_k(1) / p.tile_k(0) == pytest.approx(2.0)  # stretch ~ E h
    assert p.tile_kappa(1) / p.tile_kappa(0) == pytest.approx(8.0)  # bend ~ E h^3


def test_morse_stiffness_and_max_force():
    p = GlueParams(k_glue=2.0, F_max=0.3)
    D, a = p.morse_D(), p.morse_alpha()
    assert 2 * D * a**2 == pytest.approx(2.0)
    x = np.linspace(0, 3 * p.r_break(), 20001)
    F = 2 * D * a * np.exp(-a * x) * (1 - np.exp(-a * x))
    assert F.max() == pytest.approx(0.3, rel=1e-6)
    assert x[np.argmax(F)] == pytest.approx(p.r_break(), rel=1e-3)


def test_relax_and_pressure_inflates(kag):
    m = GlueModel(kag)
    r0 = relax(m, GlueParams(p=0.0), seed=0)
    r1 = relax(m, GlueParams(p=0.02), X_init=r0.X, seed=None)
    assert r0.converged and r1.converged
    assert r1.parts["volume"] > r0.parts["volume"]
    assert np.max(m.glue_extension(r1.X)) > np.max(m.glue_extension(r0.X))


def test_tile_springs_belong_to_tiles(kag):
    tiles = kag.node_tile
    s = kag.springs
    inside = (kag.spring_kind == RIM) | (kag.spring_kind == SPOKE)
    assert np.all(tiles[s[inside, 0]] == tiles[s[inside, 1]])
    assert np.all(tiles[s[~inside, 0]] != tiles[s[~inside, 1]])


def test_glue_pair_types_per_lattice():
    want = {"kagome": {"LS"}, "snub": {"LS", "SS"}, "3.12.12": {"LL", "LS"},
            "4.6.12": {"LS", "LV", "SV"}}
    for lat, types in want.items():
        m = GlueModel(build_glue_shell(lat, 1, 1))
        assert set(m.glue_pair_labels()[m.shell.glue]) == types, lat


def test_glue_stiffness_per_pair():
    m = GlueModel(build_glue_shell("snub", 1, 1))
    prm = GlueParams(k_glue={"LS": 0.7, "SS": 0.2, "default": 1.0},
                     F_max={"LS": 0.05, "default": 0.01})
    st = m.stiffness(prm)
    lab = m.glue_pair_labels()
    k = np.asarray(st.k)
    assert np.allclose(k[lab == "LS"], 0.7) and np.allclose(k[lab == "SS"], 0.2)
    rb = m.r_break(prm)
    glue_lab = lab[m.shell.glue]
    assert np.allclose(rb[glue_lab == "LS"], prm.r_break("LS"))
    assert np.allclose(rb[glue_lab == "SS"], np.log(2) * 4 * 0.01 / 0.2)
