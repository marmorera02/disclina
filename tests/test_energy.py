"""Energy terms, gradients, stiffness rules, minimiser."""

import jax.numpy as jnp
import numpy as np
import pytest

from disclina.energy import terms
from disclina.energy.assign import Params, dihedral_stiffness, edge_stiffness
from disclina.energy.model import EnergyModel, Stiffness
from disclina.geometry.icosa import icosahedral_rotations, icosahedron
from disclina.geometry.triangulate import SPOKE_EDGE, TILING_EDGE, build_shell
from disclina.solve.minimize import relax

VOIDP = dict(rho_void=0.5)


@pytest.fixture(scope="module")
def kagome_model():
    return EnergyModel(build_shell("kagome", 2, 1))


def _params(rho=0.3, p=0.05, **kw):
    return Params(rho=rho, rho_bend=kw.pop("rho_bend", 2.0), kappa_large=5.0, p=p, **kw)


def test_float64():
    import disclina  # noqa: F401

    assert jnp.zeros(1).dtype == jnp.float64


@pytest.mark.parametrize("name", ["triangular", "kagome", "4.6.12", "snub"])
def test_gradient_matches_finite_differences(name):
    s = build_shell(name, 2, 1)
    m = EnergyModel(s)
    pr = _params(**(VOIDP if name == "4.6.12" else {}))
    st = Stiffness.from_params(s, pr)
    rng = np.random.default_rng(1)
    x = s.X0.ravel() + 0.05 * rng.standard_normal(3 * s.N)
    _, g = m.value_and_grad(x, st)
    idx = rng.choice(len(x), 25, replace=False)
    h = 1e-6
    for i in idx:
        e = np.zeros_like(x)
        e[i] = h
        fd = (m.energy(x + e, st) - m.energy(x - e, st)) / (2 * h)
        assert abs(fd - g[i]) <= 1e-6 * max(1.0, abs(g[i]))


def test_rigid_motion_invariance(kagome_model):
    s = kagome_model.shell
    st = Stiffness.from_params(s, _params(p=0.0))
    X = s.X0 + 0.03 * np.random.default_rng(2).standard_normal(s.X0.shape)
    e0 = kagome_model.energy(X, st)
    R = icosahedral_rotations()[7]
    th = 0.37
    R2 = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    for Y in (X + np.array([1.0, -2.0, 0.5]), X @ R.T, X @ R2.T):
        assert np.isclose(kagome_model.energy(Y, st), e0, rtol=1e-12)


def test_volume_of_icosahedron():
    V, F = icosahedron(edge=2.0)
    vol = float(terms.volume(jnp.asarray(V), jnp.asarray(F)))
    a = 2.0
    assert np.isclose(vol, 5.0 / 12.0 * (3 + np.sqrt(5)) * a**3)
    assert np.isclose(float(terms.volume(jnp.asarray(V), jnp.asarray(F[:, ::-1]))), -vol)


def test_flat_patch_zero_energy():
    # Two flat equilateral triangles at rest length: no stretching, no bending.
    X = jnp.array([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0], [0.5, -np.sqrt(3) / 2, 0.0]])
    edges = jnp.array([[0, 1], [1, 2], [2, 0], [0, 3], [3, 1]])
    e_s = float(terms.stretching(X, edges, jnp.ones(5), jnp.ones(5)))
    assert e_s == pytest.approx(0, abs=1e-14)
    dih = jnp.array([[0, 1, 2, 3]])
    assert float(terms.bending(X, dih, jnp.ones(1))) == pytest.approx(0, abs=1e-14)


def test_inward_mesh_rejected():
    s = build_shell("kagome", 1, 1)
    flipped = s.__class__(**{**s.__dict__, "tris": s.tris[:, ::-1].copy()})
    with pytest.raises(ValueError):
        EnergyModel(flipped)


def test_pressure_term_sign(kagome_model):
    s = kagome_model.shell
    p0 = Stiffness.from_params(s, _params(p=0.0))
    p1 = Stiffness.from_params(s, _params(p=0.1))
    vol = kagome_model.parts(s.X0, p0)["volume"]
    assert vol > 0
    assert np.isclose(kagome_model.energy(s.X0, p0) - kagome_model.energy(s.X0, p1), 0.1 * vol)


def test_stiffness_rules_uniform_when_species_equal():
    for name in ["kagome", "3.12.12", "snub"]:
        s = build_shell(name, 2, 1)
        pr = Params(rho=1.0, kappa_large=3.0)
        assert np.allclose(edge_stiffness(s, pr), 1.0)
        assert np.allclose(dihedral_stiffness(s, pr), 3.0)


def test_stiffness_rules_kagome():
    s = build_shell("kagome", 2, 1)
    pr = Params(rho=0.2, rho_bend=0.5, kappa_large=4.0)
    k = edge_stiffness(s, pr)
    # every kagome tiling edge separates a hexagon (large) and a triangle (small)
    assert np.allclose(k[s.edge_kind == TILING_EDGE], 0.6)
    assert np.allclose(k[s.edge_kind == SPOKE_EDGE], 1.0)
    kap = dihedral_stiffness(s, pr)
    tiling_d = s.edge_kind[s.dihedral_edge] == TILING_EDGE
    assert np.allclose(kap[tiling_d], 2 * 4.0 * 2.0 / 6.0)
    assert np.allclose(kap[~tiling_d], 4.0)


def test_rho_bend_tied_when_unknown():
    assert Params(rho=0.3).rho_bend_eff == 0.3
    assert Params(rho=0.3, rho_bend=2.0).rho_bend_eff == 2.0


def test_void_requires_rho_void():
    s = build_shell("4.6.12", 1, 0)
    with pytest.raises(ValueError):
        edge_stiffness(s, Params())
    kap = dihedral_stiffness(s, Params(rho_void=0.5, kappa_large=2.0))
    assert kap.min() < 1e-6  # void interiors are (almost) free to bend


def test_dimensionless_roundtrip():
    pr = Params.from_dimensionless(gamma_nom=250.0, R0=7.0, rho=0.4, p_tilde=3.0)
    assert np.isclose(pr.gamma_nom(7.0), 250.0)
    assert np.isclose(pr.p_tilde(7.0), 3.0)


def test_relax_sphere_at_low_gamma(kagome_model):
    s = kagome_model.shell
    pr = Params.from_dimensionless(gamma_nom=5.0, R0=s.R0, rho=0.5)
    r = relax(kagome_model, pr, seed=3)
    assert r.converged and not r.diverged
    assert r.energy <= kagome_model.energy(s.X0, Stiffness.from_params(s, pr))


def test_spontaneous_curvature():
    s = build_shell("kagome", 2, 1)
    m = EnergyModel(s)
    X = s.X0 + 0.02 * np.random.default_rng(4).standard_normal(s.X0.shape)
    pr0 = Params(rho=0.5, kappa_large=2.0)
    # c0 = 0 reproduces the flat-preferring energy exactly
    old = float(terms.bending(jnp.asarray(X), jnp.asarray(s.dihedrals),
                              jnp.asarray(dihedral_stiffness(s, pr0))))
    st0 = Stiffness.from_params(s, pr0)
    assert m.parts(X, st0)["E_bend"] == pytest.approx(old, rel=1e-12)
    # c0 = 1: the reference sphere carries no bending energy
    st1 = Stiffness.from_params(s, Params(rho=0.5, kappa_large=2.0, c0=1.0))
    assert m.parts(s.X0, st1)["E_bend"] == pytest.approx(0.0, abs=1e-10)
    assert m.parts(s.X0, st0)["E_bend"] > 1e-3
    # gradient stays exact
    _, g = m.value_and_grad(X, st1)
    x = X.ravel()
    for i in (0, 77, 300):
        e = np.zeros_like(x)
        e[i] = 1e-6
        fd = (m.energy(x + e, st1) - m.energy(x - e, st1)) / 2e-6
        assert abs(fd - g[i]) <= 1e-6 * max(1.0, abs(g[i]))
