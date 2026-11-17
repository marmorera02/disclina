"""Homogenisation and observables."""

import numpy as np
import pytest

from disclina.analysis.observables import (
    faceting,
    fivefold_axes,
    icosahedral_invariant,
    threefold_axes,
)
from disclina.energy.assign import Params
from disclina.geometry.icosa import fold, icosahedral_rotations
from disclina.solve.homogenize import bending_modulus, inplane_moduli, periodic_net


def test_triangular_moduli_analytic():
    net = periodic_net("triangular")
    ip = inplane_moduli(net, Params(kappa_large=1.0))
    assert ip["Y"] == pytest.approx(2 / np.sqrt(3), rel=1e-10)
    assert ip["nu"] == pytest.approx(1 / 3, rel=1e-10)
    assert ip["anisotropy"] < 1e-10
    b = bending_modulus(net, Params(kappa_large=1.0), ms=(16, 24))
    assert b["kappa"] == pytest.approx(np.sqrt(3) / 2, rel=2e-3)


@pytest.mark.parametrize("name", ["kagome", "snub", "3.12.12", "4.6.12"])
def test_isotropy_any_rho(name):
    pr = Params(rho=0.37, rho_void=0.2)
    assert inplane_moduli(periodic_net(name), pr)["anisotropy"] < 1e-9


@pytest.mark.parametrize("name", ["kagome", "snub", "honeycomb"])
def test_centered_lattices_equal_triangular_at_rho_one(name):
    ip = inplane_moduli(periodic_net(name), Params(rho=1.0))
    assert ip["Y"] == pytest.approx(2 / np.sqrt(3), rel=1e-10)


def test_kagome_inplane_linear_in_rho():
    Y = [inplane_moduli(periodic_net("kagome"), Params(rho=r))["Y"] for r in (0.0, 0.5, 1.0)]
    assert Y[1] == pytest.approx(0.5 * (Y[0] + Y[2]), rel=1e-9)


def test_invariant_is_icosahedral_and_normalised():
    rng = np.random.default_rng(0)
    u = rng.standard_normal((50, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    a5 = fivefold_axes()
    F = icosahedral_invariant(u, a5)
    for R in icosahedral_rotations()[:10]:
        assert np.allclose(icosahedral_invariant(u @ R.T, a5), F)
    d = icosahedral_invariant(a5[:1], a5) - icosahedral_invariant(threefold_axes()[:1], a5)
    assert d[0] == pytest.approx(1.0)


def test_faceting_sphere_zero_icosahedron_positive_frame_invariant():
    rng = np.random.default_rng(1)
    S = rng.standard_normal((5000, 3))
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    assert abs(faceting(10 * S, center=np.zeros(3))["zeta"]) < 1e-12
    X = fold("triangular", 6, 0).X
    z = faceting(X)["zeta"]
    assert 0.15 < z < 0.35
    # same shape in a rotated frame, with the rotated axes
    Q = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    assert faceting(X @ Q.T, axes5=fivefold_axes() @ Q.T)["zeta"] == pytest.approx(z, rel=1e-9)
    assert faceting(X)["zeta"] > 0
