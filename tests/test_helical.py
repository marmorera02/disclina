"""Helical lattice recovery: rolled tubes in, (n, m) and neighbours out."""

import math

import numpy as np
import pytest

from disclina.capsid.helical import (
    fit_axis,
    gauss_reduce,
    lattice_from_params,
    lattice_from_positions,
    lattice_relation,
    neighbour_sets,
    oriented_basis,
    same_lattice,
    unroll,
)
from disclina.geometry.tube import roll

NM = [(6, 0), (5, 2), (4, 4), (7, 3), (9, 2), (3, 3), (8, 1)]


def _positions(g, X=None):
    P = g.X if X is None else X
    pt, w = fit_axis(P)
    return unroll(P, pt, w)


def _params_for(n, m):
    """(rise, twist_deg, c, r) of the triangular lattice rolled along (n, m), edge 1."""
    a1, a2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])
    C = n * a1 + m * a2
    c = math.gcd(n, m)
    p, q = next((p, q) for p in range(-40, 41) for q in range(-40, 41) if n * q - m * p == c)
    g1 = p * a1 + q * a2
    ang = math.atan2(C[1], C[0])
    R = np.array([[math.cos(-ang), -math.sin(-ang)], [math.sin(-ang), math.cos(-ang)]])
    g1 = R @ g1
    r = np.hypot(*C) / (2 * np.pi)
    return g1[1], math.degrees(g1[0] / r), c, r


@pytest.mark.parametrize("nm", NM)
def test_recover_nm_from_a_rolled_tube(nm):
    g = roll("triangular", *nm, 24.0)
    x, z, r = _positions(g)
    L = lattice_from_positions(x, z, 2 * np.pi * r)
    assert L.ok and L.hex_like and L.commensurate
    assert (L.n, L.m) == (max(nm), min(nm)) if nm[0] == nm[1] or nm[1] == 0 else (L.n, L.m) == nm
    assert np.hypot(*L.a1) == pytest.approx(1.0, abs=1e-6)
    assert L.helix_angle_deg == pytest.approx(
        np.degrees(np.arctan2(nm[1] * np.sqrt(3) / 2, nm[0] + nm[1] / 2)), abs=1e-4)


@pytest.mark.parametrize("nm", [(5, 2), (7, 3), (9, 2), (8, 1)])
def test_mirror_image_swaps_n_and_m(nm):
    g = roll("triangular", *nm, 24.0)
    P = g.X * np.array([-1.0, 1.0, 1.0])
    x, z, r = _positions(g, P)
    L = lattice_from_positions(x, z, 2 * np.pi * r)
    assert (L.n, L.m) == (nm[1], nm[0])


def test_rigid_motion_and_axis_fit():
    g = roll("triangular", 7, 3, 24.0)
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1  # proper rotation only
    P = g.X @ Q.T + [10.0, -4.0, 7.0] + 0.02 * rng.standard_normal(g.X.shape)
    x, z, r = _positions(g, P)
    assert r == pytest.approx(g.R0, rel=1e-2)
    L = lattice_from_positions(x, z, 2 * np.pi * r)
    assert L.ok and (L.n, L.m) == (7, 3)


@pytest.mark.parametrize("nm", NM)
def test_parameters_and_coordinates_give_the_same_lattice(nm):
    g = roll("triangular", *nm, 24.0)
    x, z, r = _positions(g)
    Lc = lattice_from_positions(x, z, 2 * np.pi * r)
    rise, twist, c, rr = _params_for(*nm)
    Lp = lattice_from_params(rise, twist, c, rr)
    assert Lp.ok and Lp.commensurate and (Lp.n, Lp.m) == (Lc.n, Lc.m)
    assert same_lattice(Lc, Lp)
    # a flipped twist sign is a different lattice (the mirror image) unless the tube is achiral
    Lf = lattice_from_params(rise, -twist, c, rr)
    if nm[1] not in (0, nm[0]):
        assert not same_lattice(Lc, Lf)
        assert (Lf.n, Lf.m) == (nm[1], nm[0])


def test_neighbours_of_interior_points_are_the_six_shortest_vectors():
    g = roll("triangular", 7, 3, 24.0)
    x, z, r = _positions(g)
    L = lattice_from_positions(x, z, 2 * np.pi * r)
    sets, interior = neighbour_sets(x, z, 2 * np.pi * r, L)
    assert interior.sum() > 40
    assert all(len(sets[i]) == 6 for i in np.where(interior)[0])
    # neighbour relation is symmetric
    for i in np.where(interior)[0]:
        assert all(i in sets[j] for j in sets[i] if len(sets[j]) == 6)


def test_non_hexagonal_and_degenerate_lattices_are_reported_as_such():
    circ = 20.0
    # rectangular lattice 2 x 3: a valid lattice that is not hexagonal-like
    xs, zs = np.meshgrid(np.arange(10) * 2.0, np.arange(8) * 3.0)
    L = lattice_from_positions(xs.ravel(), zs.ravel(), circ)
    assert L.ok and not L.hex_like and L.commensurate and (L.n, L.m) == (10, 0)
    # a single stack along the axis has no second independent vector
    L1 = lattice_from_positions(np.zeros(12), np.arange(12) * 4.8, circ)
    assert not L1.ok and "independent" in L1.status
    # positions that are not a lattice are refused
    rng = np.random.default_rng(0)
    L2 = lattice_from_positions(rng.uniform(0, circ, 40), rng.uniform(0, 30, 40), circ)
    assert not L2.ok


def test_gauss_reduce_and_zero_rise():
    a, b = gauss_reduce([1.0, 0.0], [37.0, 1.0])
    assert np.hypot(*a) <= np.hypot(*b) and abs(a @ b) <= 0.5 * (a @ a) + 1e-12
    assert not lattice_from_params(0.0, 30.0, 1, 20.0).ok


def test_lattice_relation_sub_and_super():
    from disclina.capsid.helical import HelicalLattice

    def mk(a1, a2):
        return HelicalLattice(status="lattice", a1=np.array(a1, float), a2=np.array(a2, float))

    base = mk([1, 0], [0.5, 0.866])
    assert lattice_relation(base, mk([1.001, 0], [0.5, 0.866])) == ("equal", 1)
    coarse = mk([2, 0], [0.5, 0.866])  # every second point along a1 removed
    assert lattice_relation(coarse, base) == ("sublattice", 2)
    assert lattice_relation(base, coarse) == ("superlattice", 2)
    assert lattice_relation(base, mk([1.37, 0], [0.5, 0.866]))[0] == "different"


@pytest.mark.parametrize("shear", [0.0, 0.25, -0.2])
def test_oriented_basis_rebuilds_the_same_tube(shear):
    """The oriented basis of a measured lattice, rolled again, is the same lattice and the same
    (n, m) orientation: measured structure -> tube.roll round trip."""
    a1, a2 = np.array([1.0, 0.0]), np.array([0.5 + shear, 0.866])
    g = roll("triangular", 9, 2, 24.0, basis=(a1, a2))
    x, z, r = _positions(g)
    L = lattice_from_positions(x, z, 2 * np.pi * r)
    out = oriented_basis(L)
    assert out is not None
    b1, b2, n, m = out
    assert b1[0] * b2[1] - b1[1] * b2[0] > 0 and n >= 0 and m >= 0
    g2 = roll("triangular", n, m, 24.0, basis=(b1, b2))
    assert g2.R0 == pytest.approx(g.R0, rel=1e-6)
    x2, z2, r2 = _positions(g2)
    L2 = lattice_from_positions(x2, z2, 2 * np.pi * r2)
    assert lattice_relation(L, L2)[0] == "equal"
    # an unsheared lattice gives the n, m of the ideal construction
    if shear == 0.0:
        assert (n, m) == (9, 2)


# ------------------------------------------------------------------ pair stiffness (ENM)
def test_pair_stiffness_two_beads_is_the_spring_along_the_axis():
    from disclina.capsid.enm import pair_stiffness

    A, B = np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 5.0]])
    K, n = pair_stiffness(A, B)
    assert n == 1
    assert np.allclose(K, np.diag([0.0, 0.0, 1.0]), atol=1e-6)
    # far apart: no spring, no stiffness
    K0, n0 = pair_stiffness(A, np.array([[0.0, 0.0, 20.0]]))
    assert n0 == 0 and np.allclose(K0, 0.0)


def test_pair_stiffness_is_invariant_and_symmetric():
    from disclina.capsid.enm import pair_stiffness

    rng = np.random.default_rng(0)
    A = rng.uniform(-6, 6, (40, 3))
    B = rng.uniform(-6, 6, (40, 3)) + [0.0, 0.0, 12.0]
    K, n = pair_stiffness(A, B)
    assert n > 10 and np.all(np.linalg.eigvalsh(K) > -1e-8)
    # rotating everything rotates K the same way
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    K2, _ = pair_stiffness(A @ R.T, B @ R.T)
    assert np.allclose(K2, R @ K @ R.T, atol=1e-6)
    # swapping the chains gives the same tensor (symmetric in A and B)
    Ks, _ = pair_stiffness(B, A)
    assert np.allclose(Ks, K, atol=1e-6)


def test_pair_stiffness_grows_with_the_interface_area():
    """Two slabs of atoms face each other: the stiffness across the interface scales with the number
    of facing atoms (the area), and the transverse stiffness stays smaller than the normal one."""
    from disclina.capsid.enm import pair_stiffness

    def slab(nx, z0, layers=5):
        g = np.arange(nx) * 4.0
        return np.array([[x, y, z0 + 4.0 * l] for x in g for y in g for l in range(layers)])

    Kzz = {}
    for nx in (3, 6):
        A = slab(nx, -16.0)  # layers at z = -16 ... 0
        B = slab(nx, 4.0)  # layers at z = 4 ... 20: facing layers 4 A apart
        K, n_c = pair_stiffness(A, B)
        Kzz[nx] = K[2, 2]
        assert n_c > 0 and K[2, 2] > K[0, 0]
    assert 2.5 < Kzz[6] / Kzz[3] < 5.5  # area ratio 4
