"""Helical assemblies from (synthetic) structures to lattice, (n, m) and tube."""

import math

import numpy as np
import pytest

import disclina.helix as helix
from disclina.geometry.tube import roll

A = 30.0  # lattice constant of the synthetic assemblies, Angstrom


def _blob(center, rng, n=12, spread=6.0):
    return center + spread * rng.standard_normal((n, 3))


def _patch(monkeypatch, chains, params=None, title="synthetic helical assembly"):
    monkeypatch.setattr(helix, "fetch", lambda pdb: None)
    monkeypatch.setattr(helix, "_read_chains", lambda path: (title, chains, 1))
    monkeypatch.setattr(helix, "emdb_helical_parameters", lambda pdb: params)


def _params_for(n, m):
    """(rise, twist_deg, c, r) of the triangular lattice, edge A, rolled along (n, m)."""
    a1, a2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])
    C = n * a1 + m * a2
    c = math.gcd(n, m)
    p, q = next((p, q) for p in range(-40, 41) for q in range(-40, 41) if n * q - m * p == c)
    g1 = p * a1 + q * a2
    ang = math.atan2(C[1], C[0])
    R = np.array([[math.cos(-ang), -math.sin(-ang)], [math.sin(-ang), math.cos(-ang)]])
    g1 = R @ g1
    r = np.hypot(*C) / (2 * np.pi)
    return g1[1] * A, math.degrees(g1[0] / r), c, r * A


@pytest.mark.parametrize("nm", [(7, 3), (6, 0), (5, 5)])
def test_small_model_is_expanded_by_the_helical_parameters(monkeypatch, nm):
    rise, twist, c, r = _params_for(*nm)
    rng = np.random.default_rng(1)
    chain = _blob(np.array([r, 0.0, 0.0]), rng)  # one deposited chain: too few to find a lattice
    _patch(monkeypatch, [chain], params=(rise, twist, c))
    a = helix.analyse_helical("TEST")
    assert a.ok and a.expanded and a.n_chains > 8
    assert (a.n, a.m) == nm
    assert a.r_nm == pytest.approx(r / 10.0, rel=0.03)
    assert np.hypot(*a.a1_nm) == pytest.approx(A / 10.0, rel=0.03)
    # wall thickness = 10-90 % radial spread of the atoms (about 2.56 sigma of the blob)
    assert 0.8 < a.h_nm < 2.4


def test_small_model_without_parameters_is_refused(monkeypatch):
    _patch(monkeypatch, [np.zeros((5, 3))], params=None)
    a = helix.analyse_helical("TEST")
    assert not a.ok and "helical parameters" in a.status
    assert "not modelled" in a.summary()


def test_many_chain_model_recovers_an_oblique_lattice(monkeypatch):
    a1, a2 = np.array([1.0, 0.0]), np.array([0.5 + 0.2, 0.9])
    g = roll("triangular", 9, 2, 22.0, basis=(a1, a2))
    rng = np.random.default_rng(2)
    chains = [_blob(A * x, rng, spread=1.0) for x in g.X]
    _patch(monkeypatch, chains)
    a = helix.analyse_helical("TEST")
    assert a.ok and not a.expanded and not a.lattice.hex_like
    assert (a.n, a.m) == (9, 2)
    assert a.circumference_a == pytest.approx(g.circumference, rel=0.02)
    # the recovered basis, in nm, is the strained lattice that was rolled (edge A Angstrom)
    assert np.hypot(*a.a2_nm) / np.hypot(*a.a1_nm) == pytest.approx(
        np.hypot(*a2) / np.hypot(*a1), rel=0.03)


def test_rod_regime_is_not_modelled(monkeypatch):
    rise, twist, c, r = _params_for(1, 1)
    rng = np.random.default_rng(3)
    _patch(monkeypatch, [_blob(np.array([r, 0.0, 0.0]), rng)], params=(rise, twist, c))
    a, res = helix.predict_helical("TEST")
    assert res is None and not a.ok and "rod" in a.status


def test_predict_helical_end_to_end_on_a_synthetic_tube(monkeypatch):
    a1, a2 = np.array([1.0, 0.0]), np.array([0.5 + 0.15, 0.9])
    g = roll("triangular", 12, 0, 22.0, basis=(a1, a2))
    rng = np.random.default_rng(4)
    chains = [_blob(A * x, rng, spread=1.0) for x in g.X]
    _patch(monkeypatch, chains)
    a, res = helix.predict_helical("TEST", E_GPa=2.0, length_nm=60.0)
    assert res is not None and res.chiral  # the sheared lattice is helical although (12, 0)
    assert res.EA_N > 0 and res.EI_Nm2 > 0 and res.GJ_Nm2 > 0
    assert res.ratios["EA"] == pytest.approx(1.0, abs=0.1)
    # rigidities of a thin tube scale linearly with the wall modulus
    _, res1 = helix.predict_helical("TEST", E_GPa=1.0, length_nm=60.0)
    assert res.EA_N == pytest.approx(2 * res1.EA_N, rel=1e-6)


def test_bond_stiffness_reads_the_contact_directions():
    """Subunits that touch along a1 only: the a1 bond is stiff, the other two directions are not."""
    a1, a2 = np.array([6.0, 0.0]), np.array([3.0, 14.0])
    g = roll("triangular", 10, 0, 90.0, basis=(a1, a2))
    # each subunit: a radial column of 5 atoms through its node (so axial neighbours do not touch)
    def column(x):
        rad = np.array([x[0], x[1], 0.0]) / np.hypot(x[0], x[1])
        return np.array([x + d * rad for d in (-6.0, -3.0, 0.0, 3.0, 6.0)])

    chains = [column(x) for x in g.X]
    cent = np.array([c.mean(axis=0) for c in chains])
    from disclina.capsid.helical import fit_axis, lattice_from_positions, oriented_basis, unroll

    pt, w = fit_axis(cent)
    x, z, r = unroll(cent, pt, w)
    circ = 2 * np.pi * r
    L = lattice_from_positions(x, z, circ)
    b1, b2, n, m = oriented_basis(L)
    k, nc, npairs = helix.bond_stiffness(chains, cent, x, z, circ, (b1, b2))
    assert np.all(npairs > 0)
    along = int(np.argmin([abs(np.hypot(*v) - 6.0) for v in (b1, b2, b2 - b1)]))
    assert k[along] > 1.0 and nc[along] > 0
    assert np.all(np.delete(k, along) < 1e-9)  # no spring joins subunits 14 A apart


@pytest.mark.parametrize("nm", [(7, 3), (6, 0), (5, 5), (8, 2)])
def test_screw_symmetry_recovered_from_coordinates(nm):
    """Rise, twist and symmetry order measured from the coordinates regenerate the same lattice."""
    from disclina.capsid.helical import (
        fit_axis,
        lattice_from_params,
        lattice_from_positions,
        lattice_relation,
        unroll,
    )

    g = roll("triangular", *nm, 24.0)
    pt, w = fit_axis(g.X)
    x, z, r = unroll(g.X, pt, w)
    L = lattice_from_positions(x, z, 2 * np.pi * r)
    rise, twist, c = helix.helical_parameters_from_lattice(L)
    assert c == math.gcd(*nm) and rise > 0
    Lp = lattice_from_params(rise, twist, c, r)
    assert lattice_relation(Lp, L)[0] == "equal"


def test_extension_by_the_measured_screw_keeps_the_lattice():
    from disclina.capsid.helical import fit_axis, lattice_from_positions, lattice_relation, unroll

    rise, twist, c, r = _params_for(7, 3)
    rng = np.random.default_rng(5)
    chain = _blob(np.array([r, 0.0, 0.0]), rng)
    short = helix.expand([chain], rise, twist, c, k_max=6)  # a deposited-size model, 13 chains
    long_, note = helix.extend_assembly(short, min_length_a=900.0)
    assert long_ is not None and len(long_) > 2 * len(short) and "extended" in note
    zs = np.array([ca.mean(axis=0)[2] for ca in long_])
    assert np.ptp(zs) > 700.0

    def lat(ch):
        cent = np.array([ca.mean(axis=0) for ca in ch])
        pt, w = fit_axis(cent)
        x, z, rr = unroll(cent, pt, w)
        return lattice_from_positions(x, z, 2 * np.pi * rr)

    assert lattice_relation(lat(short), lat(long_))[0] == "equal"
    # a model without a lattice cannot be extended
    scattered = [_blob(np.array([i * 40.0, 0, 0]), rng) for i in range(9)]
    none, why = helix.extend_assembly(scattered, 500)
    assert none is None and "cannot" in why


def test_predict_rigid_on_a_synthetic_filament(monkeypatch):
    """Structure -> rigid-body network -> rigidities, with the SI conversion and length control."""
    rise, twist, c, r = _params_for(5, 2)
    f = 0.4  # a tighter lattice (12 A) so that neighbouring blobs touch
    rng = np.random.default_rng(7)
    chain = _blob(np.array([r * f, 0.0, 0.0]), rng, n=40, spread=4.0)
    _patch(monkeypatch, [chain], params=(rise * f, twist, c))
    a = helix.predict_rigid("TEST", k_unit_N_per_m=0.07, length_a=900.0)
    assert a.expanded and a.n_bodies > 30 and a.n_pairs >= a.n_bodies
    assert a.EA > 0 and a.EI > 0 and a.GJ > 0
    assert a.si["EA_N"] == pytest.approx(a.EA * 0.07 * 1e-10)
    assert a.si["persistence_um"] == pytest.approx(a.si["EI_Nm2"] / (1.380649e-23 * 298) * 1e6)
    # ratios need no spring constant and the rigidity is independent of the length once long
    b = helix.predict_rigid("TEST", length_a=1800.0, absolute=False)
    assert b.si is None and "no calibrated unit spring" in b.summary()
    # the default is the B-factor calibrated spring of the cutoff, with its interquartile band
    d = helix.predict_rigid("TEST", length_a=900.0)
    k8, lo, hi = helix.unit_spring(8.0)
    assert d.k_unit_N_per_m == pytest.approx(k8) and "B-factor" in d.k_source
    assert d.si["EI_Nm2"] == pytest.approx(d.EI * k8 * 1e-30)
    assert d.si_band["low"]["EI_Nm2"] < d.si["EI_Nm2"] < d.si_band["high"]["EI_Nm2"]
    # a cutoff without a calibration gives ratios only rather than a made-up scale
    assert helix.predict_rigid("TEST", length_a=900.0, cutoff=12.0).si is None
    assert b.EA == pytest.approx(a.EA, rel=0.08)
    assert b.ratios["EI_over_EAr2"] == pytest.approx(a.ratios["EI_over_EAr2"], rel=0.1)


def test_predict_rigid_refuses_an_unconnected_assembly(monkeypatch):
    rise, twist, c, r = _params_for(5, 2)
    rng = np.random.default_rng(8)
    _patch(monkeypatch, [_blob(np.array([r, 0.0, 0.0]), rng, spread=2.0)], params=(rise, twist, c))
    with pytest.raises(ValueError, match="not a connected network"):
        helix.predict_rigid("TEST", length_a=600.0)


def test_weak_reason_names_the_contact_density_class():
    from disclina.helix import weak_reason

    assert "single string" in weak_reason(0.95)
    assert "strands, or rings" in weak_reason(1.9)
    assert "curved or non-helical" in weak_reason(3.9)


def test_unit_spring_calibration_table_and_interpolation():
    from disclina.helix import unit_spring
    from disclina.refdata import load

    cons = load().constants
    k8, lo8, hi8 = unit_spring(8.0)
    assert k8 == pytest.approx(cons["enm_unit_spring_cutoff_8A"]["value"], rel=1e-3)
    assert lo8 < k8 < hi8
    # more springs within a larger cutoff: each is softer; interpolation is monotone between
    ks = [unit_spring(c)[0] for c in (7.0, 7.5, 8.0, 9.0, 10.0)]
    assert all(a > b for a, b in zip(ks, ks[1:], strict=False))
    assert unit_spring(6.0) is None and unit_spring(12.0) is None
    assert cons["enm_unit_spring_cutoff_8A"]["verification"] == "computed_here"


def test_bfactor_spring_fit_recovers_the_spring_and_is_scale_free():
    from disclina.capsid.enm import KB_KCAL_PER_MOL_K, anm_fluctuations, spring_from_bfactors

    rng = np.random.default_rng(3)
    ca = rng.uniform(0.0, 22.0, size=(60, 3))  # dense cloud, ~10 neighbours within 9 A
    x = anm_fluctuations(ca, 9.0)
    assert x is not None and np.all(x > 0)
    k0, T = 7.5, 295.0
    b = (8 * np.pi**2 / 3) * KB_KCAL_PER_MOL_K * T / k0 * x  # synthetic B-factors of a k0 network
    k, r = spring_from_bfactors(ca, b, 9.0, T)
    assert k == pytest.approx(k0, rel=1e-9) and r == pytest.approx(1.0)
    # springs are unit-direction springs: scaling the structure and the cutoff leaves x unchanged
    assert np.allclose(anm_fluctuations(2 * ca, 18.0), x, rtol=1e-8)
    # two separate blobs are not a connected network
    assert anm_fluctuations(np.vstack([ca, ca + 500.0]), 9.0) is None


def _actin_like(n_chains, rise, twist_deg, r=16.0, seed=11):
    """Chains of 40 CA (an elongated blob, off the axis) generated by a one-start screw about z."""
    rng = np.random.default_rng(seed)
    au = np.array([r, 0.0, 0.0]) + np.column_stack([rng.normal(0, 3, 40), rng.normal(0, 3, 40),
                                                   np.linspace(-14, 14, 40)])
    return helix.expand([au], rise, twist_deg, 1, k_max=(n_chains - 1) // 2)[:n_chains]


def test_extension_reproduces_the_deposited_chains_and_the_true_screw():
    chains = _actin_like(9, 28.1, -166.6)
    ext, note = helix.extend_assembly(chains, 400.0)
    assert ext is not None and "reproduces the deposited chains" in note
    rise, twist, miss, dmed = helix.refine_screw(chains, guess=None, c=1)
    # the screw and its inverse generate the same filament
    sgn = 1.0 if rise > 0 else -1.0
    assert abs(rise) == pytest.approx(28.1, abs=0.2)
    assert abs((sgn * twist + 166.6 + 180) % 360 - 180) < 0.2 and miss < 0.5
    # the extension is longer and packs subunits no closer than the deposited ones
    cen = np.array([e.mean(axis=0) for e in ext])
    d = np.linalg.norm(cen[:, None] - cen[None], axis=2) + np.eye(len(ext)) * 1e9
    dep = np.array([c.mean(axis=0) for c in chains])
    dd = np.linalg.norm(dep[:, None] - dep[None], axis=2) + np.eye(len(dep)) * 1e9
    assert len(ext) > 9 and d.min() > 0.95 * dd.min()


def test_refine_screw_rejects_a_generator_that_overlaps_subunits():
    """A short assembly's lattice also contains a 7 A screw (copies overlapping); refinement from
    that wrong start must not return it, as it packs subunits closer than the deposited ones."""
    chains = _actin_like(9, 28.1, -166.6)
    rise, twist, miss, dmed = helix.refine_screw(chains, guess=(6.98, 246.0), c=1)
    assert abs(rise) > 20.0 and miss < 1.0
    # and the cost is infinite for the overlapping screw itself
    pts = helix._screw_points(chains[4])
    dep = np.array([helix._screw_points(c) for c in chains])
    cost, _ = helix._screw_cost(pts, dep, 40.0, 6.98, 246.0, 1, 9)
    assert not np.isfinite(cost)


def test_a_bent_assembly_is_not_extended():
    """Subunits along a bent arc are not a screw: no extension, with a reason."""
    rng = np.random.default_rng(5)
    chains = []
    for i in range(9):
        ang = 0.35 * i
        base = np.array([16.0 + 60.0 * (1 - np.cos(ang)), 0.0, 60.0 * np.sin(ang)])
        chains.append(base + np.column_stack([rng.normal(0, 3, 40), rng.normal(0, 3, 40),
                                              np.linspace(-14, 14, 40)]))
    ext, note = helix.extend_assembly(chains, 400.0)
    assert ext is None and ("cannot be extended" in note)

