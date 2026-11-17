"""Shrake-Rupley accessibility and pairwise buried area (capsid/interfaces.py)."""

import numpy as np

from disclina.capsid.interfaces import PROBE, hydrophobic_energy_range, pair_bsa, sasa_per_atom


def test_isolated_atom_area():
    xyz, rad = np.zeros((1, 3)), np.array([1.7])
    assert np.isclose(sasa_per_atom(xyz, rad)[0], 4 * np.pi * (1.7 + PROBE) ** 2, rtol=1e-9)


def test_buried_area_symmetric_and_zero_when_far():
    A = dict(xyz=np.array([[0.0, 0, 0]]), el=np.array(["C"]), rad=np.array([1.7]))
    B = dict(xyz=np.array([[3.4, 0, 0]]), el=np.array(["C"]), rad=np.array([1.7]))
    ab = pair_bsa(A, B["xyz"], B, cutoff=5.0)
    ba = pair_bsa(B, A["xyz"], A, cutoff=5.0)
    assert ab[0] > 5.0 and np.isclose(ab[0], ba[0], rtol=1e-9)
    assert np.isclose(ab[1], ab[0])  # carbon-carbon: all buried area is apolar
    far = np.array([[30.0, 0, 0]])
    assert pair_bsa(A, far, B, cutoff=5.0)[0] == 0.0


def test_buried_area_matches_analytic_two_sphere_cap():
    # two equal spheres of expanded radius R = r + probe, centre distance d: each loses a cap
    # of area 2 pi R h with h = R - d/2; total buried = 2 * 2 pi R h
    r, d = 1.7, 3.4
    R = r + PROBE
    exact = 2 * 2 * np.pi * R * (R - d / 2)
    A = dict(xyz=np.array([[0.0, 0, 0]]), el=np.array(["C"]), rad=np.array([r]))
    B = dict(xyz=np.array([[d, 0, 0]]), el=np.array(["C"]), rad=np.array([r]))
    assert np.isclose(pair_bsa(A, B["xyz"], B)[0], exact, rtol=0.1)  # 92-point sampling


def test_energy_range_orders_and_units():
    lo, hi = hydrophobic_energy_range(1000.0)  # 1000 A^2 apolar
    assert lo < hi < 0
    assert np.isclose(lo, -25.0 * 1000 * 4.184e-3) and np.isclose(hi, -15.0 * 1000 * 4.184e-3)
