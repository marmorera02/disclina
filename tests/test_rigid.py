"""Rigid-body contact network: pair stiffness invariances, a bar with exact rigidities, symmetry."""

import numpy as np
import pytest

from disclina.helix import expand
from disclina.rigid import (
    contact_loads,
    contact_pairs,
    pair_stiffness_rb,
    rigid_network,
    rigidities,
    rupture_sequence,
)


def test_two_point_bodies_give_the_spring_between_them():
    A, B = np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 5.0]])
    K, n = pair_stiffness_rb(A, B)
    assert n == 1
    expect = np.zeros((12, 12))
    u = np.outer([0, 0, 1.0], [0, 0, 1.0])
    expect[:3, :3] = expect[6:9, 6:9] = u
    expect[:3, 6:9] = expect[6:9, :3] = -u
    assert np.allclose(K, expect, atol=1e-6)
    assert np.allclose(pair_stiffness_rb(A, np.array([[0.0, 0.0, 20.0]]))[0], 0.0)


def test_pair_matrix_annihilates_rigid_motions_and_is_psd():
    rng = np.random.default_rng(1)
    A = rng.uniform(-6, 6, (40, 3))
    B = rng.uniform(-6, 6, (40, 3)) + [0.0, 0.0, 11.0]
    K, n = pair_stiffness_rb(A, B)
    assert n > 10 and np.all(np.linalg.eigvalsh(K) > -1e-7)
    cA, cB = A.mean(axis=0), B.mean(axis=0)
    # common translation, and common rotation about the origin: no energy, no force
    for t in np.eye(3):
        q = np.concatenate([t, np.zeros(3), t, np.zeros(3)])
        assert np.allclose(K @ q, 0.0, atol=1e-6)
    for w in np.eye(3):
        q = np.concatenate([np.cross(w, cA), w, np.cross(w, cB), w])
        assert np.allclose(K @ q, 0.0, atol=1e-6)
    # a pair of extended bodies resists bending of the contact (relative rotation) as well
    q = np.concatenate([np.zeros(3), [0.0, 0.0, 0.0], np.zeros(3), [1.0, 0.0, 0.0]])
    assert q @ K @ q > 0


def test_contact_pairs_threshold():
    chains = [np.array([[0.0, 0, 0], [0, 0, 3.8]]), np.array([[0.0, 0, 6], [0, 0, 9]]),
              np.array([[40.0, 0, 0]])]
    assert [(i, j) for i, j, _ in contact_pairs(chains, min_contacts=1)] == [(0, 1)]
    assert contact_pairs(chains, min_contacts=50) == []


def _bar(n=3, layers=20, a=6.0):
    """Cubic lattice of point bodies, nearest-neighbour springs only (a = 6 A: face diagonals 8.5
    are beyond the 8 A cutoff). Axis along z through the middle of the cross-section."""
    pts = np.array([[i * a, j * a, l * a] for l in range(layers) for i in range(n)
                    for j in range(n)])
    return [p[None, :] for p in pts], ((n - 1) * a / 2, (n - 1) * a / 2)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_bar_of_point_bodies_has_the_textbook_rigidities(n):
    """EA = n^2 k a and EI = k a sum(y^2) for a bar of springs (no shear stiffness needed)."""
    a = 6.0
    chains, (cx, cy) = _bar(n, a=a)
    net = rigid_network(chains, min_contacts=1, symmetric=False,
                        axis=((cx, cy, 0.0), (0.0, 0.0, 1.0)))
    r = rigidities(net)
    ys = (np.arange(n) * a - (n - 1) * a / 2)
    assert r.EA == pytest.approx(n**2 * a, rel=1e-6)
    assert r.EI == pytest.approx(a * n * np.sum(ys**2), rel=1e-6)
    assert r.GJ == pytest.approx(0.0, abs=1e-4 * r.EA)  # nearest-neighbour springs: no torsion


def test_helical_symmetry_shortcut_matches_the_full_measurement():
    rng = np.random.default_rng(2)
    chain = rng.normal(0.0, 4.0, (30, 3)) + [15.0, 0.0, 0.0]
    chains = expand([chain], rise=6.0, twist_deg=40.0, c=1, k_max=14)
    full = rigid_network(chains, min_contacts=8, symmetric=False)
    sym = rigid_network(chains, min_contacts=8, symmetric=True)
    assert len(full.pairs) == len(sym.pairs) > 20 and sym.classes < len(full.pairs)
    rf, rs = rigidities(full), rigidities(sym)
    for a, b in ((rf.EA, rs.EA), (rf.EI, rs.EI), (rf.GJ, rs.GJ)):
        assert b == pytest.approx(a, rel=0.03)
    assert rf.EA > 0 and rf.EI > 0 and rf.GJ > 0
    # rigidities scale linearly with the spring constant and convert to SI
    si = rs.to_si(0.07)
    assert si["EA_N"] == pytest.approx(rs.EA * 0.07 * 1e-10)


def test_connectivity_is_one_for_a_bar_and_lower_when_the_path_can_relax():
    chains, (cx, cy) = _bar(3)
    ax = ((cx, cy, 0.0), (0.0, 0.0, 1.0))
    r = rigidities(rigid_network(chains, min_contacts=1, symmetric=False, axis=ax))
    assert r.connectivity == pytest.approx(1.0, abs=1e-6)
    # a zigzag chain (springs 5.8 A long, second neighbours out of reach) relaxes sideways
    zz = [np.array([[3.0 * (-1) ** l, 0.0, 5.0 * l]]) for l in range(24)]
    rz = rigidities(rigid_network(zz, min_contacts=1, symmetric=False,
                                  axis=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))))
    assert 0.0 < rz.connectivity < 0.9


def test_thin_triangular_tube_matches_shell_theory():
    """Point bodies on a rolled triangular lattice with unit nearest-neighbour springs: a thin
    cylinder of a central-force network (Y = 2 k / sqrt 3, nu = 1/3). Thin-shell theory gives
    EA = 2 pi R Y, EI = EA R^2 / 2 and GJ / EI = 1 / (1 + nu) = 3/4, the same checks as the shell
    model (`tests/test_tube.py`), here without any shell."""
    n, rows, a = 18, 40, 6.0
    R = n * a / (2 * np.pi)
    chains = [np.array([[R * np.cos(th), R * np.sin(th), j * a * np.sqrt(3) / 2]])
              for j in range(rows) for th in 2 * np.pi * (np.arange(n) + 0.5 * j) / n]
    net = rigid_network(chains, min_contacts=1, symmetric=False,
                        axis=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    r = rigidities(net)
    assert r.EA == pytest.approx(2 * np.pi * R * 2 / np.sqrt(3), rel=0.02)
    assert r.EI_over_EAr2 == pytest.approx(0.5, rel=0.03)
    assert r.GJ_over_EI == pytest.approx(0.75, rel=0.03)


def test_contact_loads_of_a_uniform_bar_are_uniform_and_balance_the_load():
    chains, (cx, cy) = _bar(3)
    net = rigid_network(chains, min_contacts=1, symmetric=False,
                        axis=((cx, cy, 0.0), (0.0, 0.0, 1.0)))
    pull = contact_loads(net, "EA")
    f = pull.force[pull.interior]
    ax = np.array([abs(net.cent[j, 2] - net.cent[i, 2]) > 1.0 for i, j, _ in net.pairs])
    # axial springs all carry the same force under a pull, transverse springs none
    assert np.allclose(pull.force[pull.interior & ax], pull.force[pull.interior & ax][0], rtol=1e-6)
    assert np.allclose(pull.force[pull.interior & ~ax], 0.0, atol=1e-8)
    assert pull.peak_over_mean > 1.0 and len(f) > 0
    # bending: the outermost fibres carry the most, so the load is uneven
    assert contact_loads(net, "EI").peak_over_mean > 1.5


def test_rupture_of_a_bar_starts_at_the_textbook_load():
    """3 x 3 bar of unit springs a = 6 A: all 9 axial strands share a pull equally, so the first
    contact fails at 9 f_c; in bending the outer fibres (y = 6, force M y / sum y^2 with sum y^2 =
    216) fail at M = 36 f_c. After the first failure the load that can be carried only goes down."""
    chains, (cx, cy) = _bar(3)
    net = rigid_network(chains, min_contacts=1, symmetric=False,
                        axis=((cx, cy, 0.0), (0.0, 0.0, 1.0)))
    pull = rupture_sequence(net, "EA", max_steps=12)
    assert pull.first_failure_load == pytest.approx(9.0, rel=1e-6)
    assert pull.strength == pytest.approx(9.0, rel=1e-6)
    assert pull.load_at_failure[1] < 9.0 - 0.5
    bend = rupture_sequence(net, "EI", max_steps=3)
    assert bend.first_failure_load == pytest.approx(36.0, rel=1e-6)
    # a stronger contact class fails later: doubling every rupture force doubles the strength
    assert rupture_sequence(net, "EA", weights=np.full(len(net.pairs), 2.0),
                            max_steps=3).strength == pytest.approx(18.0, rel=1e-6)


def test_rupture_sequence_of_a_helical_filament_stays_finite_in_every_load():
    """The last steps of a failure sequence can leave the load on the clamped rings only; those must
    end the sequence instead of producing loads of 1e7 times the first failure."""
    rng = np.random.default_rng(2)
    chain = rng.normal(0.0, 4.0, (30, 3)) + [15.0, 0.0, 0.0]
    chains = expand([chain], rise=6.0, twist_deg=40.0, c=1, k_max=14)
    net = rigid_network(chains, min_contacts=8, symmetric=True)
    for load in ("EA", "EI", "GJ"):
        r = rupture_sequence(net, load)
        assert r.steps >= 1 and r.first_failure_load > 0
        assert r.strength < 20 * r.first_failure_load

