"""General capsid pipeline helpers (network-free)."""

import numpy as np

from disclina.capsid.pipeline import ALLOWED_T, hk_solutions, pack_score, standard_settings
from disclina.geometry.icosa import icosahedral_rotations


def test_hk_solutions():
    assert set(hk_solutions(7)) == {(1, 2), (2, 1)}
    assert set(hk_solutions(49)) >= {(7, 0), (0, 7), (3, 5), (5, 3)}
    assert 30 not in ALLOWED_T and 28 in ALLOWED_T


def test_standard_settings_are_rotations():
    for Q in standard_settings().values():
        assert np.allclose(Q @ Q.T, np.eye(3)) and np.isclose(np.linalg.det(Q), 1.0)


def test_pack_score_detects_overlap():
    G = icosahedral_rotations()
    pt = np.array([[37.0, 11.0, 90.0]])
    clash_apart, _ = pack_score(pt, G, np.zeros(3), nsub=1)
    clash_stacked, _ = pack_score(pt, G, pt[0], nsub=1)  # rotating about the point itself
    assert clash_apart == 0.0 and clash_stacked == 1.0
