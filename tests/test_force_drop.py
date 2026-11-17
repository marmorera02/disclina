"""IndentResult.first_force_drop: threshold-free failure definition (first force drop)."""

import numpy as np

from disclina.solve.indent import IndentResult


def _res(force):
    n = len(force)
    return IndentResult(np.arange(n, dtype=float), np.asarray(force, float), np.zeros(n), [], [],
                        "3", 1.0)


def test_detects_peak_before_first_drop():
    r = _res([0, 1, 2, 3, 2.0, 2.5, 4.0, 1.0])
    assert r.first_force_drop(0.05) == (3.0, 3.0)  # the first peak, not the later higher one


def test_ignores_small_dips_and_monotone_curves():
    assert np.isnan(_res([0, 1, 2, 3, 4]).first_force_drop()[0])
    assert np.isnan(_res([0, 1, 2, 1.97, 3]).first_force_drop(0.05)[0])  # 1.5 % dip < 5 %
    assert _res([0, 1, 2, 1.8, 3]).first_force_drop(0.05) == (2.0, 2.0)  # 10 % dip counts
