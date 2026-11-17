"""Caspar-Klug shells buckle at gamma ~ 10^2 - 10^3 (Lidmar, Mirny, Nelson 2003).

Measured 2026-11-11 for T = 49 (asphericity / perfect-icosahedron asphericity):
gamma 56: 0.00, 178: 0.01, 316: 0.07, 1000: 0.41, 10^4: 0.63. Loose tolerances on purpose.
"""

import numpy as np
import pytest

from disclina.analysis.observables import asphericity
from disclina.energy.assign import Params
from disclina.energy.model import EnergyModel
from disclina.geometry.icosa import fold
from disclina.geometry.triangulate import build_shell
from disclina.solve.minimize import relax


@pytest.mark.slow
def test_ck_buckling_transition():
    s = build_shell("triangular", 7, 0)
    m = EnergyModel(s)
    ico = asphericity(fold("triangular", 7, 0).X)
    X, ratio = None, {}
    for g in np.geomspace(10, 1e4, 13):
        r = relax(m, Params.from_dimensionless(g, s.R0), X_init=X, seed=0)
        assert r.converged and not r.diverged
        X = r.X
        ratio[g] = asphericity(r.X) / ico
    gs = np.array(list(ratio))
    a = np.array(list(ratio.values()))
    assert np.all(a[gs < 100] < 0.02), "no buckling below gamma = 100"
    assert np.all(a[gs > 900] > 0.3), "clearly faceted above gamma ~ 10^3"
    assert np.all(np.diff(a[gs > 50]) > -0.02), "asphericity grows with gamma"
