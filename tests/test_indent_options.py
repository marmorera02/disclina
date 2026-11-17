"""The opt-in indent() parameters stop_at_eps, gtol and maxiter must default to the original
values so earlier results stay reproducible, and stop_at_eps must truncate the run early."""

import numpy as np
import pytest

from disclina.energy.assign import Params
from disclina.energy.model import EnergyModel
from disclina.geometry.triangulate import build_shell
from disclina.solve.indent import indent
from disclina.solve.minimize import relax


@pytest.mark.slow
def test_stop_at_eps_truncates_and_matches_unstopped_prefix():
    s = build_shell("kagome", 2, 1)
    m = EnergyModel(s)
    pr = Params(rho=1.0, kappa_large=0.01)
    r = relax(m, pr, seed=0)
    full = indent(m, pr, r.X, axis="3", n_steps=12, depth_max_frac=0.3)
    # a strain threshold crossed partway through must truncate the run there
    eps_c = float(full.eps_max[6])
    short = indent(m, pr, r.X, axis="3", n_steps=12, depth_max_frac=0.3, stop_at_eps=eps_c)
    assert len(short.depth) <= 7
    assert len(short.depth) < len(full.depth)
    # the steps actually computed must agree with the unstopped run (same solves)
    n = len(short.depth)
    assert np.allclose(short.depth, full.depth[:n])
    assert np.allclose(short.force, full.force[:n], rtol=1e-6)


@pytest.mark.slow
def test_newton_solver_matches_lbfgs_on_a_well_conditioned_shell():
    s = build_shell("kagome", 2, 1)
    m = EnergyModel(s)
    pr = Params(rho=1.0, kappa_large=0.05)
    r = relax(m, pr, seed=0)
    a = indent(m, pr, r.X, axis="3", n_steps=5, depth_max_frac=0.1, solver="lbfgs")
    b = indent(m, pr, r.X, axis="3", n_steps=5, depth_max_frac=0.1, solver="newton")
    assert np.allclose(a.force, b.force, rtol=2e-3, atol=1e-6)


@pytest.mark.slow
def test_default_gtol_maxiter_unchanged():
    import inspect

    sig = inspect.signature(indent)
    assert sig.parameters["gtol"].default == 1e-6
    assert sig.parameters["maxiter"].default == 20000
    assert sig.parameters["stop_at_eps"].default is None
    assert sig.parameters["solver"].default == "lbfgs"
