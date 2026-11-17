"""H3 regression: chiral lattices couple dilation to hexamer rotation, achiral ones do not.

Guards the central new physics claim: with an achiral (h,0) wrapping, only
the snub lattice rotates under pressure, only when the two species differ, and the sign is
set by rho - 1.
"""

import numpy as np
import pytest

from disclina.analysis.observables import face_rotation
from disclina.energy.assign import Params
from disclina.energy.model import EnergyModel
from disclina.geometry.triangulate import build_shell
from disclina.solve.minimize import relax

GAMMA = 200.0
# harmonic springs plus -pV inflate without bound past a critical pressure;
# rho = 0.3 is the first to go, so stay at a pressure where every case still converges
P_TILDE = 50.0


def _rotation(lattice, rho):
    s = build_shell(lattice, 3, 0)  # achiral wrapping: isolates the lattice's own chirality
    m = EnergyModel(s)
    kl = (4.0 / 3.0) * s.R0**2 / GAMMA
    r = relax(m, Params(rho=rho, kappa_large=kl, p=P_TILDE * kl / s.R0**3), seed=0)
    assert not r.diverged
    fr = face_rotation(s, r.X)
    return np.degrees(fr["mean"]), np.degrees(fr["std"])


@pytest.mark.slow
def test_achiral_lattices_do_not_rotate():
    for lattice in ("kagome", "3.12.12"):
        mean, std = _rotation(lattice, 3.0)
        assert abs(mean) < max(0.02, std), f"{lattice} rotated {mean:.4f} deg"


@pytest.mark.slow
def test_snub_rotates_and_sign_follows_rho():
    hi, _ = _rotation("snub", 3.0)
    lo, _ = _rotation("snub", 0.3)
    assert hi > 0.05, f"stiff-connector snub should rotate +, got {hi:.4f}"
    assert lo < -0.05, f"soft-connector snub should rotate -, got {lo:.4f}"


@pytest.mark.slow
def test_snub_null_at_equal_species():
    # snub + inserted centres at rho = 1 IS the triangular lattice, hence achiral
    mean, std = _rotation("snub", 1.0)
    assert abs(mean) < max(0.05, std), f"snub at rho=1 rotated {mean:.4f} deg"
