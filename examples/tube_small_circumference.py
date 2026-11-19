"""Where does thin-shell theory stop describing a discrete tube? Rigidities of (n, 0) triangular
tubes against EA = 2 pi R Y, EI = pi R^3 Y, GJ = pi R^3 Y / (1 + nu), as the number of subunits
around the circumference n falls. Bending modulus fixed (kappa_large / k_large = KAPPA)."""

import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np

from disclina.energy.assign import Params
from disclina.energy.model import EnergyModel
from disclina.geometry.triangulate import build_shell
from disclina.geometry.tube import roll
from disclina.solve.loads import drive_tube, end_rings
from disclina.solve.minimize import relax

KAPPA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
Y, NU = 2 / np.sqrt(3), 1 / 3
print(f"kappa_large = {KAPPA}   (EA, EI, GJ as a fraction of thin-shell theory)")
print(" n    R/a   gamma    EA     EI     GJ")
for n in (3, 4, 5, 6, 8, 10, 12, 16, 20):
    g = roll("triangular", n, 0, max(24.0, 8 * n * 0.2))
    s = build_shell(g)
    m = EnergyModel(s)
    prm = Params(kappa_large=KAPPA, rho=1.0)
    X = relax(m, prm, perturb=0.0).X
    R = float(np.mean(np.linalg.norm(X[:, :2] - X[:, :2].mean(axis=0), axis=1)))
    bot, top = end_rings(X)
    L = float(X[top, 2].min() - X[bot, 2].max())
    small = np.linspace(0, 0.01, 4)[1:]
    ea = drive_tube(m, prm, X, "pull", small * L).stiffness() * L
    ei = drive_tube(m, prm, X, "bend", small).stiffness() * L
    gj = drive_tube(m, prm, X, "twist", small).stiffness() * L
    print(f"{n:2d}  {R:5.2f}  {Y * R**2 / (np.sqrt(3) / 2 * KAPPA):6.0f}  "
          f"{ea / (2 * np.pi * R * Y):5.3f}  {ei / (np.pi * R**3 * Y):5.3f}  "
          f"{gj / (np.pi * R**3 * Y / (1 + NU)):5.3f}", flush=True)
