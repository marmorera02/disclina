"""Buckling scan over (lattice, rho, gamma_nom) and the collapse onto gamma_eff.

For every lattice and rho: continuation in gamma_nom with warm starts, asphericity and zeta,
plus homogenised (Y_eff, kappa_eff) -> gamma_eff. Do the asphericity curves collapse when
plotted against gamma_eff?

Usage: python -m uv run python examples/buckling_collapse.py [T]
Writes data/h1_scan_T<T>.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS",
                      "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]

LATTICES = ["triangular", "kagome", "3.12.12", "snub"]
RHO = [0.2, 0.5, 1.0, 2.0, 5.0]
GAMMA = list(np.geomspace(10.0, 1.0e4, 10))


def gamma_eff_factors(lattice, rho):
    """(Y_eff, kappa_eff) of the triangulated lattice at k_large = kappa_large = 1."""
    from disclina.energy.assign import Params
    from disclina.solve.homogenize import bending_modulus, inplane_moduli, periodic_net

    net = periodic_net(lattice)
    pr = Params(rho=rho, kappa_large=1.0)
    Y = inplane_moduli(net, pr)["Y"]
    kap = bending_modulus(net, pr, ms=(16, 24))["kappa"]
    return Y, kap


def continuation(lattice, h, k, rho):
    from disclina.analysis.observables import asphericity, faceting, strain_summary
    from disclina.energy.assign import Params
    from disclina.energy.model import EnergyModel
    from disclina.geometry.triangulate import build_shell
    from disclina.solve.minimize import relax

    s = build_shell(lattice, h, k)
    m = EnergyModel(s)
    t0 = time.time()
    Y, kap = gamma_eff_factors(lattice, rho)
    rows, X = [], None
    for g in GAMMA:
        kl = (4.0 / 3.0) * s.R0**2 / g
        pr = Params(rho=rho, kappa_large=kl)
        r = relax(m, pr, X_init=X, seed=0 if X is None else None,
                  perturb=1e-3 if X is None else 0.0)
        # re-perturb lightly to escape saddles kept by warm starts
        r2 = relax(m, pr, X_init=r.X, seed=int(g), perturb=1e-3)
        if r2.energy < r.energy - 1e-12:
            r = r2
        X = r.X
        ss = strain_summary(s, X)
        rows.append(dict(lattice=lattice, h=h, k=k, rho=rho, gamma_nom=g,
                         asphericity=asphericity(X), zeta=faceting(X)["zeta"],
                         energy=r.energy, converged=r.converged, diverged=r.diverged,
                         eps_max=ss["eps_max"], eps_site=ss["eps_max_site"],
                         strain=({k: v for k, v in ss.items()
                                  if k.startswith("eps_max_tiling_")
                                  or k.startswith("eps_max_spoke_")})))
    # gamma_eff = Y_eff R0^2 / kappa_eff with kappa_eff measured at kappa_large = 1, so it
    # scales linearly in kappa_large: gamma_eff = (Y R0^2) / (kap * kappa_large)
    for row, g in zip(rows, GAMMA, strict=True):
        kl = (4.0 / 3.0) * s.R0**2 / g
        row["gamma_eff"] = Y * s.R0**2 / (kap * kl)
    return dict(lattice=lattice, rho=rho, Y_eff=Y, kappa_eff_at_unit=kap,
                rows=rows, wall=time.time() - t0)


def main():
    global GAMMA
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    fine = len(sys.argv) > 2 and sys.argv[2] == "fine"
    if fine:
        # resolve the transition region: the coarse x2.15 grid quantises the crossing point
        GAMMA = list(np.geomspace(100.0, 5000.0, 18))
    hk = {3: (1, 1), 4: (2, 0), 7: (2, 1), 9: (3, 0), 12: (2, 2), 13: (3, 1), 16: (4, 0),
          19: (3, 2), 21: (4, 1), 25: (5, 0), 27: (3, 3), 28: (4, 2)}[T]
    jobs = [(lat, *hk, rho) for lat in LATTICES for rho in RHO]
    print(len(jobs), "continuation paths x", len(GAMMA), "gammas")
    t0 = time.time()
    res = Parallel(n_jobs=min(14, len(jobs)), verbose=2)(
        delayed(continuation)(*j) for j in jobs)
    (ROOT / "data" / f"h1_scan_T{T}{'_fine' if fine else ''}.json").write_text(json.dumps(
        dict(T=T, gamma=GAMMA, rho=RHO, paths=res), indent=1))
    print(f"total {time.time() - t0:.0f}s")
    # quick collapse summary: gamma_eff at which asphericity crosses half its max, per path
    print(f"{'lattice':10s} {'rho':>5s} {'g_nom(1/2)':>10s} {'g_eff(1/2)':>10s}")
    for p in res:
        rows = [r for r in p["rows"] if not r["diverged"]]
        a = np.array([r["asphericity"] for r in rows])
        amax = a.max()
        if amax < 1e-6:
            continue
        i = int(np.argmax(a > 0.5 * amax))
        print(f"{p['lattice']:10s} {p['rho']:5.2f} {rows[i]['gamma_nom']:10.0f} "
              f"{rows[i]['gamma_eff']:10.0f}")


if __name__ == "__main__":
    main()
