"""Dilation-rotation coupling of the chiral snub lattice under internal pressure.

On the chiral snub 3.3.3.3.6 lattice, isotropic dilation by
internal pressure rotates all hexamers coherently about their normals relative to the
icosahedral frame; on achiral lattices (kagome) the mean rotation is zero by symmetry.
Both enantiomers of the snub shell must give opposite signs (sign test of the implementation).

Usage: python -m uv run python examples/hexamer_rotation.py
Writes data/h3_chirality.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS",
                      "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]

GAMMA = 200.0  # below the buckling transition: near-spherical shells, clean dilation
P_TILDE = [0.0, 50.0, 100.0, 200.0, 400.0, 800.0]
RHO = [0.3, 1.0, 3.0]
CASES = [("snub", 2, 1), ("snub", 1, 2), ("kagome", 2, 1), ("3.12.12", 2, 1)]
# variant "b": achiral (3,0) wrapping isolates the lattice's own chirality -- kagome must give
# exactly zero there, snub the pure chiral signal; pressures kept below the inflation limit
VARIANT_B = dict(P_TILDE=[0.0, 25.0, 50.0, 75.0, 100.0, 125.0, 150.0],
                 CASES=[("snub", 3, 0), ("kagome", 3, 0), ("3.12.12", 3, 0)])


def run_one(lattice, h, k, rho, p_tilde):
    from disclina.analysis.observables import face_rotation
    from disclina.energy.assign import Params
    from disclina.energy.model import EnergyModel
    from disclina.geometry.triangulate import build_shell
    from disclina.solve.minimize import relax

    s = build_shell(lattice, h, k)
    m = EnergyModel(s)
    # gamma_nom = (4/3) k R0^2 / kappa_large
    kl = (4.0 / 3.0) * s.R0**2 / GAMMA
    pr = Params(rho=rho, kappa_large=kl, p=p_tilde * kl / s.R0**3)
    t0 = time.time()
    r = relax(m, pr, seed=0)
    fr = face_rotation(s, r.X)
    Rm = float(np.mean(np.linalg.norm(r.X - r.X.mean(axis=0), axis=1)))
    return dict(lattice=lattice, h=h, k=k, rho=rho, p_tilde=p_tilde,
                rot_mean_deg=np.degrees(fr["mean"]), rot_std_deg=np.degrees(fr["std"]),
                n_hex=fr["n"], R_ratio=Rm / s.R0, converged=r.converged,
                diverged=bool(Rm > 1.5 * s.R0), wall=time.time() - t0)


def main():
    import sys

    variant = sys.argv[1] if len(sys.argv) > 1 else ""
    cases, ptil = CASES, P_TILDE
    if variant == "b":
        cases, ptil = VARIANT_B["CASES"], VARIANT_B["P_TILDE"]
    jobs = [(lat, h, k, rho, pt) for (lat, h, k) in cases for rho in RHO for pt in ptil]
    print(len(jobs), "runs")
    t0 = time.time()
    res = Parallel(n_jobs=14, verbose=2)(delayed(run_one)(*j) for j in jobs)
    tag = f"_{variant}" if variant else ""
    (ROOT / "data" / f"h3_chirality{tag}.json").write_text(json.dumps(
        dict(gamma=GAMMA, runs=res), indent=1))
    for r in res:
        if r["rho"] == 1.0:
            print(f"{r['lattice']:8s} ({r['h']},{r['k']}) p={r['p_tilde']:5.0f} "
                  f"rot={r['rot_mean_deg']:+8.4f} +- {r['rot_std_deg']:.4f} deg "
                  f"R/R0={r['R_ratio']:.3f}{'  DIVERGED' if r['diverged'] else ''}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
