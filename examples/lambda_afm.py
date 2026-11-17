"""Prediction of AFM nano-indentation of phage lambda with and without gpD.

Reads no measured values. Writes data/predictions_lambda_afm.json.
Run: python -m uv run python examples/lambda_afm.py
"""

from __future__ import annotations

import os

# One thread per worker: joblib runs many processes, and multithreaded XLA in each of them
# oversubscribes the CPU badly (observed: >10x slowdown).
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools
import json
import time
from pathlib import Path

from joblib import Parallel, delayed

H_NM = [1.8, 2.8]
RHO0 = [0.05, 0.1, 0.2]
RHO_GPD = [0.3, 1.0, 3.0]
EPS_C = [0.05, 0.10, 0.15]
AXES = ["2", "3", "5"]
R_NM = 31.6
NU = 1.0 / 3.0
OUT = Path(__file__).resolve().parents[1] / "data" / "predictions_lambda_afm.json"


def gamma_thin_shell(R, h, nu=NU):
    return 12 * (1 - nu**2) * (R / h) ** 2


def calibrate_kappa_large(rho0, gamma, R0):
    from disclina.energy.assign import Params
    from disclina.solve.homogenize import bending_modulus, inplane_moduli, periodic_net

    net = periodic_net("kagome")
    Y = inplane_moduli(net, Params(rho=rho0))["Y"]
    kap1 = bending_modulus(net, Params(rho=rho0, kappa_large=1.0), ms=(16, 24))["kappa"]
    return Y * R0**2 / (gamma * kap1), Y, kap1


def run_one(rho, kappa_large, axis):
    from disclina.energy.assign import Params
    from disclina.energy.model import EnergyModel
    from disclina.geometry.triangulate import build_shell
    from disclina.solve.indent import indent
    from disclina.solve.minimize import relax

    s = build_shell("kagome", 2, 1)
    m = EnergyModel(s)
    pr = Params(rho=rho, kappa_large=kappa_large)
    r = relax(m, pr, seed=0)
    t0 = time.time()
    ir = indent(m, pr, r.X, axis=axis, n_steps=40, depth_max_frac=0.25)
    out = dict(rho=rho, kappa_large=kappa_large, axis=axis, depth=ir.depth.tolist(),
               force=ir.force.tolist(), eps_max=ir.eps_max.tolist(), R0=s.R0,
               k=ir.spring_constant(), wall=time.time() - t0, rest_converged=r.converged)
    for ec in EPS_C:
        d, f = ir.break_point(ec)
        out[f"break_{ec}"] = (d, f)
    return out


def main():
    from disclina.geometry.triangulate import build_shell

    R0 = build_shell("kagome", 2, 1).R0
    jobs, meta = [], []
    for h, rho0 in itertools.product(H_NM, RHO0):
        g = gamma_thin_shell(R_NM, h)
        kl, Y, kap1 = calibrate_kappa_large(rho0, g, R0)
        meta.append(dict(h=h, rho0=rho0, gamma=g, kappa_large=kl, Y_eff=Y, kappa_eff_per_kl=kap1))
        for rho in [rho0] + RHO_GPD:
            for ax in AXES:
                jobs.append((h, rho0, rho, kl, ax))
    print(f"{len(jobs)} indentation runs on {os.cpu_count()} cores")
    res = Parallel(n_jobs=min(14, os.cpu_count()), verbose=5)(
        delayed(run_one)(rho, kl, ax) for (_, _, rho, kl, ax) in jobs
    )
    runs = []
    for (h, rho0, rho, kl, ax), r in zip(jobs, res, strict=True):
        r.update(h=h, rho0=rho0, gpd=rho != rho0)
        runs.append(r)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(dict(
        R_nm=R_NM, calibration=meta, runs=runs,
        grid=dict(h=H_NM, rho0=RHO0, rho_gpd=RHO_GPD, eps_c=EPS_C, axes=AXES)), indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
