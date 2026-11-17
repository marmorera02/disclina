"""HSV-1 capsid, intact versus penton-removed: simulated indentation.
Usage: python -m uv run python examples/hsv1_penton_removal.py
Writes data/hsv1_penton_removal.json."""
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
sys.path.insert(0, str(Path(__file__).parent))
RHOS = [0.3, 1.0, 3.0, 48.645]  # last = structure-derived (out of estimator domain), sensitivity
VARIANTS = ["intact", "W1", "W2"]
AXES = ["2", "3", "5"]
NU = 1.0 / 3.0


def one(variant, rho, axis, gamma, R_nm):
    from disclina.energy.assign import Params
    from disclina.energy.model import EnergyModel
    from disclina.geometry.triangulate import build_shell
    from disclina.geometry.variants import neighbour_triangles, pentamer_ids, remove_faces
    from disclina.solve.homogenize import bending_modulus, inplane_moduli, periodic_net
    from disclina.solve.indent import indent
    from disclina.solve.minimize import relax

    s = build_shell("kagome", 0, 4)
    if variant != "intact":
        pent = pentamer_ids(s)
        rem = list(pent) + (list(neighbour_triangles(s, pent)) if variant == "W2" else [])
        s = remove_faces(s, rem)
    net = periodic_net("kagome")
    Y = inplane_moduli(net, Params(rho=rho))["Y"]
    kap1 = bending_modulus(net, Params(rho=rho, kappa_large=1.0), ms=(16, 24))["kappa"]
    kl = Y * s.R0**2 / (gamma * kap1)
    pr = Params(rho=rho, kappa_large=kl)
    m = EnergyModel(s)
    r = relax(m, pr, seed=0)
    tip = 15.0 / R_nm * s.R0  # 15 nm tip, in units of the model radius
    t0 = time.time()
    ir = indent(m, pr, r.X, axis=axis, n_steps=40, depth_max_frac=0.25, tip_radius=tip)
    d5, f5 = ir.first_force_drop(0.05)
    drop_rel = None  # relative force drop at failure: lowest force within 3 steps after the peak
    if np.isfinite(f5):
        i = int(np.argmax(ir.force >= f5))
        if i + 1 < len(ir.force):
            drop_rel = float(1 - np.min(ir.force[i + 1:i + 4]) / f5)
    return dict(variant=variant, rho=rho, axis=axis, k=ir.spring_constant(),
                drop_depth_frac=None if not np.isfinite(d5) else float(d5 / (2 * s.R0)),
                drop_force=None if not np.isfinite(f5) else float(f5), drop_rel=drop_rel,
                depth=ir.depth.tolist(), force=ir.force.tolist(), R0=s.R0, N=s.N,
                wall=time.time() - t0, rest_converged=r.converged)


def main():
    from disclina.capsid.pipeline import classify_entities, estimator_EN, load

    cap = load("6CGR")
    classify_entities(cap)
    en = estimator_EN(cap)
    R_nm = en["R"] / 10.0
    gamma_en = 12 * (1 - NU**2) * (en["R"] / en["h_eff"]) ** 2
    print(f"6CGR: R = {R_nm:.1f} nm, h = {en['h_eff'] / 10:.2f} nm, gamma_EN = {gamma_en:.0f}",
          flush=True)
    gammas = {"EN": gamma_en, "lit1500": 1500.0}
    jobs = [(v, r, a, gn) for gn in gammas for v in VARIANTS for r in RHOS for a in AXES]
    t0 = time.time()
    res = Parallel(n_jobs=12, verbose=2)(
        delayed(one)(v, r, a, gammas[gn], R_nm) for v, r, a, gn in jobs)
    for (v, r, a, gn), x in zip(jobs, res, strict=True):
        x["gamma_tag"], x["gamma"] = gn, gammas[gn]
    (ROOT / "data" / "hsv1_penton_removal.json").write_text(json.dumps(
        dict(gammas=gammas, R_nm=R_nm, runs=res), indent=1))
    print(f"{len(res)} runs in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
