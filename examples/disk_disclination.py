"""Single 5-fold disclination in a planar triangular-lattice disk.

Five 60-degree sectors of the triangular lattice glued around an apex give a site with
coordination 5. Forced flat, the disk carries the disclination's in-plane strain; it buckles
into a cone when gamma_disk = Y R^2 / kappa exceeds a threshold near 154 (Seung & Nelson 1988,
as quoted by Lidmar, Mirny & Nelson 2003). Continuum moduli of the unit triangular lattice:
Y = 2 k / sqrt(3), kappa = sqrt(3) kappa_b / 2.

Usage: python -m uv run python examples/disk_disclination.py [N ...]
Writes data/validate_disk.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from disclina.geometry.disk import disk_disclination

ROOT = Path(__file__).resolve().parents[1]


def make_relax(N: int):
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize as sp_minimize

    from disclina.energy import terms

    X0, edges, dihedrals = disk_disclination(N)
    je, jd = jnp.asarray(edges), jnp.asarray(dihedrals)
    n = len(X0)

    def energy(x, kappa_b):
        X = x.reshape(n, 3)
        return (terms.stretching(X, je, 1.0, 1.0)
                + terms.bending(X, jd, kappa_b))

    vg = jax.jit(jax.value_and_grad(energy))
    rng = np.random.default_rng(0)
    X_init = X0 + np.c_[np.zeros((n, 2)), 1e-3 * rng.standard_normal(n)]

    def relax(kappa_b):
        res = sp_minimize(lambda x: tuple(map(np.asarray, vg(x, kappa_b))),
                          X_init.ravel(), jac=True, method="L-BFGS-B",
                          options=dict(maxiter=20000, gtol=1e-8, ftol=1e-16, maxcor=30))
        X = res.x.reshape(n, 3)
        # amplitude = RMS distance from the best-fit plane, in units of the disk radius
        Xc = X - X.mean(axis=0)
        w = np.linalg.svd(Xc, full_matrices=False)[2][2]
        amp = float(np.sqrt(np.mean((Xc @ w) ** 2)) / N)
        return amp, res

    return relax, n


def threshold(N: int, amp_c: float = 0.01):
    """Bisect gamma_disk = Y N^2 / kappa for the buckling threshold at disk radius N."""
    relax, n = make_relax(N)
    Y, c = 2 / np.sqrt(3), np.sqrt(3) / 2  # kappa = c * kappa_b

    def amp_at(gamma):
        kappa_b = Y * N * N / (gamma * c)
        t0 = time.perf_counter()
        amp, res = relax(kappa_b)
        print(f"  N={N} gamma={gamma:8.2f} amp={amp:.5f} "
              f"iters={res.nit} {time.perf_counter() - t0:.1f}s", flush=True)
        return amp

    lo, hi = 50.0, 500.0
    assert amp_at(lo) < amp_c < amp_at(hi), "bracket failed"
    for _ in range(10):
        mid = np.sqrt(lo * hi)
        if amp_at(mid) > amp_c:
            hi = mid
        else:
            lo = mid
    return float(np.sqrt(lo * hi)), n


def main():
    sizes = [int(v) for v in sys.argv[1:]] or [12, 16, 20]
    out = {}
    for N in sizes:
        t0 = time.perf_counter()
        g, n = threshold(N)
        out[str(N)] = dict(gamma_threshold=g, nodes=n, seconds=time.perf_counter() - t0)
        print(f"N={N} ({n} nodes): gamma_threshold = {g:.1f}")
    (ROOT / "data" / "validate_disk.json").write_text(json.dumps(out, indent=1))
    print("reference: ~154 (Seung & Nelson 1988 via Lidmar, Mirny & Nelson 2003)")


if __name__ == "__main__":
    main()
