"""L-BFGS minimisation of an EnergyModel."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize as sp_minimize

from ..energy.assign import Params
from ..energy.model import EnergyModel, Stiffness

DIVERGENCE_RATIO = 1.5  # mean radius above this times R0 flags inflation


@dataclass
class Result:
    X: np.ndarray
    energy: float
    parts: dict
    grad_max: float
    n_iter: int
    converged: bool
    diverged: bool
    message: str
    params: Params
    seed: int | None
    wall: float
    observables: dict = field(default_factory=dict)


def relax(
    model: EnergyModel,
    params: Params,
    X_init: np.ndarray | None = None,
    perturb: float = 1e-3,
    seed: int | None = 0,
    gtol: float = 1e-6,  # max force in units k_large * a; 1e-8 is below float64 round-off
    maxiter: int = 20000,
) -> Result:
    shell = model.shell
    st = model.stiffness(params) if hasattr(model, "stiffness") else Stiffness.from_params(
        shell, params)
    X = np.array(shell.X0 if X_init is None else X_init, dtype=float)
    if perturb and seed is not None:
        X = X + perturb * np.random.default_rng(seed).standard_normal(X.shape)

    t0 = time.perf_counter()
    res = sp_minimize(
        lambda x: model.value_and_grad(x, st), X.ravel(), jac=True, method="L-BFGS-B",
        options=dict(maxiter=maxiter, gtol=gtol, ftol=1e-15, maxcor=30, maxls=50),
    )
    wall = time.perf_counter() - t0
    Xf = res.x.reshape(-1, 3)
    _, g = model.value_and_grad(Xf, st)
    gmax = float(np.max(np.abs(g)))
    Rmean = float(np.mean(np.linalg.norm(Xf - Xf.mean(axis=0), axis=1)))
    return Result(
        X=Xf, energy=float(res.fun), parts=model.parts(Xf, st), grad_max=gmax,
        n_iter=int(res.nit), converged=gmax <= 10 * gtol,
        diverged=Rmean > DIVERGENCE_RATIO * shell.R0 or not np.isfinite(res.fun),
        message=str(res.message), params=params, seed=seed, wall=wall,
    )
