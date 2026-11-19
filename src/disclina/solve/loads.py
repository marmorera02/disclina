"""Mechanical loading of an open tube: pull, push, twist and bend through its end rings.

The bottom end ring is clamped. The top end ring is a rigid body with six degrees of freedom
(translation t, rotation vector w about its own centre). One of them is prescribed (the control),
the others are either held at zero or left free, in which case the minimisation drives the
corresponding generalised force to zero. The generalised force conjugate to the control is the
derivative of the energy with respect to it, read exactly by automatic differentiation:

    drive "tz": axial force          (free: lateral shift, tilt; twist free or clamped)
    drive "wz": torque about the axis (free: axial shift unless clamped, lateral shift, tilt)
    drive "wx": bending moment        (all other degrees of freedom free: pure moment, no shear)

A pure moment M = EI * angle / L_free, so the bending rigidity EI follows from the slope. A
chiral lattice couples the loads (stretching twists a helical tube); leaving the twist free in a
pull test measures that coupling directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize as sp_minimize
from scipy.sparse.linalg import LinearOperator, eigsh

from ..analysis.observables import edge_strains
from ..energy.assign import Params
from ..energy.model import EnergyModel, Stiffness

DOF = ("tx", "ty", "tz", "wx", "wy", "wz")
_ALIAS = {"pull": "tz", "push": "tz", "twist": "wz", "bend": "wx"}
# End-ring coordinates relaxed by default. Lateral shift and tilt are always relaxed, so that the
# load is a pure force, torque or moment. Pull and twist clamp the other of the two (rotation about
# the axis, shift along it); a pure bending moment leaves everything else free. Pass free=(...,
# "wz") to a pull test to let a helical tube twist while it stretches.
DEFAULT_FREE = {
    "tz": ("tx", "ty", "wx", "wy"),
    "wz": ("tx", "ty", "wx", "wy"),
    "wx": ("tx", "ty", "tz", "wy", "wz"),
    "wy": ("tx", "ty", "tz", "wx", "wz"),
    "tx": ("ty", "tz", "wx", "wy", "wz"),
    "ty": ("tx", "tz", "wx", "wy", "wz"),
}


def _rotation(w):
    """Rotation matrix of the rotation vector w (safe at w = 0 for value and gradient)."""
    th = jnp.sqrt(jnp.dot(w, w) + 1e-24)
    a = jnp.sinc(th / jnp.pi)  # sin(th) / th
    b = 0.5 * jnp.sinc(th / (2 * jnp.pi)) ** 2  # (1 - cos th) / th^2
    K = jnp.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    return jnp.eye(3) + a * K + b * (K @ K)


@dataclass
class LoadResult:
    drive: str
    control: np.ndarray  # prescribed values (length for t*, radian for w*)
    force: np.ndarray  # generalised force conjugate to the control
    energy: np.ndarray
    eps_max: np.ndarray  # largest tensile edge strain per step
    pose: np.ndarray  # (steps, 6) the six end-ring coordinates after relaxation
    X: list  # configurations (subsampled)
    L_free: float  # axial length between the two clamped bands
    R0: float
    free: tuple
    lam_min: np.ndarray | None = None  # lowest Hessian eigenvalue per step (track_stability)
    meta: dict = field(default_factory=dict)

    def stiffness(self, max_control: float | None = None) -> float:
        """Slope force / control through the origin over the initial linear range."""
        c, f = self.control, self.force
        m = np.abs(c) > 0
        if max_control is not None:
            m &= np.abs(c) <= max_control
        if m.sum() < 1:
            return float("nan")
        return float(np.sum(c[m] * f[m]) / np.sum(c[m] ** 2))

    def bifurcation(self) -> tuple[float, float]:
        """(control, force) where the lowest Hessian eigenvalue of the loaded state first crosses
        zero (linear interpolation): the buckling load of the branch that was followed. It does
        not depend on step size or noise, unlike the first force drop. (nan, nan) if the state
        stayed stable or stability was not tracked."""
        if self.lam_min is None:
            return float("nan"), float("nan")
        lam = self.lam_min
        neg = np.where(lam <= 0)[0]
        if len(neg) == 0:
            return float("nan"), float("nan")
        i = int(neg[0])
        if i == 0:
            return float(self.control[0]), float(self.force[0])
        t = lam[i - 1] / (lam[i - 1] - lam[i])
        return (float(self.control[i - 1] + t * (self.control[i] - self.control[i - 1])),
                float(self.force[i - 1] + t * (self.force[i] - self.force[i - 1])))

    def first_force_drop(self, drop_frac: float = 0.05) -> tuple[float, float]:
        """(control, force) at the peak before the first drop of at least `drop_frac` of the
        running maximum of |force|; (nan, nan) if the force never drops that much."""
        F = np.abs(self.force)
        peak = np.maximum.accumulate(F)
        drops = np.where((peak > 0) & (F < (1.0 - drop_frac) * peak))[0]
        if len(drops) == 0:
            return float("nan"), float("nan")
        i = int(np.argmax(F[:drops[0]])) if drops[0] > 0 else 0
        return float(self.control[i]), float(F[i])


def end_rings(X: np.ndarray, width: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Node indices of the bottom and top clamped bands: nodes within `width` of either end."""
    z = X[:, 2]
    return np.where(z <= z.min() + width + 1e-9)[0], np.where(z >= z.max() - width - 1e-9)[0]


def drive_tube(
    model: EnergyModel,
    params: Params,
    X_rest: np.ndarray,
    drive: str,
    values,
    free: tuple | None = None,
    clamp_width: float = 1.0,
    perturb: float = 1e-3,
    seed: int | None = 0,
    gtol: float = 1e-6,
    maxiter: int = 20000,
    keep_every: int = 1,
    stop_at_eps: float | None = None,
    stop_at_drop: float | None = None,
    track_stability: bool = False,
) -> LoadResult:
    """Prescribe `drive` (one of DOF, or pull / push / twist / bend) over `values`, relaxing
    everything else. `free` lists the end-ring coordinates that are relaxed (default
    DEFAULT_FREE[drive]); the rest are held at zero. X_rest should be a relaxed state."""
    drive = _ALIAS.get(drive, drive)
    if drive not in DOF:
        raise ValueError(f"drive must be one of {DOF}")
    shell = model.shell
    if not shell.is_open:
        raise ValueError("drive_tube needs an open (tube) shell")
    if free is None:
        free = DEFAULT_FREE[drive]
    if drive in free:
        raise ValueError("the driven coordinate cannot also be free")
    st = Stiffness.from_params(shell, params)
    X0 = np.asarray(X_rest, float).copy()
    bot, top = end_rings(X0, clamp_width)
    n = shell.N
    free_nodes = np.setdiff1d(np.arange(n), np.concatenate([bot, top]))
    c_top = X0[top].mean(axis=0)
    L_free = float(X0[top, 2].min() - X0[bot, 2].max())
    fi = [DOF.index(d) for d in free]
    di = DOF.index(drive)
    raw = model.raw_energy
    Xj, topj, freej = jnp.asarray(X0), jnp.asarray(top), jnp.asarray(free_nodes)
    Xtop0, ctop = jnp.asarray(X0[top]), jnp.asarray(c_top)

    def assemble(z, s):
        q = jnp.zeros(6).at[di].set(s)
        if fi:
            q = q.at[jnp.asarray(fi)].set(z[3 * len(free_nodes):])
        X = Xj.at[freej].set(z[:3 * len(free_nodes)].reshape(-1, 3))
        Rm = _rotation(q[3:])
        return X.at[topj].set(ctop + (Xtop0 - ctop) @ Rm.T + q[:3]), q

    def total(z, s, *a):
        X, _ = assemble(z, s)
        return raw(X.ravel(), *a)

    vg = jax.jit(jax.value_and_grad(total))
    dEds = jax.jit(jax.grad(total, argnums=1))
    grad_z = jax.grad(total)
    hvp = jax.jit(lambda z, v, s, *a: jax.jvp(lambda y: grad_z(y, s, *a), (z,), (v,))[1])
    pose_fn = jax.jit(lambda z, s: assemble(z, s))

    rng = np.random.default_rng(seed)
    xf = X0[free_nodes] + (perturb * rng.standard_normal((len(free_nodes), 3)) if perturb else 0.0)
    z = np.concatenate([xf.ravel(), np.zeros(len(fi))])
    out = dict(F=[], E=[], eps=[], pose=[], X=[], c=[], lam=[])
    for step, s in enumerate(np.asarray(values, float)):
        res = sp_minimize(lambda v, s=s: tuple(map(np.asarray, vg(v, s, *st.args()))), z,
                          jac=True, method="L-BFGS-B",
                          options=dict(maxiter=maxiter, gtol=gtol, ftol=1e-15, maxcor=30,
                                       maxls=50))
        z = res.x
        X, q = pose_fn(z, s)
        X, q = np.asarray(X), np.asarray(q)
        out["c"].append(float(s))
        out["F"].append(float(dEds(z, s, *st.args())))
        out["E"].append(float(res.fun))
        out["eps"].append(float(edge_strains(shell, X).max()))
        out["pose"].append(q)
        if step % keep_every == 0:
            out["X"].append(X)
        if track_stability:
            op = LinearOperator((len(z), len(z)), dtype=float,
                                matvec=lambda v, s=s, z=z: np.asarray(
                                    hvp(z, jnp.asarray(v), s, *st.args())))
            out["lam"].append(float(eigsh(op, k=1, which="SA", tol=1e-6, ncv=40,
                                          return_eigenvectors=False)[0]))
        if stop_at_eps is not None and out["eps"][-1] >= stop_at_eps:
            break
        if stop_at_drop is not None and abs(out["F"][-1]) < (1.0 - stop_at_drop) * max(
                abs(f) for f in out["F"]):
            break  # the force has fallen: buckled or failed, the rest is post-failure
    return LoadResult(
        drive=drive, control=np.array(out["c"]), force=np.array(out["F"]),
        energy=np.array(out["E"]), eps_max=np.array(out["eps"]), pose=np.array(out["pose"]),
        X=out["X"], L_free=L_free, R0=shell.R0, free=tuple(free),
        lam_min=np.array(out["lam"]) if track_stability else None,
        meta=dict(clamp_width=clamp_width, n_clamped=int(len(bot) + len(top))),
    )
