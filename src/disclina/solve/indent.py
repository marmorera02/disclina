"""Simulated AFM nano-indentation.

The shell rests on a flat substrate (z >= z_floor) and a rigid spherical tip moves down along z.
Both are stiff one-sided harmonic walls. The chosen symmetry axis is rotated onto z. Displacement
control: the tip lowers in steps, the shell relaxes from the previous state, and the force is the
derivative of the energy w.r.t. the tip height.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize as sp_minimize

from ..analysis.observables import edge_strains, fivefold_axes, threefold_axes
from ..energy.assign import Params, edge_stiffness
from ..energy.model import EnergyModel, Stiffness
from ..geometry.icosa import icosahedron


def symmetry_axis(kind) -> np.ndarray:
    """Unit vector of an icosahedral symmetry axis ("5", "3", "2"), or any direction given as a
    3-vector (for a tube lying along z, a vector in the xy plane presses on its side)."""
    if not isinstance(kind, str):
        a = np.asarray(kind, float)
        if a.shape != (3,) or np.linalg.norm(a) == 0:
            raise ValueError("an indentation direction needs a nonzero 3-vector")
        return a / np.linalg.norm(a)
    if kind == "5":
        a = fivefold_axes()[0]
    elif kind == "3":
        a = threefold_axes()[0]
    elif kind == "2":
        V, F = icosahedron()
        a = V[F[0, 0]] + V[F[0, 1]]
    else:
        raise ValueError(kind)
    return a / np.linalg.norm(a)


def rotation_to_z(a: np.ndarray) -> np.ndarray:
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, z)
    c = float(a @ z)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


@dataclass
class IndentResult:
    depth: np.ndarray  # tip displacement after first contact, units of a
    force: np.ndarray  # units k_large * a
    eps_max: np.ndarray  # max edge tensile strain per step
    eps_max_by_class: list  # dicts per step
    X: list  # configurations (subsampled)
    axis: str | np.ndarray
    R0: float

    def spring_constant(self, max_depth_frac: float = 0.1) -> float:
        """Slope of F(depth) over 0 < depth < max_depth_frac * 2 R0 (linear regime)."""
        m = (self.depth > 0) & (self.depth <= max_depth_frac * 2 * self.R0)
        return float(np.polyfit(self.depth[m], self.force[m], 1)[0])

    def first_force_drop(self, drop_frac: float = 0.05) -> tuple[float, float]:
        """(depth, force) at the peak just before the first force drop of at least `drop_frac`
        of the running maximum, as AFM defines failure. No strain or bond threshold is assumed:
        the drop is whatever the mechanics of the shell produce (buckling, snap-through, bond
        rupture). Returns (nan, nan) if the force never drops that much within the run."""
        F = self.force
        peak = np.maximum.accumulate(F)
        drops = np.where((peak > 0) & (F < (1.0 - drop_frac) * peak))[0]
        if len(drops) == 0:
            return np.nan, np.nan
        i = int(np.argmax(F[:drops[0]])) if drops[0] > 0 else 0
        return float(self.depth[i]), float(F[i])

    def break_point(self, eps_c: float) -> tuple[float, float]:
        """(depth, force) where the max tensile strain first reaches eps_c (linear interp.)."""
        i = np.argmax(self.eps_max >= eps_c)
        if self.eps_max[i] < eps_c:
            return np.nan, np.nan
        if i == 0:
            return float(self.depth[0]), float(self.force[0])
        t = (eps_c - self.eps_max[i - 1]) / (self.eps_max[i] - self.eps_max[i - 1])
        lerp = lambda a: float(a[i - 1] + t * (a[i] - a[i - 1]))  # noqa: E731
        return lerp(self.depth), lerp(self.force)


def indent(
    model: EnergyModel,
    params: Params,
    X_rest: np.ndarray,
    axis: str | np.ndarray = "5",
    depth_max_frac: float = 0.3,
    n_steps: int = 30,
    tip_radius: float | None = None,
    wall_k: float = 1e3,
    keep_every: int = 5,
    kr_support: float = 0.0,  # Winkler foundation per unit area (internal-support rule)
    stop_at_eps: float | None = None,  # stop once eps_max (or glue load) reaches this value
    gtol: float = 1e-6,
    maxiter: int = 20000,
    solver: str = "lbfgs",  # "lbfgs" (default, unchanged) or "newton" (L-BFGS warm start,
    # then trust-region Newton-Krylov with exact Hessian-vector products)
) -> IndentResult:
    shell = model.shell
    is_glue = hasattr(model, "stiffness")  # tile-and-glue model (energy/glue.py)
    st = model.stiffness(params) if is_glue else Stiffness.from_params(shell, params)
    Rm = rotation_to_z(symmetry_axis(axis))
    X = (X_rest - X_rest.mean(axis=0)) @ Rm.T
    z_floor = float(X[:, 2].min())
    z_top = float(X[:, 2].max())
    Rt = 0.63 * shell.R0 if tip_radius is None else tip_radius  # lambda: 20 nm tip / 31.6 nm
    n = shell.N
    raw = model.raw_energy
    xy0 = X[:, :2].mean(axis=0)
    # Adsorption: nodes of the bottom cap are pinned laterally to the substrate. Without this
    # the shell rolls about its lowest point and slides away from the tip.
    bottom = np.where(X[:, 2] < z_floor + 0.15 * shell.R0)[0]
    b_idx = jnp.asarray(bottom)
    b_xy = jnp.asarray(X[bottom, :2])

    def total(x, zc, *args):
        Y = x.reshape(n, 3)
        e = raw(x, *args)
        e += 0.5 * wall_k * jnp.sum(jnp.maximum(z_floor - Y[:, 2], 0.0) ** 2)
        c = jnp.array([0.0, 0.0, 0.0]).at[2].set(zc).at[:2].set(jnp.asarray(xy0))
        d = jnp.linalg.norm(Y - c, axis=1)
        e += 0.5 * wall_k * jnp.sum(jnp.maximum(Rt - d, 0.0) ** 2)
        e += 0.5 * wall_k * jnp.sum((Y[b_idx, :2] - b_xy) ** 2)
        if kr_support > 0:
            A_node = 4 * jnp.pi * shell.R0**2 / n
            r = jnp.linalg.norm(Y - jnp.mean(Y, axis=0), axis=1)
            e += 0.5 * kr_support * A_node * jnp.sum((r - shell.R0) ** 2)
        return e

    vg = jax.jit(jax.value_and_grad(total))
    dFdz = jax.jit(jax.grad(total, argnums=1))
    f_only = jax.jit(total)
    g_only = jax.jit(jax.grad(total))
    hvp = jax.jit(lambda x, v, zc, *a: jax.jvp(lambda y: jax.grad(total)(y, zc, *a),
                                               (x,), (v,))[1])
    if solver not in ("lbfgs", "newton"):
        raise ValueError(solver)
    depths = np.linspace(0, depth_max_frac * 2 * shell.R0, n_steps + 1)
    out_F, out_e, out_c, out_X = [], [], [], []
    x = X.ravel().copy()
    if not is_glue:
        k_e = edge_stiffness(shell, params)
        sp = np.sort(shell.edge_species, axis=1)
    else:
        # does not depend on Y: hoisted out of the per-step loop (was recomputed every step)
        r_break_arr = model.r_break(params)
    for s, dz in enumerate(depths):
        zc = z_top + Rt - dz
        if solver == "newton":
            # coarse L-BFGS to enter the basin, then Newton-Krylov to the requested gtol; the
            # Newton step handles the ill-conditioning that makes L-BFGS need thousands of
            # iterations (soft glue hinge next to stiff plates)
            x = sp_minimize(lambda v, zc=zc: tuple(map(np.asarray, vg(v, zc, *st.args()))), x,
                            jac=True, method="L-BFGS-B",
                            options=dict(maxiter=300, gtol=1e-3, ftol=1e-15, maxcor=30)).x
            res = sp_minimize(
                lambda v, zc=zc: float(f_only(v, zc, *st.args())), x, method="trust-krylov",
                jac=lambda v, zc=zc: np.asarray(g_only(v, zc, *st.args())),
                hessp=lambda v, p, zc=zc: np.asarray(hvp(v, p, zc, *st.args())),
                options=dict(gtol=gtol, maxiter=maxiter))
        else:
            res = sp_minimize(lambda v, zc=zc: tuple(map(np.asarray, vg(v, zc, *st.args()))), x,
                              jac=True, method="L-BFGS-B",
                              options=dict(maxiter=maxiter, gtol=gtol, ftol=1e-15, maxcor=30,
                                           maxls=50))
        x = res.x
        out_F.append(-float(dFdz(x, zc, *st.args())))
        Y = x.reshape(n, 3)
        if is_glue:
            # glue load = extension / extension at maximum force; >= 1 means the bond yields.
            # past that point the Morse potential softens (force falls back toward zero), so
            # the landscape flattens and L-BFGS can wander for thousands of iterations on a
            # configuration that is no longer physically meaningful; stop there (stop_at_eps).
            load = model.glue_extension(Y) / r_break_arr
            out_e.append(float(load.max()))
            out_c.append(dict(glue_load_max=float(load.max()),
                              glue_yielded=int(np.sum(load >= 1.0)),
                              worst_glue=int(np.argmax(load))))
            if s % keep_every == 0:
                out_X.append(Y.copy())
            if stop_at_eps is not None and out_e[-1] >= stop_at_eps:
                break
            continue
        eps = edge_strains(shell, Y)
        out_e.append(float(eps.max()))
        cls = {}
        for a, b, nm in ((0, 0, "LL"), (0, 1, "LS"), (1, 1, "SS"), (0, 2, "LV"), (1, 2, "SV"),
                         (2, 2, "VV")):
            m = (sp[:, 0] == a) & (sp[:, 1] == b)
            if m.any():
                cls[nm] = float(eps[m].max())
        cls["k_weighted_max"] = float((k_e * np.maximum(eps, 0)).max())
        out_c.append(cls)
        if s % keep_every == 0:
            out_X.append(Y.copy())
        if stop_at_eps is not None and out_e[-1] >= stop_at_eps:
            break
    return IndentResult(depths[:len(out_F)], np.array(out_F), np.array(out_e), out_c, out_X,
                        axis, shell.R0)
