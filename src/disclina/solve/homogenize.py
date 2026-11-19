"""Effective continuum moduli of a triangulated tiling.

A rectangular periodic cell (width W = A along a1, height H = sqrt3 A) is built with the same
centre insertion and stiffness rules as the shell. In-plane moduli come from the exact linear
response: the Hessian of the cell energy w.r.t. node positions and the macroscopic strain,
with internal (non-affine) relaxation eliminated by a Schur complement. Bending comes from
rolling a ring of m cells into a cylinder, relaxing, and extrapolating E R^2 / area to R -> inf.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize as sp_minimize
from scipy.spatial import cKDTree

from ..energy.assign import Params, species_stiffness
from ..geometry.graph import bonds_by_length, rotation_system, trace_faces
from ..geometry.tilings import Tiling, circumradius, get_tiling, planar_patch, rot2
from ..geometry.triangulate import DEFAULT_SPECIES, SPECIES, SPOKE_EDGE, TILING_EDGE


@dataclass(frozen=True)
class PeriodicNet:
    """Elements reference (canonical node, cell offset ox, oy). Positions: y[c] + ox C1 + oy C2."""

    y0: np.ndarray  # (n, 3) reference positions in the cell
    W: float
    H: float
    edges: np.ndarray  # (E, 2, 3) = per endpoint (node, ox, oy)
    edge_kind: np.ndarray
    edge_species: np.ndarray  # (E, 2)
    edge_l0: np.ndarray
    dihedrals: np.ndarray  # (D, 4, 3)
    dihedral_kind: np.ndarray
    dihedral_species: np.ndarray  # (D, 2)
    name: str

    @property
    def area(self) -> float:
        return self.W * self.H


def periodic_net(tiling: Tiling | str, species_map: dict[int, str] | None = None) -> PeriodicNet:
    if isinstance(tiling, str):
        tiling = get_tiling(tiling)
    smap = species_map or DEFAULT_SPECIES[tiling.name]
    A = tiling.A
    W, H = A, np.sqrt(3.0) * A
    # Rotate so a1 lies along x; then (W, 0) and (0, H) are lattice vectors.
    R = rot2(-np.arctan2(tiling.a1[1], tiling.a1[0]))
    xy, _ = planar_patch(tiling, 6 * H)
    xy = xy @ R.T
    e = bonds_by_length(xy, 1 - 1e-9, 1 + 1e-9)
    X3 = np.c_[xy, np.zeros(len(xy))]
    faces = [f for f in trace_faces(rotation_system(X3, e, np.tile([0, 0, 1.0], (len(xy), 1))))
             if len(f) <= 12 and _area(xy[f]) > 0]

    # Nodes: tiling sites + centres of polygons with > 3 sides.
    pts = [xy]
    face_node = -np.ones(len(faces), dtype=np.int64)
    n = len(xy)
    for p, f in enumerate(faces):
        if len(f) > 3:
            face_node[p] = n
            pts.append(xy[f].mean(axis=0, keepdims=True))
            n += 1
    P = np.concatenate(pts)
    shift = np.array([0.1234567 * W, 0.0765432 * H])  # generic origin for the reference cell
    cell = np.floor((P - shift) / [W, H]).astype(np.int64)
    wrapped = P - cell * [W, H]
    ref = np.all(cell == 0, axis=1)
    can_pos = wrapped[ref]
    tree = cKDTree(can_pos)
    d, can = tree.query(wrapped)
    ok = d < 1e-6  # nodes near the patch edge may be incomplete but still map

    def inst(i):
        return (int(can[i]), int(cell[i, 0]), int(cell[i, 1]))

    tris, tri_face = [], []
    for p, f in enumerate(faces):
        if face_node[p] < 0:
            tris.append(list(f))
            tri_face.append(p)
        else:
            for i in range(len(f)):
                tris.append([face_node[p], f[i], f[(i + 1) % len(f)]])
                tri_face.append(p)
    half = {}
    for t, (a, b, c) in enumerate(tris):
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            half[(u, v)] = (t, w)

    ftype = np.array([len(f) for f in faces])
    fspec = np.array([SPECIES.index(smap[int(t)]) for t in ftype])
    E_, Ek, Es, El, D_, Dk, Ds = [], [], [], [], [], [], []
    for (u, v), (t1, w1) in half.items():
        if u > v or (v, u) not in half:
            continue
        mid = 0.5 * (P[u] + P[v])
        if not np.all(np.floor((mid - shift) / [W, H]) == 0):
            continue
        t2, w2 = half[(v, u)]
        if not all(ok[[u, v, w1, w2]]):
            raise RuntimeError("patch too small for periodic cell")
        base = cell[u]

        def rel(i, base=base):
            c_, ox, oy = inst(i)
            return (c_, ox - base[0], oy - base[1])

        spoke = u >= len(xy) or v >= len(xy)
        p1, p2 = tri_face[t1], tri_face[t2]
        E_.append([rel(u), rel(v)])
        Ek.append(SPOKE_EDGE if spoke else TILING_EDGE)
        Es.append((fspec[p1], fspec[p2]))
        El.append(circumradius(int(ftype[p1])) if spoke else 1.0)
        D_.append([rel(u), rel(v), rel(w1), rel(w2)])
        Dk.append(SPOKE_EDGE if spoke else TILING_EDGE)
        Ds.append((fspec[p1], fspec[p2]))
    y0 = np.c_[can_pos, np.zeros(len(can_pos))]
    return PeriodicNet(
        y0, W, H, np.array(E_), np.array(Ek), np.array(Es), np.array(El),
        np.array(D_), np.array(Dk), np.array(Ds), tiling.name,
    )


def _area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def _stiffness(net: PeriodicNet, params: Params):
    class _S:  # minimal shell stand-in for species_stiffness
        meta = {"lattice": net.name}

        @staticmethod
        def has_species(s):
            return bool(np.any(net.edge_species == s))

    k_s, kap_s = species_stiffness(_S, params)
    ks = k_s[net.edge_species]
    k = np.where(net.edge_kind == SPOKE_EDGE, ks[:, 0], 0.5 * ks.sum(axis=1))
    a, b = kap_s[net.dihedral_species[:, 0]], kap_s[net.dihedral_species[:, 1]]
    kap = np.where(net.dihedral_kind == SPOKE_EDGE, a, 2 * a * b / (a + b))
    return k, kap


def _cell_energy(net: PeriodicNet, k, kap):
    eidx = jnp.asarray(net.edges)
    didx = jnp.asarray(net.dihedrals)
    l0 = jnp.asarray(net.edge_l0)
    k = jnp.asarray(k)
    kap = jnp.asarray(kap)

    def energy(y, C):  # C: (2, 3) cell vectors
        def pos(idx):
            return y[idx[..., 0]] + idx[..., 1:2] * C[0] + idx[..., 2:3] * C[1]

        pe = pos(eidx)
        L = jnp.linalg.norm(pe[:, 1] - pe[:, 0], axis=1)
        es = 0.5 * jnp.sum(k * (L - l0) ** 2)
        pd = pos(didx)
        xi, xj, xk, xl = pd[:, 0], pd[:, 1], pd[:, 2], pd[:, 3]
        na = jnp.cross(xj - xi, xk - xi)
        nb = jnp.cross(xi - xj, xl - xj)
        na = na / jnp.linalg.norm(na, axis=1, keepdims=True)
        nb = nb / jnp.linalg.norm(nb, axis=1, keepdims=True)
        eb = jnp.sum(kap * (1.0 - jnp.sum(na * nb, axis=1)))
        return es + eb

    return energy


def inplane_moduli(net: PeriodicNet, params: Params) -> dict:
    """Exact linear 2D elastic tensor in Voigt form (xx, yy, xy) with non-affine relaxation."""
    k, kap = _stiffness(net, params)
    energy = _cell_energy(net, k, kap)
    C0 = jnp.array([[net.W, 0.0, 0.0], [0.0, net.H, 0.0]])
    n = len(net.y0)

    def E_of(z):
        y = z[: 3 * n].reshape(n, 3)
        exx, eyy, exy = z[3 * n :]
        Fm = jnp.array([[1 + exx, exy, 0.0], [exy, 1 + eyy, 0.0], [0.0, 0.0, 1.0]])
        return energy(y @ Fm.T, C0 @ Fm.T)

    z0 = jnp.concatenate([jnp.asarray(net.y0).ravel(), jnp.zeros(3)])
    g = np.asarray(jax.grad(E_of)(z0))
    Hm = np.asarray(jax.hessian(E_of)(z0))
    Hyy, Hye, Hee = Hm[: 3 * n, : 3 * n], Hm[: 3 * n, 3 * n :], Hm[3 * n :, 3 * n :]
    Ceff = (Hee - Hye.T @ np.linalg.pinv(Hyy, rcond=1e-10) @ Hye) / net.area
    # Voigt with engineering shear gamma = 2 exy: W = 1/2 e^T C e, e = (exx, eyy, 2 exy)
    D = np.diag([1.0, 1.0, 0.5])
    C = D @ Ceff @ D
    lam_ = C[0, 1]
    mu = C[2, 2]
    Y = 4 * mu * (lam_ + mu) / (lam_ + 2 * mu)
    nu = lam_ / (lam_ + 2 * mu)
    aniso = max(abs(C[0, 0] - C[1, 1]), abs(C[0, 0] - (lam_ + 2 * mu)), abs(C[0, 2]),
                abs(C[1, 2])) / C[0, 0]
    return dict(C=C, lam=lam_, mu=mu, Y=Y, nu=nu, anisotropy=float(aniso),
                residual_force=float(np.max(np.abs(g[: 3 * n]))))


def bending_modulus(net: PeriodicNet, params: Params, ms=(16, 24, 32), relax=True) -> dict:
    """Cylinder bending: ring of m cells around the circumference, periodic along the axis."""
    k, kap = _stiffness(net, params)
    n = len(net.y0)
    vals = []
    for m in ms:
        R = m * net.W / (2 * np.pi)
        # replicate nodes around the ring: node (c, ix) -> index ix * n + c
        def ring_idx(idx, m=m):
            c, ox, oy = idx[..., 0], idx[..., 1], idx[..., 2]
            out = np.zeros(idx.shape[:-1] + (3,), dtype=np.int64)
            ix = np.arange(m).reshape((m,) + (1,) * (idx.ndim - 1))
            out = np.broadcast_to(out, (m,) + out.shape).copy()
            out[..., 0] = ((ix + ox) % m) * n + c
            out[..., 1] = 0
            out[..., 2] = oy
            return out.reshape((-1,) + idx.shape[1:])

        e_idx = jnp.asarray(ring_idx(net.edges))
        d_idx = jnp.asarray(ring_idx(net.dihedrals))
        ke, kd = jnp.asarray(np.tile(k, m)), jnp.asarray(np.tile(kap, m))
        l0 = jnp.asarray(np.tile(net.edge_l0, m))
        ax = jnp.array([0.0, net.H, 0.0])

        def energy(x, e_idx=e_idx, d_idx=d_idx, ke=ke, kd=kd, l0=l0, ax=ax):
            y = x.reshape(-1, 3)

            def pos(idx):
                return y[idx[..., 0]] + idx[..., 2:3] * ax

            pe = pos(e_idx)
            L = jnp.linalg.norm(pe[:, 1] - pe[:, 0], axis=1)
            es = 0.5 * jnp.sum(ke * (L - l0) ** 2)
            pd = pos(d_idx)
            xi, xj, xk, xl = pd[:, 0], pd[:, 1], pd[:, 2], pd[:, 3]
            na = jnp.cross(xj - xi, xk - xi)
            nb = jnp.cross(xi - xj, xl - xj)
            na = na / jnp.linalg.norm(na, axis=1, keepdims=True)
            nb = nb / jnp.linalg.norm(nb, axis=1, keepdims=True)
            return es + jnp.sum(kd * (1.0 - jnp.sum(na * nb, axis=1)))

        flat = np.concatenate([net.y0 + [ix * net.W, 0, 0] for ix in range(m)])
        th = flat[:, 0] / R
        # outward normal must point away from the axis: sheet normal +z -> radial
        X = np.c_[R * np.sin(th), flat[:, 1], R * np.cos(th)]
        vg = jax.jit(jax.value_and_grad(energy))
        if relax:
            res = sp_minimize(lambda x, vg=vg: tuple(map(np.asarray, vg(x))), X.ravel(), jac=True,
                              method="L-BFGS-B", options=dict(maxiter=20000, gtol=1e-10,
                                                              ftol=1e-16, maxcor=30))
            Ecyl = float(res.fun)
        else:
            Ecyl = float(vg(X.ravel())[0])
        area = m * net.area
        vals.append((R, Ecyl / area))
    R_, w_ = np.array(vals).T
    # w = kappa / (2 R^2) + c / R^4: fit w R^2 = kappa/2 + c / R^2
    A_ = np.c_[np.ones_like(R_), 1 / R_**2]
    coef = np.linalg.lstsq(A_, w_ * R_**2, rcond=None)[0]
    return dict(kappa=2 * coef[0], R=R_, w=w_)


def effective_moduli(lattice: str, params: Params, species_map=None) -> dict:
    net = periodic_net(lattice, species_map)
    ip = inplane_moduli(net, params)
    b = bending_modulus(net, params)
    return dict(lattice=lattice, Y=ip["Y"], nu=ip["nu"], mu=ip["mu"], lam=ip["lam"],
                kappa=b["kappa"], anisotropy=ip["anisotropy"])


def triangular_network_tensor(a1, a2, k=1.0, frame_x=None) -> dict:
    """Cauchy-Born elastic tensor of a central-force triangular network on the (possibly strained)
    lattice a1, a2, rest lengths equal to the bond lengths (no pre-stress), spring constant k (a
    number, or one value per bond a1, a2, a2 - a1).

    One node per cell and no hinge term, so there is no internal relaxation: the tensor follows from
    the three bond vectors alone, C_abcd = (k / A) sum_b l_b^2 n_a n_b n_c n_d. Returned in
    engineering Voigt form (xx, yy, xy) in the frame whose x axis is `frame_x` (default: a1). For a
    cylinder, take x along the circumference. `Yy` is the modulus along y with zero stress along x,
    1 / S_yy of the 2D compliance; `Gxy` is C66 (valid when C16 = C26 = 0)."""
    a1, a2 = np.asarray(a1, float), np.asarray(a2, float)
    ex = a1 / np.linalg.norm(a1) if frame_x is None else np.asarray(frame_x, float)
    ex = ex / np.linalg.norm(ex)
    ey = np.array([-ex[1], ex[0]])
    A = abs(a1[0] * a2[1] - a1[1] * a2[0])
    C = np.zeros((3, 3))
    ks = np.broadcast_to(np.asarray(k, float), (3,))
    for kb, b in zip(ks, (a1, a2, a2 - a1), strict=True):
        l2 = b @ b
        nx, ny = (b @ ex) / np.sqrt(l2), (b @ ey) / np.sqrt(l2)
        w = kb * l2 / A
        q = np.array([nx * nx, ny * ny, nx * ny])
        C += w * np.outer(q, q)
    S = np.linalg.inv(C)
    return dict(C=C, S=S, C11=C[0, 0], C22=C[1, 1], C12=C[0, 1], C66=C[2, 2], C16=C[0, 2],
                C26=C[1, 2], Yy=float(1.0 / S[1, 1]), Yx=float(1.0 / S[0, 0]), Gxy=float(C[2, 2]),
                A=float(A))
