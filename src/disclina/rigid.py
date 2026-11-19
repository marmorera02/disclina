"""Rigid-body contact network: subunits as rigid bodies joined by measured contact stiffnesses.

Each subunit (chain) is a rigid body with six degrees of freedom q = (t, theta): translation of its
centroid and small rotation about it. Two subunits that touch carry a 12 x 12 stiffness matrix for
their relative motion, measured on the atoms with the clamped-boundary pair elastic network
(`pair_stiffness_rb`): the atoms of each chain far from the partner follow the rigid motion, the
atoms near the interface relax. The matrix holds stretching, shear, bending and torsion of the
contact. Pairs related by the helical symmetry share one measurement (rotated about the axis).

The assembly is a linear network, so bending, twisting and stretching of a finite filament follow
from one sparse solve with the protocol of `solve/loads.py` (clamped bottom ring, rigid top ring
with one prescribed coordinate, the others relaxed). It needs no lattice and no shell, so it
applies to filaments a few subunits wide and to rods, where `tubes.py` has no meaning.

Units: Angstrom and unit ENM springs (k_unit = 1). EA is in k_unit * A, EI and GJ in k_unit * A^3;
`to_si` converts with a spring constant k_unit in N/m. The spring constant is the open input of
the field (as the wall modulus E is for the shell model): ratios such as EI / (EA r^2) and GJ / EI
need no input.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .capsid.enm import enm_hessian
from .capsid.helical import fit_axis

KB_T_298 = 1.380649e-23 * 298.0


def _cross_basis(r: np.ndarray, k: int) -> np.ndarray:
    """(e_k x r) for every row of r."""
    e = np.zeros(3)
    e[k] = 1.0
    return np.cross(e, r)


def pair_stiffness_rb(A: np.ndarray, B: np.ndarray, cutoff: float = 8.0, anchor: float = 12.0,
                      ridge: float = 1e-6, min_anchor: int = 6):
    """12 x 12 stiffness of two subunits for the rigid-body coordinates (t_A, theta_A, t_B, theta_B)
    (translation of the centroid, small rotation about it), from the atomic elastic network.

    The anchored atoms (those farther than `anchor` from the partner, at least `min_anchor` per
    chain) follow the rigid motion of their body; the others relax. The matrix is symmetric,
    positive semi-definite and annihilates the six rigid motions of the pair. Zero if no spring
    joins the chains. Returns (K12, n_contacts)."""
    X = np.concatenate([A, B])
    n, na = len(X), len(A)
    H, pairs = enm_hessian(X, cutoff)
    n_contacts = int(np.sum((pairs[:, 0] < na) != (pairs[:, 1] < na)))
    if n_contacts == 0:
        return np.zeros((12, 12)), 0
    dA = cKDTree(B).query(A)[0]
    dB = cKDTree(A).query(B)[0]

    def anchors(d):
        idx = np.where(d > anchor)[0]
        k = min(min_anchor, len(d))
        return idx if len(idx) >= k else np.argsort(-d)[:k]

    ancA, ancB = anchors(dA), anchors(dB) + na
    cA, cB = A.mean(axis=0), B.mean(axis=0)
    P = np.concatenate([ancA, ancB])
    isP = np.zeros(n, bool)
    isP[P] = True
    F = np.where(~isP)[0]
    U = np.zeros((3 * n, 12))
    for off, anc, c in ((0, ancA, cA), (6, ancB, cB)):
        r = X[anc] - c
        for k in range(3):
            U[3 * anc + k, off + k] = 1.0
            cb = _cross_basis(r, k)
            for a in range(3):
                U[3 * anc + a, off + 3 + k] = cb[:, a]
    dofP = (3 * P[:, None] + np.arange(3)).ravel()
    dofF = (3 * F[:, None] + np.arange(3)).ravel()
    if len(F):
        HFF = H[dofF][:, dofF].tocsc()
        lu = splu(HFF + ridge * H.diagonal().mean() * identity(len(dofF), format="csc"))
        rhs = -(H[dofF][:, dofP] @ U[dofP])
        U[dofF] = np.column_stack([lu.solve(rhs[:, k]) for k in range(12)])
    K = U.T @ (H @ U)
    return 0.5 * (K + K.T), n_contacts


def contact_pairs(chains, cutoff: float = 8.0, min_contacts: int = 10):
    """Pairs (i, j, n) of chains joined by at least `min_contacts` CA pairs within `cutoff`."""
    allca = np.concatenate(chains)
    lab = np.concatenate([np.full(len(c), i) for i, c in enumerate(chains)])
    pr = cKDTree(allca).query_pairs(cutoff, output_type="ndarray")
    li, lj = lab[pr[:, 0]], lab[pr[:, 1]]
    m = li != lj
    key = np.minimum(li[m], lj[m]) * len(chains) + np.maximum(li[m], lj[m])
    u, cnt = np.unique(key, return_counts=True)
    n = len(chains)
    return [(int(k) // n, int(k) % n, int(c)) for k, c in zip(u, cnt, strict=True)
            if c >= min_contacts]


def _skew(r: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class RigidNetwork:
    cent: np.ndarray  # (N, 3) centroids in the axis frame (axis = z through the origin)
    radius: float
    pairs: list  # (i, j, n_contacts) with j above i (canonical orientation)
    K12: list  # 12 x 12 matrices, aligned with pairs
    classes: int  # distinct symmetry classes measured
    notes: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.cent)

    def stiffness_matrix(self):
        """Sparse 6N x 6N stiffness of the assembled network."""
        rows, cols, vals = [], [], []
        for (i, j, _), K in zip(self.pairs, self.K12, strict=True):
            idx = np.concatenate([6 * i + np.arange(6), 6 * j + np.arange(6)])
            rows.append(np.repeat(idx, 12))
            cols.append(np.tile(idx, 12))
            vals.append(K.ravel())
        N6 = 6 * self.n
        return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(N6, N6)).tocsr()


def rigid_network(chains, min_contacts: int = 10, cutoff: float = 8.0, anchor: float = 12.0,
                  tol: float = 1.0, symmetric: bool = True, axis=None) -> RigidNetwork:
    """Contact network of the chains of a helical or rod-like assembly.

    The axis is fitted to the centroids (or given as (point, direction)), chains are moved to the
    axis frame, and every pair in contact gets its 12 x 12 stiffness. With `symmetric`, pairs with
    the same axial separation and arc separation (within `tol` Angstrom), which the helical symmetry
    makes equivalent, are measured once and the matrix is rotated about the axis for the others."""
    cent0 = np.array([c.mean(axis=0) for c in chains])
    point, w = fit_axis(cent0) if axis is None else (np.asarray(axis[0], float),
                                                    np.asarray(axis[1], float))
    w = w / np.linalg.norm(w)
    e1 = np.cross(w, [1.0, 0, 0] if abs(w[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    Q = np.stack([e1, np.cross(w, e1), w])  # lab -> axis frame (rows)
    ch = [(c - point) @ Q.T for c in chains]
    cent = np.array([c.mean(axis=0) for c in ch])
    radius = float(np.mean(np.hypot(cent[:, 0], cent[:, 1])))
    theta = np.arctan2(cent[:, 1], cent[:, 0])
    raw = contact_pairs(ch, cutoff, min_contacts)
    if not raw:
        raise ValueError(f"no two subunits share at least {min_contacts} contacts within "
                         f"{cutoff:g} A: the assembly is not a connected network")
    pairs, K12, reps = [], [], {}
    for i, j, nc in raw:
        if cent[j, 2] < cent[i, 2] - 1e-9 or (abs(cent[j, 2] - cent[i, 2]) < 1e-9
                                              and np.sin(theta[j] - theta[i]) < 0):
            i, j = j, i
        dz = cent[j, 2] - cent[i, 2]
        arc = radius * ((theta[j] - theta[i] + np.pi) % (2 * np.pi) - np.pi)
        key = (round(dz / tol), round(arc / tol)) if symmetric else (i, j)
        if key not in reps:
            K, _ = pair_stiffness_rb(ch[i], ch[j], cutoff, anchor)
            reps[key] = (K, theta[i])
            Kij = K
        else:
            K, th0 = reps[key]
            R = _rot_z(theta[i] - th0)
            Rb = np.kron(np.eye(4), R)
            Kij = Rb @ K @ Rb.T
        pairs.append((i, j, nc))
        K12.append(Kij)
    return RigidNetwork(cent, radius, pairs, K12, len(reps))


def affine_axial_stiffness(net: RigidNetwork) -> float:
    """EA of the network if every body followed a uniform axial strain (no relaxation): the energy
    of all pairs under u_z = eps z, divided by the length. It is an upper bound of EA (Voigt), exact
    for a bar of springs, and the denominator of `RigidRigidities.connectivity`."""
    z = net.cent[:, 2]
    tot = 0.0
    for (i, j, _), K in zip(net.pairs, net.K12, strict=True):
        q = np.zeros(12)
        q[2], q[8] = z[i], z[j]
        tot += q @ K @ q
    return float(tot / (z.max() - z.min()))


@dataclass
class RigidRigidities:
    EA: float  # k_unit * A
    EI: float  # k_unit * A^3
    GJ: float
    L_free: float  # A
    n_free: int
    n_ring: int
    radius: float
    results: dict = field(default_factory=dict)  # full stiffness slopes
    connectivity: float = float("nan")  # EA over its affine (Voigt) upper bound, in (0, 1]

    def to_si(self, k_unit_N_per_m: float) -> dict:
        """EA in N, EI and GJ in N m^2, persistence length in um, for a unit-spring constant."""
        a = 1e-10
        EA = self.EA * k_unit_N_per_m * a
        EI = self.EI * k_unit_N_per_m * a**3
        GJ = self.GJ * k_unit_N_per_m * a**3
        return dict(EA_N=EA, EI_Nm2=EI, GJ_Nm2=GJ, persistence_um=EI / KB_T_298 * 1e6)

    @property
    def EI_over_EAr2(self) -> float:
        """Bending rigidity relative to a solid ring of the same axial stiffness (1/2 for a thin
        ring of radius r, whose EI = EA r^2 / 2)."""
        return self.EI / (self.EA * self.radius**2)

    @property
    def GJ_over_EI(self) -> float:
        return self.GJ / self.EI


def _reduced_system(net: RigidNetwork, ring_frac: float):
    """Bottom ring clamped, top ring a rigid body: the map T from y = [q_free, p_top] (6 n_free + 6
    coordinates) to all body coordinates, and the reduced stiffness M = T^T K T."""
    z = net.cent[:, 2]
    width = ring_frac * (z.max() - z.min())
    bot = np.where(z <= z.min() + width)[0]
    top = np.where(z >= z.max() - width)[0]
    if len(bot) < 1 or len(top) < 1 or set(bot) & set(top):
        raise ValueError("assembly too short to clamp two rings")
    N = net.n
    free = np.setdiff1d(np.arange(N), np.concatenate([bot, top]))
    c_top = net.cent[top].mean(axis=0)
    # map y = [q_free (6 n_free), p_top (6)] -> q (6N); bottom bodies fixed at zero
    rows, cols, vals = [], [], []
    for k, b in enumerate(free):
        for a in range(6):
            rows.append(6 * b + a)
            cols.append(6 * k + a)
            vals.append(1.0)
    base = 6 * len(free)
    for b in top:
        Mb = np.eye(6)  # q_b = (t + omega x r, omega), and omega x r = -[r]_x omega
        Mb[:3, 3:] = -_skew(net.cent[b] - c_top)
        for a_, c_ in zip(*np.nonzero(Mb), strict=True):
            rows.append(6 * b + a_)
            cols.append(base + c_)
            vals.append(Mb[a_, c_])
    T = coo_matrix((vals, (rows, cols)), shape=(6 * N, base + 6)).tocsr()
    M = (T.T @ net.stiffness_matrix() @ T).tocsc()
    return M, T, base, float(z[top].min() - z[bot].max()), free, bot, top


def rigidities(net: RigidNetwork, ring_frac: float = 0.12, ridge: float = 1e-13) -> RigidRigidities:
    """EA, EI, GJ of the assembled network: bottom ring clamped, top ring a rigid body with one
    coordinate prescribed and the other five relaxed (a pure force, moment or torque, as in
    `solve/loads.py`). Rings are the bodies within `ring_frac` of the length from either end.

    ridge: relative diagonal regularisation of the reduced system. Real contact networks have very
    soft modes (smallest eigenvalue about 1e-12 of the mean), so it must be below them: with 1e-9
    the bending rigidity of a flagellar filament changed by a factor 4 with length; the values are
    constant for ridge <= 1e-12."""
    M, T, base, L_free, free, bot, top = _reduced_system(net, ring_frac)
    out = {}
    nfree = base
    names = {2: "EA", 3: "EI", 5: "GJ"}  # tz, wx, wz of the top ring
    for comp, name in names.items():
        s = nfree + comp
        u = np.array([i for i in range(nfree + 6) if i != s])
        Muu = M[u][:, u]
        Mus = M[u][:, [s]].toarray().ravel()
        Mss = M[s, s]
        scale = M.diagonal().mean()
        lu = splu((Muu + ridge * scale * identity(len(u), format="csc")).tocsc())
        y = lu.solve(-Mus)
        k = float(Mss + Mus @ y)
        out[name] = k * L_free
    aff = affine_axial_stiffness(net)
    return RigidRigidities(EA=out["EA"], EI=out["EI"], GJ=out["GJ"], L_free=L_free,
                           n_free=len(free), n_ring=len(bot) + len(top), radius=net.radius,
                           results=out, connectivity=out["EA"] / aff if aff > 0 else 0.0)


@dataclass
class ContactLoads:
    load: str  # "EA" (pull), "EI" (bend), "GJ" (twist)
    force: np.ndarray  # translational force carried by each pair (per unit prescribed coordinate)
    interior: np.ndarray  # pairs with both bodies free (away from the clamped rings)
    peak_over_mean: float  # largest interior pair force over the mean of the interior pairs
    weakest: tuple  # (i, j) of the most loaded interior pair


def contact_loads(net: RigidNetwork, load: str = "EA", ring_frac: float = 0.12,
                  ridge: float = 1e-13) -> ContactLoads:
    """Force carried by every contact under a pure pull ("EA"), bend ("EI") or twist ("GJ") of the
    top ring, from the same linear solve as `rigidities`. The force scale is arbitrary (one unit of
    the prescribed coordinate); `peak_over_mean` and the ranking of the pairs are not: the pair
    with the largest value is where a contact fails first, and the ratio says how unevenly the
    load is shared. First step to strength: it needs a rupture force per contact, which is not
    given here."""
    comp = {"EA": 2, "EI": 3, "GJ": 5}[load]
    M, T, base, _, free, bot, top = _reduced_system(net, ring_frac)
    s = base + comp
    u = np.array([i for i in range(base + 6) if i != s])
    scale = M.diagonal().mean()
    lu = splu((M[u][:, u] + ridge * scale * identity(len(u), format="csc")).tocsc())
    y = np.zeros(base + 6)
    y[s] = 1.0
    y[u] = lu.solve(-M[u][:, [s]].toarray().ravel())
    q = T @ y
    force = np.empty(len(net.pairs))
    for k, ((i, j, _), K) in enumerate(zip(net.pairs, net.K12, strict=True)):
        qq = np.concatenate([q[6 * i:6 * i + 6], q[6 * j:6 * j + 6]])
        force[k] = np.linalg.norm((K @ qq)[:3])
    fixed = set(bot) | set(top)
    interior = np.array([i not in fixed and j not in fixed for i, j, _ in net.pairs])
    f = force[interior]
    peak = float(f.max() / f.mean()) if len(f) and f.mean() > 0 else float("nan")
    weakest = net.pairs[int(np.flatnonzero(interior)[np.argmax(f)])][:2] if len(f) else (-1, -1)
    return ContactLoads(load, force, interior, peak, weakest)


# A step of the failure sequence counts only while the most loaded free contact still carries at
# least this fraction of the force per unit load it carried at the start.
LOAD_PATH_FLOOR = 0.01


@dataclass
class RuptureSequence:
    load: str
    removed: list  # pairs (i, j) in the order they fail
    load_at_failure: np.ndarray  # load of the whole filament at each failure, units of f_c
    strength: float  # largest load reached, in units of the rupture force f_c of a contact
    first_failure_load: float
    steps: int
    stopped: str  # why the sequence ended


def rupture_sequence(net: RigidNetwork, load: str = "EA", weights=None, ring_frac: float = 0.12,
                     ridge: float = 1e-13, max_steps: int = 300,
                     residual: float = 0.05) -> RuptureSequence:
    """Quasi-static progressive failure: contacts are linear until the translational force in one
    reaches its rupture force, then vanish. At each step the most loaded interior contact (force
    over its rupture force) is removed and the network re-solved, until the stiffness of the
    prescribed coordinate falls below `residual` (5 %) of its intact value (past that the loads
    are those of a nearly floppy network and the ratio of two vanishing numbers is noise) or
    `max_steps` is reached.

    load: "EA" pull (the load is the force, in units of the rupture force f_c), "EI" bend (moment,
    f_c x length) or "GJ" twist (torque). weights: rupture force of each pair relative to f_c
    (default 1, equal contacts; a natural alternative is the number of CA contacts of the pair).
    The strength is the largest load along the sequence, the usual weakest-link-with-redistribution
    bound for displacement control; no thermal activation, no rate, no contact reformation: it
    needs one number, f_c, per contact type, that the model cannot supply."""
    comp = {"EA": 2, "EI": 3, "GJ": 5}[load]
    M0, T, base, L_free, free, bot, top = _reduced_system(net, ring_frac)
    s = base + comp
    u = np.array([i for i in range(base + 6) if i != s])
    npairs = len(net.pairs)
    w = np.ones(npairs) if weights is None else np.asarray(weights, float)
    fixed = set(bot) | set(top)
    alive = np.array([i not in fixed and j not in fixed for i, j, _ in net.pairs])
    blocks = []
    for (i, j, _), K in zip(net.pairs, net.K12, strict=True):
        idx = np.concatenate([6 * i + np.arange(6), 6 * j + np.arange(6)])
        blocks.append(coo_matrix((K.ravel(), (np.repeat(idx, 12), np.tile(idx, 12))),
                                 shape=(6 * net.n, 6 * net.n)).tocsr())
    Kmat = net.stiffness_matrix()
    removed, loads = [], []
    k0, rel0, stopped = None, None, "max_steps"
    for _ in range(max_steps):
        M = (T.T @ Kmat @ T).tocsc()
        lu = splu((M[u][:, u] + ridge * M.diagonal().mean()
                   * identity(len(u), format="csc")).tocsc())
        y = np.zeros(base + 6)
        y[s] = 1.0
        y[u] = lu.solve(-M[u][:, [s]].toarray().ravel())
        k = float(M[s, s] + M[u][:, [s]].toarray().ravel() @ y[u])
        if k0 is None:
            k0 = k
        if k <= residual * k0:
            stopped = "stiffness gone"
            break
        q = T @ y
        force = np.zeros(npairs)
        for kk in np.flatnonzero(alive):
            i, j, _ = net.pairs[kk]
            qq = np.concatenate([q[6 * i:6 * i + 6], q[6 * j:6 * j + 6]])
            force[kk] = np.linalg.norm((net.K12[kk] @ qq)[:3]) / w[kk]
        if not alive.any() or force.max() <= 0:
            stopped = "no loaded contact"
            break
        kk = int(np.argmax(force))
        rel = force[kk] / k  # force in the most loaded free contact per unit of load
        if rel0 is None:
            rel0 = rel
        if rel < LOAD_PATH_FLOOR * rel0:
            # the free contacts no longer carry the load: what is left runs through the clamped
            # rings, which cannot fail here, and k / force is a ratio of vanishing numbers
            stopped = "load carried by the clamped rings"
            break
        loads.append(k / force[kk])  # load that brings the most loaded contact to f_c
        removed.append(net.pairs[kk][:2])
        alive[kk] = False
        Kmat = Kmat - blocks[kk]
    loads = np.array(loads)
    return RuptureSequence(load, removed, loads, float(loads.max()) if len(loads) else 0.0,
                           float(loads[0]) if len(loads) else 0.0, len(removed), stopped)

