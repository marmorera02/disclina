"""Helical assemblies from structure to mechanics: PDB entry -> subunit lattice -> tube rigidities.

    from disclina.helix import analyse_helical, predict_helical

    a = analyse_helical("6XXX")       # lattice, (n, m), radius, wall thickness, contacts
    r = predict_helical("6XXX")       # adds EA, EI, GJ, persistence length of the rolled lattice

Steps:
1. Chains of the major polymer entity (the one with most chains); subunit position = centroid of
   its C-alpha atoms. A model with fewer than MIN_CHAINS chains is expanded with the deposited
   helical parameters (rise, twist, axial symmetry) of its EMDB entry, about the z axis.
2. Cylinder axis fitted to the centroids, unrolled, 2D lattice and its reduced basis recovered.
3. Radius r = subunit centroid radius, wall thickness h = 10-90 % radial spread of the C-alpha
   atoms about the axis (the E0 estimator of the capsid pipeline; it counts protruding domains as
   wall and is a first approximation).
4. The (possibly oblique) lattice is rolled with `tube.roll(basis=...)` and loaded with
   `tubes.tube_response`, as a single-protein triangular network.

Everything is geometry from the structure plus one prior, the wall modulus E (the stiffness is the
open input of the field). EA, EI and GJ scale linearly with E for a thin tube; give E to get
absolute numbers. No measured stiffness enters the calculation.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field

import gemmi
import numpy as np

from .capsid.enm import pair_stiffness
from .capsid.helical import (
    HelicalLattice,
    fit_axis,
    lattice_from_positions,
    oriented_basis,
    unroll,
)
from .capsid.pipeline import _json, fetch

MIN_CHAINS = 8


@dataclass
class HelicalAnalysis:
    source: str
    title: str
    status: str  # "ok" or why not
    n_chains: int = 0
    n_entities: int = 0
    expanded: bool = False
    expansion_note: str = ""
    lattice: HelicalLattice | None = None
    r_nm: float = float("nan")
    h_nm: float = float("nan")
    a1_nm: np.ndarray | None = None  # oriented basis for tube.roll, nm
    a2_nm: np.ndarray | None = None
    n: int | None = None
    m: int | None = None
    mean_contacts: float = float("nan")
    circumference_a: float = float("nan")  # circumference in lattice constants |a1|
    k_bond: np.ndarray | None = None  # pair-ENM stiffness along the 3 bond classes (unit springs)
    bond_contacts: np.ndarray | None = None  # median inter-chain springs per class
    bond_pairs: np.ndarray | None = None  # number of subunit pairs measured per class
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def summary(self) -> str:
        if not self.ok:
            return f"{self.source}: {self.title[:70]}\n  not modelled: {self.status}"
        L = self.lattice
        kind = "hexagonal-like" if L.hex_like else "oblique"
        lines = [
            f"{self.source}: {self.title[:70]}",
            f"  {self.n_chains} subunits{' (expanded by the deposited symmetry)' * self.expanded}"
            f", lattice {kind}: |a1| {np.hypot(*self.a1_nm):.2f} nm, |a2|/|a1| {L.ratio:.2f}, "
            f"angle {L.gamma_deg:.0f} deg",
            f"  chiral vector (n, m) = ({self.n}, {self.m}), radius {self.r_nm:.2f} nm, "
            f"wall {self.h_nm:.2f} nm",
        ]
        return "\n".join(lines)


def _read_chains(path):
    text = gzip.decompress(path.read_bytes()).decode()
    block = gemmi.cif.read_string(text).sole_block()
    title = gemmi.cif.as_string(block.find_value("_struct.title") or "")
    st = gemmi.make_structure_from_block(block)
    st.setup_entities()
    sub2ent = {s: e.name for e in st.entities if e.entity_type.name == "Polymer"
               for s in e.subchains}
    chains = {}
    for ch in st[0]:
        for res in ch:
            ent = sub2ent.get(res.subchain)
            a = res.find_atom("CA", "*")
            if ent is None or a is None:
                continue
            chains.setdefault((ent, ch.name, res.subchain), []).append(a.pos.tolist())
    by_ent: dict = {}
    for (ent, _c, _s), xyz in chains.items():
        by_ent.setdefault(ent, []).append(np.array(xyz))
    if not by_ent:
        return title, None, 0
    ent = max(by_ent, key=lambda e: (len(by_ent[e]), sum(len(c) for c in by_ent[e])))
    return title, by_ent[ent], len(by_ent)


def emdb_helical_parameters(pdb: str):
    """(rise in Angstrom, twist in degrees, axial symmetry order) of the EMDB entry of a PDB id, or
    None. Read from the deposited metadata, which is wrong in a minority of entries."""
    try:
        ids = _json(f"https://data.rcsb.org/rest/v1/core/entry/{pdb}")[
            "rcsb_entry_container_identifiers"].get("emdb_ids") or []
        if not ids:
            return None
        e = _json(f"https://www.ebi.ac.uk/emdb/api/entry/{ids[0]}")

        def find(o):
            if isinstance(o, dict):
                if "helical_parameters" in o:
                    yield o["helical_parameters"]
                for v in o.values():
                    yield from find(v)
            elif isinstance(o, list):
                for v in o:
                    yield from find(v)

        hp = next(find(e), None)
        if not hp:
            return None
        val = lambda x: float(x["valueOf_"] if isinstance(x, dict) else x)  # noqa: E731
        sym = str(hp.get("axial_symmetry", "C1"))
        return val(hp["delta_z"]), val(hp["delta_phi"]), int(sym[1:] or 1)
    except Exception:  # noqa: BLE001
        return None


def expand(chains, rise: float, twist_deg: float, c: int, k_max: int = 15, cap: int = 600):
    """Copies of the chains generated by the helical symmetry about the z axis through the origin:
    rotation k twist + 2 pi j / c and shift k rise, k in -k_max..k_max, j in 0..c-1."""
    ks = range(-k_max, k_max + 1)
    out = []
    for k in ks:
        for j in range(c):
            th = np.radians(k * twist_deg) + 2 * np.pi * j / c
            R = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0],
                          [0.0, 0.0, 1.0]])
            for ca in chains:
                out.append(ca @ R.T + np.array([0.0, 0.0, k * rise]))
    if len(out) > cap:  # keep the copies nearest the middle
        out = sorted(out, key=lambda a: abs(a[:, 2].mean()))[:cap]
    return out


def bond_stiffness(chains, cent, x, z, circ, basis, max_pairs: int = 6):
    """Stiffness of the three lattice bonds (b1, b2, b2 - b1) measured on real subunit pairs.

    For each bond vector, the pairs of chains whose centroids are separated by it (within the
    neighbour tolerance, x wrapped) are found, the 3x3 pair stiffness of their atoms is computed
    (`capsid.enm.pair_stiffness`) and projected on the bond, u.K.u, and the median over up to
    `max_pairs` pairs nearest the middle of the assembly is taken. Returns (k, contacts, pairs)."""
    from .capsid.helical import NEIGHBOUR_TOL

    b1, b2 = basis
    vecs = (b1, b2, b2 - b1)
    tol = NEIGHBOUR_TOL * np.hypot(*b1)
    mid = np.median(z)
    order = np.argsort(np.abs(z - mid))
    k, nc, npairs = [], [], []
    for sv in vecs:
        ks, cs = [], []
        for i in order:
            dx = x - (x[i] + sv[0])
            dx -= circ * np.rint(dx / circ)
            d = np.hypot(dx, z - (z[i] + sv[1]))
            j = int(np.argmin(d))
            if d[j] > tol or j == i:
                continue
            K, n_c = pair_stiffness(chains[i], chains[j])
            u = cent[j] - cent[i]
            u = u / np.linalg.norm(u)
            ks.append(float(u @ K @ u))
            cs.append(n_c)
            if len(ks) >= max_pairs:
                break
        k.append(float(np.median(ks)) if ks else 0.0)
        nc.append(float(np.median(cs)) if cs else 0.0)
        npairs.append(len(ks))
    return np.array(k), np.array(nc), np.array(npairs)


@dataclass
class Assembly:
    pdb: str
    title: str
    chains: list | None  # CA arrays of the major entity (copies included when expanded)
    n_entities: int
    n_deposited: int
    expanded: bool = False
    note: str = ""
    error: str = ""


def load_assembly(source: str, expand_small: bool = True, k_max: int | None = None,
                  min_length_a: float = 0.0) -> Assembly:
    """Chains of the major entity of a PDB entry; models with fewer than MIN_CHAINS chains are
    expanded by the EMDB helical parameters about the z axis. k_max (default 15) is the number of
    helical steps each side; min_length_a lengthens it so the assembly spans at least that many
    Angstrom."""
    pdb = source.upper()
    title, chains, nent = _read_chains(fetch(pdb))
    asm = Assembly(pdb, title, chains, nent, 0 if chains is None else len(chains))
    if chains is None:
        asm.error = "no polymer chains"
        return asm
    if len(chains) < MIN_CHAINS:
        hp = emdb_helical_parameters(pdb) if expand_small else None
        if hp is None:
            asm.error = (f"only {len(chains)} chains and no helical parameters to expand them "
                         f"(an EMDB entry with rise and twist is needed)")
            return asm
        rise, twist, c = hp
        k = 15 if k_max is None else k_max
        if min_length_a > 0 and abs(rise) > 1e-6:
            k = max(k, int(np.ceil(min_length_a / (2 * abs(rise)))))
        asm.chains = expand(chains, rise, twist, c, k_max=k, cap=800)
        asm.expanded = True
        asm.note = f"rise {rise:.2f} A, twist {twist:.2f} deg, C{c}, about the z axis"
    return asm


def analyse_helical(source: str, expand_small: bool = True,
                    bonds: bool = False) -> HelicalAnalysis:
    """Lattice, (n, m), radius and wall of a helical assembly from a PDB id (or a registered local
    file id). With bonds=True also the contact-derived stiffness of the three lattice bonds."""
    asm = load_assembly(source, expand_small)
    a = HelicalAnalysis(source=asm.pdb, title=asm.title, status="", n_entities=asm.n_entities)
    if asm.error:
        a.status = asm.error
        return a
    chains = asm.chains
    a.expanded, a.n_chains, a.expansion_note = asm.expanded, len(chains), asm.note
    cent = np.array([ca.mean(axis=0) for ca in chains])
    if a.expanded:
        point, w = np.zeros(3), np.array([0.0, 0.0, 1.0])
    else:
        point, w = fit_axis(cent)
    x, z, r = unroll(cent, point, w)
    L = lattice_from_positions(x, z, 2 * np.pi * r)
    a.lattice = L
    if not L.ok:
        a.status = L.status
        return a
    ob = oriented_basis(L)
    if ob is None:
        a.status = "the circumference is not an integer combination of the lattice vectors"
        return a
    b1, b2, a.n, a.m = ob
    a.a1_nm, a.a2_nm = b1 / 10.0, b2 / 10.0
    a.r_nm = r / 10.0
    a.circumference_a = float(np.hypot(*(a.n * b1 + a.m * b2)) / np.hypot(*b1))
    allca = np.concatenate(chains)
    d = allca - point
    d -= np.outer(d @ w, w)
    rr = np.linalg.norm(d, axis=1)
    a.h_nm = float(np.percentile(rr, 90) - np.percentile(rr, 10)) / 10.0
    a.status = "ok"
    if bonds:
        a.k_bond, a.bond_contacts, a.bond_pairs = bond_stiffness(
            chains, cent, x, z, 2 * np.pi * r, (b1, b2))
    return a


def predict_helical(source: str, E_GPa: float = 1.0, length_nm: float | None = None,
                    buckling: bool = False, progress=None, structure_stiffness: bool = False):
    """Tube rigidities of the helical assembly: (HelicalAnalysis, TubeResponse or None).

    The contact-derived stiffness of the three lattice bonds is always measured and reported
    (`HelicalAnalysis.k_bond`). By default the mechanics uses equal bonds (the ideal lattice of the
    measured geometry). structure_stiffness=True gives the bonds the measured relative stiffnesses
    (mean 1, floor 0.02): experimental, because real subunits touch along one or two lattice
    directions only, and a central-force triangular network with an unloaded direction is a
    mechanism (the result then carries a warning, and a negative stiffness means unstable). The
    absolute scale comes from E_GPa either way."""
    from .geometry.tube import MIN_CIRCUMFERENCE
    from .tubes import tube_response

    a = analyse_helical(source, bonds=True)
    if not a.ok:
        return a, None
    if a.circumference_a < MIN_CIRCUMFERENCE:
        a.status = (f"circumference {a.circumference_a:.1f} lattice constants: a rod, not a shell "
                    f"(the tube model needs at least {MIN_CIRCUMFERENCE})")
        return a, None
    circ = 2 * np.pi * a.r_nm
    a_nm = float(np.hypot(*a.a1_nm))
    length = length_nm or min(max(6.0 * circ, 12.0 * a_nm), 40.0 * a_nm)
    k_class = None
    if structure_stiffness and a.k_bond is not None and a.k_bond.max() > 0:
        k_class = np.maximum(a.k_bond / a.k_bond.mean(), 0.02)
    r = tube_response(
        "triangular", a.n, a.m, length_nm=length, h_nm=a.h_nm, E_GPa=E_GPa,
        basis_nm=(a.a1_nm, a.a2_nm), buckling=buckling, progress=progress, k_class=k_class,
    )
    return a, r


def helical_parameters_from_lattice(L: HelicalLattice):
    """(rise in A, twist in degrees, c) of the screw symmetry of a recovered subunit lattice: a
    lattice vector g1 with det(g1, C / c) = +-1, c = gcd(n, m), so that g1 and C / c generate the
    whole lattice. Measured from the coordinates alone. None if the lattice is not commensurate."""
    from math import gcd

    if not (L.ok and L.commensurate):
        return None
    n, m = int(round(L.n_real)), int(round(L.m_real))
    c = gcd(abs(n), abs(m))
    if c == 0:
        return None
    for p in range(-80, 81):
        for q in range(-80, 81):
            if abs(n * q - m * p) == c:
                g1 = p * L.a1 + q * L.a2
                r = L.circumference / (2 * np.pi)
                if g1[1] < 0:  # same operator seen from the other end: keep the rise positive
                    g1 = -g1
                return float(g1[1]), float(np.degrees(g1[0] / r)), c
    return None


# Extension is accepted only if the screw reproduces every deposited chain to within this fraction
# of the median nearest-neighbour centroid distance (screws that describe the filament miss by 0 to
# 0.12; curved or wrongly generated ones by 0.3 to 2), and generates no two subunits closer than
# OVERLAP of the closest deposited pair.
EXTEND_TOL = 0.15
OVERLAP = 0.8


def _screw_points(au):
    """Three points that fix the position and orientation of a chain (centroid, first, last CA)."""
    return np.stack([au.mean(axis=0), au[0], au[-1]])


def _generated(pts, rise, twist_deg, c, K):
    """(G, 3, 3) points of the copies of `pts` for steps -K..K and the c-fold rotations."""
    out = []
    for k in range(-K, K + 1):
        for j in range(c):
            th = np.radians(k * twist_deg) + 2 * np.pi * j / c
            R = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0],
                          [0.0, 0.0, 1.0]])
            out.append(pts @ R.T + np.array([0.0, 0.0, k * rise]))
    return np.array(out)


def _screw_cost(pts, dep, dmin, rise, twist_deg, c, K):
    """Sum of squared misses of the deposited chains against the generated copies; infinite if the
    screw packs two subunits closer than OVERLAP of the closest deposited pair."""
    from scipy.spatial import cKDTree

    gen = _generated(pts, rise, twist_deg, c, K)
    cen = gen[:, 0]
    if len(cen) > 1 and cKDTree(cen).query(cen, k=2)[0][:, 1].min() < OVERLAP * dmin:
        return np.inf, None
    d2 = ((dep[:, None] - gen[None]) ** 2).sum(-1).mean(-1)
    miss = d2.min(axis=1)
    return float(miss.sum()), miss


def refine_screw(ch, guess=None, c: int = 1):
    """Screw (rise, twist in degrees) that reproduces the deposited chains `ch` (axis frame) from
    the one nearest the middle, refined by least squares from the lattice guess and from the step to
    each of the six nearest chains. The lattice of a short assembly admits several generating
    screws, and a wrong one (a 7 A rise for actin, copies overlapping) fits the lattice and not the
    chains; this checks the chains. Returns (rise, twist, max miss in A, median nearest-neighbour
    distance) or None when no screw reproduces them."""
    from scipy.optimize import minimize

    cen = np.array([x.mean(axis=0) for x in ch])
    nn = np.linalg.norm(cen[:, None] - cen[None], axis=2) + np.eye(len(ch)) * 1e9
    dmin, dmed = float(nn.min()), float(np.median(nn.min(axis=1)))
    a = int(np.argmin(np.abs(cen[:, 2] - np.median(cen[:, 2]))))
    pts = _screw_points(ch[a])
    dep = np.array([_screw_points(x) for x in ch])
    K = max(len(ch), 3)
    # fit on at most 30 chains (the 15 nearest the asymmetric unit and 15 spread over the rest),
    # then verify against all of them
    if len(ch) > 30:
        near = list(np.argsort(nn[a])[:15])
        rest = [i for i in np.argsort(cen[:, 2]) if i not in near]
        sub = near + [rest[i] for i in np.linspace(0, len(rest) - 1, 15).astype(int)]
        dep_fit = dep[sub]
    else:
        dep_fit = dep
    th = np.arctan2(cen[:, 1], cen[:, 0])
    starts = [] if guess is None else [tuple(guess)]
    for j in np.argsort(nn[a])[:6]:
        dth = np.degrees((th[j] - th[a] + np.pi) % (2 * np.pi) - np.pi)
        starts.append((cen[j, 2] - cen[a, 2], dth))
    best = None
    for r0, t0 in starts:
        if abs(r0) < 1e-6 and abs(t0) < 1e-6:
            continue
        res = minimize(lambda q: min(_screw_cost(pts, dep_fit, dmin, q[0], q[1], c, K)[0], 1e12),
                       [r0, t0], method="Nelder-Mead",
                       options=dict(xatol=1e-3, fatol=1e-6, maxiter=500))
        if res.fun < 1e11 and (best is None or res.fun < best[0]):
            best = (res.fun, res.x)
    if best is None:
        return None
    rise, twist = float(best[1][0]), float(best[1][1])
    miss = _screw_cost(pts, dep, dmin, rise, twist, c, K)[1]
    if miss is None:
        return None
    return rise, twist, float(np.sqrt(miss.max())), dmed


def extend_assembly(chains, min_length_a: float, cap: int = 800):
    """Lengthen a deposited helical assembly by its own screw symmetry (measured from the
    coordinates, not read from metadata): the chain nearest the middle is the asymmetric unit and
    is repeated by (rise, twist, c) about the fitted axis. The screw is the lattice's, refined so
    that it reproduces the deposited chains (`refine_screw`); if it cannot (a curved segment, a
    wrongly generated lattice) nothing is extended. Returns (chains, note), the chains in the
    axis frame (axis = z through the origin), or (None, reason)."""
    cent = np.array([c.mean(axis=0) for c in chains])
    point, w = fit_axis(cent)
    e1 = np.cross(w, [1.0, 0, 0] if abs(w[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    Q = np.stack([e1, np.cross(w, e1), w])
    ch = [(c - point) @ Q.T for c in chains]
    cz = np.array([c.mean(axis=0)[2] for c in ch])
    x, z, r = unroll(cent, point, w)
    L = lattice_from_positions(x, z, 2 * np.pi * r)
    par = helical_parameters_from_lattice(L)
    if par is None:
        return None, "no commensurate lattice: the assembly cannot be extended"
    rise, twist, c = par
    fit = refine_screw(ch, (rise, twist), c)
    if fit is None:
        return None, ("no screw reproduces the deposited chains without overlap: the assembly "
                      "cannot be extended")
    rise, twist, miss, dmed = fit
    if miss > EXTEND_TOL * dmed:
        return None, (f"the screw misses a deposited chain by {miss:.1f} A ({miss / dmed:.2f} of "
                      f"the subunit spacing; limit {EXTEND_TOL}): a curved or non-helical segment "
                      f"cannot be extended")
    au = ch[int(np.argmin(np.abs(cz - np.median(cz))))]
    k = int(np.ceil(min_length_a / (2 * max(abs(rise), 1e-3))))
    k = min(k, max(1, cap // max(c, 1) // 2))
    out = expand([au], rise, twist, c, k_max=k, cap=cap)
    return out, (f"extended by the measured screw (rise {rise:.2f} A, twist {twist:.2f} deg, "
                 f"C{c}; reproduces the deposited chains to {miss:.1f} A)")


def unit_spring(cutoff: float):
    """Calibrated unit-spring constant of the CA network for a contact cutoff, from refdata
    (computed_here: fitted to the B-factors of X-ray structures, notebooks/enm_scale.py): returns
    (k, k_low, k_high) in N/m, the median and the interquartile band, log-interpolated between the
    tabulated cutoffs 7, 8 and 10 A; None outside 7 to 10 A, where no calibration exists. The
    spring depends steeply on the cutoff, so it is only valid with the cutoff it was fitted for."""
    from .refdata import load

    cons = load().constants
    pts = sorted((c["cutoff_A"], c) for k, c in cons.items() if k.startswith("enm_unit_spring_"))
    if not pts or not pts[0][0] - 1e-9 <= cutoff <= pts[-1][0] + 1e-9:
        return None
    conv = 4184.0 / 6.02214076e23 / 1e-20
    cs = np.array([p[0] for p in pts])

    def at(values):  # log-interpolation in the cutoff
        return float(np.exp(np.interp(cutoff, cs, np.log(values))))

    med = at([p[1]["kcal_per_mol_per_A2"] for p in pts])
    lo = at([p[1]["iqr_kcal_per_mol_per_A2"][0] for p in pts])
    hi = at([p[1]["iqr_kcal_per_mol_per_A2"][1] for p in pts])
    return med * conv, lo * conv, hi * conv


# Axial stiffness over its affine bound below which a network is flagged: well-connected filaments
# and tubes give 0.58 to 0.90, networks cut apart by a 6 A cutoff 0.003 to 0.35.
WEAK_CONNECTIVITY = 0.5


def weak_reason(contacts_per_body: float) -> str:
    """Likely cause of a weakly connected contact network, from the contacts per subunit (about
    half of the flagged entries in a survey of helical structures had under 1.2, a quarter 1.2 to
    2.3)."""
    if contacts_per_body < 1.2:
        return ("About one contact per subunit: a single string of subunits (one protofilament "
                "or a ribbon); lateral contacts under 10 CA pairs are ignored, min_contacts=3 may "
                "connect it.")
    if contacts_per_body < 2.3:
        return ("About two contacts per subunit: strands, or rings stacked with weak links; the "
                "axial load path runs through the weak links.")
    return ("Many contacts but soft axially: typical of a segment of a curved or non-helical "
            "model, extended by a screw it does not have.")


@dataclass
class RigidResponse:
    pdb: str
    title: str
    n_bodies: int
    n_pairs: int
    classes: int
    radius_nm: float
    length_nm: float
    expanded: bool
    EA: float  # k_unit * A
    EI: float  # k_unit * A^3
    GJ: float
    ratios: dict
    si: dict | None = None
    k_unit_N_per_m: float | None = None
    notes: list = field(default_factory=list)
    connectivity: float = float("nan")
    load_sharing: dict = field(default_factory=dict)  # peak / mean contact force per load
    strength_fc: dict = field(default_factory=dict)  # load at which the filament fails, per f_c
    si_band: dict | None = None  # same quantities at the low and high spring of the band
    k_source: str = ""

    def summary(self) -> str:
        L = [f"{self.pdb}: {self.title[:70]}",
             f"  rigid-body contact network: {self.n_bodies} subunits"
             f"{' (expanded by the deposited symmetry)' * self.expanded}, {self.n_pairs} contacts "
             f"in {self.classes} symmetry classes, radius {self.radius_nm:.2f} nm, "
             f"length {self.length_nm:.0f} nm",
             f"  EA {self.EA:.4g}  EI {self.EI:.4g}  GJ {self.GJ:.4g}   (unit springs, A units)",
             f"  EI / (EA r^2) = {self.ratios['EI_over_EAr2']:.3f} "
             f"(0.25 solid rod, 0.5 thin ring);  GJ / EI = {self.ratios['GJ_over_EI']:.2f}"]
        if self.load_sharing:
            L.append("  most loaded contact over the mean (pull / bend / twist): "
                     + " / ".join(f"{v:.1f}" for v in self.load_sharing.values())
                     + "  (the contact that gives first)")
        if self.strength_fc:
            L.append("  failure load, contacts of equal strength, in units of the rupture force "
                     "f_c of one contact (pull / bend x A / twist x A): "
                     + " / ".join(f"{v:.3g}" for v in self.strength_fc.values())
                     + "  (quasi-static progressive failure)")
        if self.si:
            L.append(f"  with a unit spring of {self.k_unit_N_per_m:.3g} N/m ({self.k_source}): EA "
                     f"{self.si['EA_N'] * 1e9:.3g} nN, EI {self.si['EI_Nm2']:.3g} N m^2, GJ "
                     f"{self.si['GJ_Nm2']:.3g} N m^2, persistence length "
                     f"{self.si['persistence_um']:.3g} um")
            if self.si_band:
                lo, hi = self.si_band["low"], self.si_band["high"]
                L.append(f"  band over the spring's interquartile range: EI {lo['EI_Nm2']:.2g} to "
                         f"{hi['EI_Nm2']:.2g} N m^2, EA {lo['EA_N'] * 1e9:.3g} to "
                         f"{hi['EA_N'] * 1e9:.3g} nN (the ratios do not move)")
        else:
            L.append("  no calibrated unit spring for this cutoff: give --k-unit (N/m) for "
                     "absolute values; the ratios above need none")
        L += [f"  note: {n}" for n in self.notes]
        return "\n".join(L)


def predict_rigid(source: str, k_unit_N_per_m: float | None = None, min_contacts: int = 10,
                  ring_frac: float = 0.12, extend: bool = True,
                  length_a: float | None = None, cutoff: float = 8.0,
                  anchor: float = 12.0, absolute: bool = True,
                  failure: bool = True) -> RigidResponse:
    """Rigidities of a helical assembly from its rigid-body contact network (`rigid.py`): works
    for filaments of any width, including rods, and uses the stiffness of each contact as
    measured on the atoms (stretch, shear, bend, torsion). Needs no lattice."""
    from .rigid import contact_loads, rigid_network, rigidities, rupture_sequence

    first = load_assembly(source)
    if first.error:
        raise ValueError(first.error)
    cents = np.array([c.mean(axis=0) for c in first.chains])
    if len(cents) >= 4:
        pt, w = fit_axis(cents)
        r_guess = unroll(cents, pt, w)[2]
    else:
        r_guess = float(np.mean(np.hypot(cents[:, 0], cents[:, 1])))
    target = length_a or max(16.0 * r_guess, 300.0)
    asm = load_assembly(source, min_length_a=target)
    chains, axis, ext_note = asm.chains, None, ""
    if asm.expanded:
        axis = ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    elif extend:
        ext, ext_note = extend_assembly(asm.chains, target)
        if ext is not None:
            chains, axis, asm.expanded = ext, ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), True
    net = rigid_network(chains, min_contacts=min_contacts, cutoff=cutoff, anchor=anchor, axis=axis)
    rr = rigidities(net, ring_frac=ring_frac)
    band, k_source, k_used = None, "", k_unit_N_per_m
    if k_used is not None:
        k_source = "given"
    elif absolute and (cal := unit_spring(cutoff)) is not None:
        k_used, lo, hi = cal
        k_source = f"B-factor calibration at {cutoff:g} A, refdata computed_here"
        band = dict(low=rr.to_si(lo), high=rr.to_si(hi))
    z = net.cent[:, 2]
    length = float(z.max() - z.min())
    notes = [ext_note] if ext_note.startswith("no") else []
    if rr.L_free < 4 * 2 * net.radius:
        notes.append(f"free length {rr.L_free / 10:.0f} nm is under four diameters: end effects "
                     f"and shear dominate; EI and GJ are lower bounds of the long-filament values")
    if len(net.pairs) < net.n:
        notes.append("fewer contacts than subunits: the network is weakly connected")
    if rr.connectivity < WEAK_CONNECTIVITY:
        notes.append(f"weakly connected network: axial stiffness is {rr.connectivity:.2f} of its "
                     f"affine bound (healthy filaments 0.6 to 0.9); the rigidities and their "
                     f"ratios are unreliable. {weak_reason(len(net.pairs) / net.n)}")
    if any(v <= 0 for v in (rr.EA, rr.EI, rr.GJ)):
        notes.append("a rigidity is zero or negative: the network is a mechanism for that load")
    ratios = dict(EI_over_EAr2=rr.EI_over_EAr2, GJ_over_EI=rr.GJ_over_EI)
    return RigidResponse(
        pdb=asm.pdb, title=asm.title, n_bodies=net.n, n_pairs=len(net.pairs), classes=net.classes,
        radius_nm=net.radius / 10.0, length_nm=length / 10.0, expanded=asm.expanded,
        EA=rr.EA, EI=rr.EI, GJ=rr.GJ, ratios=ratios,
        si=None if k_used is None else rr.to_si(k_used),
        si_band=band, k_source=k_source,
        k_unit_N_per_m=k_used, notes=notes, connectivity=rr.connectivity,
        load_sharing={k: contact_loads(net, k).peak_over_mean for k in ("EA", "EI", "GJ")}
        if failure else {},
        strength_fc={k: rupture_sequence(net, k).strength for k in ("EA", "EI", "GJ")}
        if failure else {})
