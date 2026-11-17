"""General capsid pipeline: any icosahedral PDB entry -> lattice, inputs, shape measurement.

Steps
1. Load the asymmetric unit (mmCIF) and its 60 icosahedral operators. If the operators are
   missing, or do not close a clash-free shell around the stated centre, rebuild them from the
   EMDB map box (centre) and the four standard icosahedral settings, then refine the centre so
   copies pack tightly without overlapping.
2. Major capsid protein = polymer entity with the largest residue count per asymmetric unit.
   T = its number of chains (60 T subunits in hexamers and pentamers, Caspar-Klug and
   trihexagonal lattices alike).
3. Lattice: every (h, k) with h^2 + hk + k^2 = T is tried on the honeycomb (Caspar-Klug) and the
   kagome (trihexagonal) lattice. Major-protein chains are assigned to the nearest hexagon or
   pentagon, other shell proteins to the nearest triangle. The score is the fraction of tiles
   that receive exactly the right number of subunits (6, 5, or 3). The best (lattice, h, k)
   wins; kagome needs at least half its triangles filled with three minor chains.
4. Estimators of (R, h_eff) for gamma: E0 (CA spread), E_A (all inter-chain contacts),
   E_B (floor FWHM), E_C (inter-tile contacts). Faceting zeta of the major protein.
"""

from __future__ import annotations

import gzip
import itertools
import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from ..analysis.observables import _frame_from_axes, faceting
from ..geometry.icosa import PHI, fold, icosahedral_rotations

_ROOT = Path(__file__).resolve().parents[3]
# a source checkout keeps downloaded structures in its own data/ folder; an installed copy uses
# the user's home directory (or DISCLINA_CACHE)
CACHE = Path(os.environ["DISCLINA_CACHE"]) if os.environ.get("DISCLINA_CACHE") else (
    _ROOT / "data" / "structures" if (_ROOT / "pyproject.toml").exists()
    else Path.home() / ".disclina" / "structures")
ALLOWED_T = sorted({h * h + h * k + k * k for h in range(0, 10) for k in range(0, 10)} - {0})


def hk_solutions(T: int) -> list[tuple[int, int]]:
    return [(h, k) for h in range(0, 12) for k in range(0, 12)
            if h * h + h * k + k * k == T and h + k > 0]


def fetch(pdb: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{pdb.upper()}.cif.gz"
    if not p.exists():
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb.upper()}.cif.gz", p)
    return p


def register_local(path) -> str:
    """Make a structure file (mmCIF, optionally gzipped, or PDB format) available to `load` under
    an id of the form FILE-<name>. The file needs the 60 icosahedral assembly operators."""
    p = Path(path)
    ident = "FILE-" + re.sub(r"[^A-Za-z0-9]+", "-", p.name.split(".")[0]).strip("-").upper()
    CACHE.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".pdb", ".ent"):
        st = gemmi.read_structure(str(p))
        st.setup_entities()
        doc = st.make_mmcif_document()
        block = doc.sole_block()
        refs = block.find("_struct_ref.", ["entity_id", "db_code"])
        ref = {r[0]: gemmi.cif.as_string(r[1]) for r in refs}
        if not block.find_value("_struct.title"):
            block.set_pair("_struct.title", gemmi.cif.quote(st.info.get("_struct.title") or p.stem))
        text = doc.as_string()
        # PDB format carries no entity names: give each polymer entity one (the sequence
        # reference name when the file has it)
        nl = chr(10)
        rows = "".join(f"{e.name} polymer {gemmi.cif.quote(ref.get(e.name, 'protein ' + e.name))}"
                       f"{nl}"
                       for e in st.entities if e.entity_type.name == "Polymer")
        text = re.sub(r"loop_\n_entity\.id\n_entity\.type\n(?:[^\n]*\n)*?\n",
                      lambda m: (f"loop_{nl}_entity.id{nl}_entity.type{nl}"
                                 f"_entity.pdbx_description{nl}{rows}{nl}"),
                      text, count=1).encode()
    else:
        text = p.read_bytes()
        if text[:2] == b"\x1f\x8b":
            text = gzip.decompress(text)
    (CACHE / f"{ident}.cif.gz").write_bytes(gzip.compress(text))
    return ident


def _json(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return json.loads(data)


def emdb_center(pdb: str) -> np.ndarray | None:
    try:
        ids = _json(f"https://data.rcsb.org/rest/v1/core/entry/{pdb}")[
            "rcsb_entry_container_identifiers"].get("emdb_ids") or []
        if not ids:
            return None
        m = _json(f"https://www.ebi.ac.uk/emdb/api/entry/{ids[0]}")["map"]
        n = np.array([m["dimensions"][a] for a in ("col", "row", "sec")], float)
        o = np.array([m["origin"][a] for a in ("col", "row", "sec")], float)
        apix = float(m["pixel_spacing"]["x"]["valueOf_"])
        return (o + (n - 1) / 2) * apix
    except Exception:  # noqa: BLE001
        return None


def _rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def standard_settings() -> dict[str, np.ndarray]:
    v = np.array([0.0, 1.0, PHI]) / np.linalg.norm([0.0, 1.0, PHI])
    to_z = _rot(np.cross(v, [0, 0, 1]), np.degrees(np.arccos(v[2])))
    return {"I1": np.eye(3), "I2": _rot([0, 0, 1], 90), "I3": to_z,
            "I4": _rot([0, 0, 1], 90) @ to_z}


def pack_score(xyz, rots, c, nsub=1500, rc=3.0):
    """(fraction of CA within rc of a CA of another copy, number of inter-copy pairs < 8 A).

    Correct assemblies (6CGR, 7VIK) give 0 % at rc = 3 A."""
    sub = xyz[:: max(1, len(xyz) // nsub)]
    allx = np.concatenate([sub @ R.T + (c - R @ c) for R in rots])
    lab = np.repeat(np.arange(len(rots)), len(sub))
    t = cKDTree(allx)
    p3 = t.query_pairs(rc, output_type="ndarray")
    p3 = p3[lab[p3[:, 0]] != lab[p3[:, 1]]]
    p8 = t.query_pairs(8.0, output_type="ndarray")
    n8 = int((lab[p8[:, 0]] != lab[p8[:, 1]]).sum())
    return len(np.unique(p3.ravel())) / len(allx), n8


def refine_center(xyz, rots, c0, span=24.0):
    """Maximise inter-copy contacts subject to (almost) no clashes, coarse to fine."""
    best_c, best = np.asarray(c0, float), None
    for step, rng in ((6.0, span), (2.0, 6.0), (0.5, 2.0)):
        base = best_c.copy()
        for d in itertools.product(np.arange(-rng, rng + 1e-9, step), repeat=3):
            c = base + np.array(d)
            clash, n8 = pack_score(xyz, rots, c, nsub=1200)
            if clash <= 0.001 and (best is None or n8 > best):
                best, best_c = n8, c
    return best_c


@dataclass
class Capsid:
    pdb: str
    title: str
    entity_desc: dict
    chain_entity: list  # entity id per chain (asymmetric unit)
    chain_ca: list  # (n_i, 3) CA per chain, centred frame (Angstrom)
    rots: np.ndarray  # (60, 3, 3) rotations about the centre
    axes5: np.ndarray
    Q: np.ndarray  # structure frame -> model frame: x_model = x @ Q
    frame_note: str
    major: str = ""
    T: int = 0
    minor: list = field(default_factory=list)
    lattice: str = ""
    hk: tuple = (0, 0)
    reg_score: float = 0.0
    reg_table: list = field(default_factory=list)
    reg_best: dict = field(default_factory=dict)

    def expanded(self, mask):
        xyz = np.concatenate([self.chain_ca[i] for i in np.where(mask)[0]]) if np.any(
            mask) else np.zeros((0, 3))
        return np.concatenate([xyz @ R.T for R in self.rots])


def load(pdb: str, center_override=None) -> Capsid:
    path = fetch(pdb)
    block = gemmi.cif.read(str(path)).sole_block()
    t = block.find("_entity.", ["id", "type", "pdbx_description"])
    desc = {r[0]: gemmi.cif.as_string(r[2]) for r in t if r[1] == "polymer"}
    title = gemmi.cif.as_string(block.find_value("_struct.title") or "")
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    sub2ent = {s: e.name for e in st.entities for s in e.subchains}
    chains, ents = {}, {}
    for ch in st[0]:
        for res in ch:
            a = res.find_atom("CA", "*")
            if a is None or sub2ent.get(res.subchain) not in desc:
                continue
            key = (ch.name, res.subchain)
            chains.setdefault(key, []).append(a.pos.tolist())
            ents[key] = sub2ent[res.subchain]
    keys = list(chains)
    ca = [np.array(chains[k]) for k in keys]
    allxyz = np.concatenate(ca)
    ops = []
    if st.assemblies:
        for gen in st.assemblies[0].generators:
            for op in gen.operators:
                ops.append((np.array(op.transform.mat.tolist()),
                            np.array(op.transform.vec.tolist())))
    note = "deposited operators"
    if len(ops) == 60:
        rots = np.array([R for R, _ in ops])
        A = np.concatenate([np.eye(3) - R for R, _ in ops])
        b = np.concatenate([tt for _, tt in ops])
        c = np.linalg.lstsq(A, b, rcond=None)[0]
        clash, n8 = pack_score(allxyz, rots, c)
        # a closed shell has neighbouring copies touching but not overlapping
        if clash > 0.003 or n8 == 0:
            c0 = center_override if center_override is not None else emdb_center(pdb)
            if c0 is None:
                raise RuntimeError(f"{pdb}: operators do not close a shell; no map centre")
            c = refine_center(allxyz, rots, c0)
            note = "deposited rotations, centre refined from EMDB box"
    else:
        c0 = center_override if center_override is not None else emdb_center(pdb)
        if c0 is None:
            raise RuntimeError(f"{pdb}: no icosahedral operators and no map centre")
        G = icosahedral_rotations()
        best = None
        for name, Qs in standard_settings().items():
            rots = np.array([Qs @ R @ Qs.T for R in G])
            clash, n8 = pack_score(allxyz, rots, c0)
            if best is None or clash < best[0]:
                best = (clash, rots, name)
        rots = best[1]
        c = refine_center(allxyz, rots, c0, span=6.0)
        note = f"setting {best[2]} searched, centre from EMDB box"
    clash, n8 = pack_score(allxyz, rots, c)
    if clash > 0.003 or n8 == 0:
        raise RuntimeError(f"{pdb}: cannot assemble a clash-free closed shell "
                           f"(clash {clash:.4f}, contacts {n8}); excluded")
    axes = []
    for R in rots:
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        if abs(ang - 72) < 1:
            w, v = np.linalg.eig(R)
            a = np.real(v[:, np.argmin(np.abs(w - 1))])
            a /= np.linalg.norm(a)
            if not any(abs(a @ x) > 0.99 for x in axes):
                axes.append(a)
    axes5 = np.array(axes)
    if len(axes5) != 6:
        raise RuntimeError(f"{pdb}: found {len(axes5)} five-fold axes")
    return Capsid(pdb=pdb.upper(), title=title, entity_desc=desc,
                  chain_entity=[ents[k] for k in keys], chain_ca=[x - c for x in ca],
                  rots=rots, axes5=axes5, Q=_frame_from_axes(axes5), frame_note=note)


def classify_entities(cap: Capsid):
    ent = np.array(cap.chain_entity)
    size = {e: sum(len(cap.chain_ca[i]) for i in np.where(ent == e)[0]) for e in set(ent)}
    cap.major = max(size, key=size.get)
    cap.T = int(np.sum(ent == cap.major))


def _tile_fill(cap: Capsid, g, minor_set):
    """Assign expanded chains to tiles; return (score, per-tile counts, assignment)."""
    cent = np.array([g.X[f].mean(axis=0) for f in g.faces])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    big = np.where(g.face_ngon > 3)[0]
    tri = np.where(g.face_ngon == 3)[0]
    ent = np.array(cap.chain_entity)
    cents = np.array([x.mean(axis=0) for x in cap.chain_ca])
    full_c = np.concatenate([cents @ R.T for R in cap.rots]) @ cap.Q
    full_c /= np.linalg.norm(full_c, axis=1, keepdims=True)
    full_e = np.tile(ent, len(cap.rots))
    tile = -np.ones(len(full_c), dtype=np.int64)
    maj = full_e == cap.major
    tile[maj] = big[cKDTree(cent[big]).query(full_c[maj])[1]]
    mi = np.isin(full_e, list(minor_set))
    if len(tri) and mi.any():
        tile[mi] = tri[cKDTree(cent[tri]).query(full_c[mi])[1]]
    cnt_big = np.bincount(tile[maj], minlength=len(g.faces))[big]
    ok_big = np.mean(cnt_big == g.face_ngon[big])
    # geometric fit: angular offset of each chain from its tile centre, in units of the
    # angular spacing between neighbouring tile centres (separates mirror lattices)
    spacing = np.median(cKDTree(cent[big]).query(cent[big], k=2)[0][:, 1])
    fit = np.arccos(np.clip(np.sum(full_c[maj] * cent[tile[maj]], axis=1), -1, 1))
    misfit = float(np.mean(fit) / spacing)
    if len(tri) and mi.any():
        cnt_tri = np.bincount(tile[mi], minlength=len(g.faces))[tri]
        ok_tri = float(np.mean(cnt_tri == 3))
        fit_m = np.arccos(np.clip(np.sum(full_c[mi] * cent[tile[mi]], axis=1), -1, 1))
        misfit = 0.5 * (misfit + float(np.mean(fit_m) / spacing))
    else:
        ok_tri = 0.0
    _tile_fill.last_misfit = misfit
    return float(ok_big), ok_tri, tile


def detect_lattice(cap: Capsid):
    classify_entities(cap)
    if cap.T not in ALLOWED_T:
        raise RuntimeError(f"{cap.pdb}: {cap.T} major chains is not a T number")
    ent = np.array(cap.chain_entity)
    others = sorted(set(ent) - {cap.major})
    rows = []
    for hk in hk_solutions(cap.T):
        gh = fold("honeycomb", *hk)
        ob, _, _ = _tile_fill(cap, gh, set())
        rows.append(dict(lattice="hexagonal", hk=hk, big=ob, tri=0.0,
                         misfit=_tile_fill.last_misfit, minor=[]))
        gk = fold("kagome", *hk)
        best_set, best_tri = [], 0.0
        for r in range(1, min(len(others), 4) + 1):
            for combo in itertools.combinations(others, r):
                _, ot, _ = _tile_fill(cap, gk, set(combo))
                if ot > best_tri + 1e-9:
                    best_tri, best_set = ot, list(combo)
        ob, _, _ = _tile_fill(cap, gk, set(best_set))
        rows.append(dict(lattice="kagome", hk=hk, big=ob, tri=best_tri,
                         misfit=_tile_fill.last_misfit, minor=best_set))
    # kagome whenever at least half of its triangles hold a minor-protein trimer
    kag = [r for r in rows if r["lattice"] == "kagome" and r["tri"] >= 0.5]
    pool = kag if kag else [r for r in rows if r["lattice"] == "hexagonal"]
    for r in rows:
        r["score"] = r["big"] - r["misfit"]
    best = max(pool, key=lambda r: r["score"])
    cap.lattice, cap.hk, cap.reg_score, cap.minor = (best["lattice"], best["hk"], best["score"],
                                                     best["minor"])
    cap.reg_best = best
    cap.reg_table = rows
    return cap


def estimators(cap: Capsid, cutoff=8.0) -> dict:
    ent = np.array(cap.chain_entity)
    maj = ent == cap.major
    shell = maj | np.isin(ent, cap.minor)
    X = cap.expanded(maj)
    r = np.linalg.norm(X, axis=1)
    out = dict(E0=dict(R=float(np.median(r)),
                       h_eff=float(np.percentile(r, 90) - np.percentile(r, 10))))
    # floor FWHM
    bins = np.arange(np.floor(r.min()), np.ceil(r.max()) + 1, 1.0)
    cnt, edges = np.histogram(r, bins=bins)
    mid = 0.5 * (edges[1:] + edges[:-1])
    dens = np.convolve(cnt / mid**2, np.ones(5) / 5, mode="same")
    k = int(np.argmax(dens))
    lo, hi = k, k
    while lo > 0 and dens[lo - 1] >= dens[k] / 2:
        lo -= 1
    while hi < len(dens) - 1 and dens[hi + 1] >= dens[k] / 2:
        hi += 1
    out["EB"] = dict(R=float(mid[k]), h_eff=float(mid[hi] - mid[lo] + 1))
    # contacts
    idx = np.where(shell)[0]
    asu = np.concatenate([cap.chain_ca[i] for i in idx])
    lab = np.concatenate([np.full(len(cap.chain_ca[i]), n) for n, i in enumerate(idx)])
    nch = len(idx)
    full = np.concatenate([asu @ R.T for R in cap.rots])
    lab_full = np.concatenate([o * nch + lab for o in range(len(cap.rots))])
    pairs = cKDTree(asu).sparse_distance_matrix(cKDTree(full), cutoff, output_type="ndarray")
    i, j = pairs["i"], pairs["j"]
    li, lj = lab[i], lab_full[j]
    inter = li != lj
    mid3 = 0.5 * (asu[i] + full[j])
    rc = np.linalg.norm(mid3, axis=1)
    out["EA"] = dict(R=float(np.median(rc[inter])), h_eff=float(np.sqrt(12 * np.var(rc[inter]))),
                     n=int(inter.sum()))
    g = fold("kagome" if cap.lattice == "kagome" else "honeycomb", *cap.hk)
    _, _, tile = _tile_fill(cap, g, set(cap.minor))
    # tile ids of shell chains in the same expanded order as lab_full
    chain_tile = tile.reshape(len(cap.rots), len(cap.chain_ca))[:, idx].ravel()
    inter_tile = inter & (chain_tile[li] != chain_tile[lj])
    out["EC"] = dict(R=float(np.median(rc[inter_tile])),
                     h_eff=float(np.sqrt(12 * np.var(rc[inter_tile]))),
                     n=int(inter_tile.sum()), frac=float(inter_tile.sum() / max(1, inter.sum())))
    return out


def threefold_axes(axes5: np.ndarray) -> np.ndarray:
    """The 20 icosahedral face-centre (3-fold) directions from the six 5-fold axes."""
    V = np.concatenate([axes5, -axes5])
    faces = set()
    adj = V @ V.T
    n = len(V)
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j] < 0.3:
                continue
            for k in range(j + 1, n):
                if adj[i, k] > 0.3 and adj[j, k] > 0.3:
                    faces.add((i, j, k))
    out = np.array([V[list(f)].sum(axis=0) for f in sorted(faces)])
    if len(out) != 20:
        raise RuntimeError(f"found {len(out)} three-fold axes, expected 20")
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def estimator_EN(cap: Capsid) -> dict:
    """E_N: thickness along the local surface normal on the 20 face-centre patches.

    Patch = major-protein CA atoms within half the 3-fold-to-5-fold angular distance of a
    3-fold axis. Per patch: least-squares plane, h = 10-90 % spread of normal distances.
    h_eff = mean over patches; R = median CA radius (same as E0)."""
    X = cap.expanded(np.array(cap.chain_entity) == cap.major)
    r = np.linalg.norm(X, axis=1)
    u = X / r[:, None]
    ax3 = threefold_axes(cap.axes5)
    V5 = np.concatenate([cap.axes5, -cap.axes5])
    # the 3-fold-to-nearest-5-fold angle is the same for all 20 axes; use half of it
    ang5 = np.arccos(np.clip(ax3 @ V5.T, -1, 1)).min(axis=1)
    half = 0.5 * float(np.median(ang5))
    cos_half = np.cos(half)
    hs = []
    for a in ax3:
        P = X[u @ a > cos_half]
        if len(P) < 30:
            continue
        Pc = P - P.mean(axis=0)
        nrm = np.linalg.svd(Pc, full_matrices=False)[2][2]
        d = Pc @ nrm
        hs.append(np.percentile(d, 90) - np.percentile(d, 10))
    if len(hs) < 10:
        raise RuntimeError(f"{cap.pdb}: only {len(hs)} usable E_N patches")
    return dict(R=float(np.median(r)), h_eff=float(np.mean(hs)), n_patches=len(hs))


def measure_zeta(cap: Capsid) -> float:
    maj = np.array(cap.chain_entity) == cap.major
    return faceting(cap.expanded(maj), axes5=cap.axes5, center=np.zeros(3))["zeta"]


EMPTY_WORDS = ("procapsid", "prohead", "empty", "a-capsid", "b-capsid", "a capsid", "b capsid",
               "virus-like", "vlp", "recombinant", "expanded capsid", "head ii")


def pressure_prior(cap: Capsid) -> list[float]:
    t = cap.title.lower()
    return [0.0] if any(w in t for w in EMPTY_WORDS) else [0.0, 2.0, 4.0]


def analyse(pdb: str, center_override=None) -> dict:
    cap = detect_lattice(load(pdb, center_override))
    est = estimators(cap)
    info = dict(pdb=cap.pdb, title=cap.title, frame=cap.frame_note, T=cap.T,
                lattice=cap.lattice, hk=list(cap.hk), registration=cap.reg_score,
                tiles_filled=cap.reg_best["big"], triangles_filled=cap.reg_best["tri"],
                major=cap.entity_desc[cap.major], minor=[cap.entity_desc[e] for e in cap.minor],
                p_prior=pressure_prior(cap), **est)
    return dict(inputs=info, zeta=measure_zeta(cap))
