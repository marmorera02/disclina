"""From a capsid (PDB entry, structure file, or a few numbers) to the results of an experiment.

    from disclina.predict import predict
    rep = predict("7VIK")                     # a deposited capsid
    rep = predict(design=dict(lattice="kagome", T=7, R_nm=30, h_nm=2.0, rho=0.9))   # no structure
    print(rep.summary())
    rep.save_html("lambda.html")              # one self-contained page with the 3D view

The report carries faceting (zeta), the AFM spring constant in N/m with and without the minor
protein, the stiffening ratio with its range, a force-indentation curve in nN and nm, and the
meshes used for the 3D view. Every number says where its input came from.
"""

from __future__ import annotations

import base64
import json
import math
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

NU = 1.0 / 3.0
RHO0_PRIOR = (
    0.05,
    0.1,
    0.2,
)  # stiffness of the minor-protein contacts when the minor protein is absent
RELEASE = "0.1.0"


@dataclass
class Inputs:
    """Everything the mechanics needs, from a structure or from the user."""

    source: str  # "pdb" or "design"
    title: str
    lattice: str
    hk: tuple
    T: int
    R_nm: float
    h_nm: float
    h_alt_nm: float | None = None
    rho: float | None = None
    rho_source: str = ""
    major: str = ""
    minor: list = field(default_factory=list)
    supported: bool = False
    p_prior: list = field(default_factory=lambda: [0.0])
    E_GPa: float = 0.63
    E_range: tuple = (0.14, 2.8)
    E_how: str = ""
    E_anchored: bool = False
    pdb: str | None = None
    zeta_measured: float | None = None
    beads: dict | None = None
    notes: list = field(default_factory=list)


@dataclass
class Report:
    data: dict

    def __getitem__(self, k):
        return self.data[k]

    def to_json(self, **kw) -> str:
        return json.dumps(self.data, **kw)

    def save_json(self, path) -> Path:
        p = Path(path)
        p.write_text(self.to_json(indent=1), encoding="utf-8")
        return p

    def save_html(self, path) -> Path:
        from .web import report_page

        p = Path(path)
        p.write_text(report_page(self.data), encoding="utf-8")
        return p

    def summary(self) -> str:
        d = self.data
        L = [
            f"{d['name']}",
            f"  lattice {d['lattice']} (h,k)={tuple(d['hk'])}  T={d['T']}  "
            f"radius {d['R_nm']:.1f} nm  wall {d['h_nm']:.2f} nm  gamma {d['gamma']:.0f}",
        ]
        z = d.get("zeta")
        if z:
            m = (
                f"  (deposited structure: {z['measured']:.3f})"
                if z.get("measured") is not None
                else ""
            )
            L.append(f"  Faceting zeta: {z['med']:.3f} [{z['low']:.3f} - {z['high']:.3f}]{m}")
        s = d.get("stiffness")
        if s:
            L.append(
                f"  AFM spring constant ({s['axis']}-fold axis): {s['k_with_Nm']:.3g} N/m"
                + (f"  [E = {d['E']['E_GPa']:.2f} GPa: {d['E']['how']}]")
            )
            if s.get("k_without_Nm") is not None:
                r = s["ratio"]
                L.append(
                    f"  without the minor protein: {s['k_without_Nm']:.3g} N/m  -> stiffening "
                    f"x{r['median']:.2f} (range {r['low']:.2f} - {r['high']:.2f})"
                )
            if s.get("k_range_Nm"):
                a, b = s["k_range_Nm"]
                L.append(
                    f"  spring constant range for E {d['E']['range'][0]}-{d['E']['range'][1]} "
                    f"GPa: {a:.3g} - {b:.3g} N/m"
                )
        for n in d.get("notes", []):
            L.append(f"  note: {n}")
        L.append(f"  computed in {d['seconds']:.0f} s")
        return "\n".join(L)


def _say(progress, msg):
    if progress:
        progress(msg)


def gamma_fvk(R_nm: float, h_nm: float) -> float:
    return 12 * (1 - NU**2) * (R_nm / h_nm) ** 2


# ---------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------


def _modulus(pdb, R_nm, h_nm, blind, E_GPa, k_N_per_m):
    """(E_GPa, range, how, anchored). A user value wins, then the reference database."""
    from . import refdata
    from .refdata import estimate_mechanics

    db = refdata.load()
    lo, hi = db.constants["capsid_youngs_modulus_range"]["value"]
    if E_GPa:
        return float(E_GPa), (lo, hi), "your value", True
    if k_N_per_m:
        E = estimate_mechanics(R_nm, h_nm, k_N_per_m=k_N_per_m)["E_GPa"]
        return float(E), (lo, hi), f"from your measured spring constant {k_N_per_m:g} N/m", True
    if pdb:
        s = db.suggest(pdb, R_nm=R_nm, h_nm=h_nm, blind=blind)
        E = s["E_GPa"] if s["E_GPa"] else (s.get("mechanics") or {}).get("E_GPa")
        ch = s["chosen"]
        if E and ch:
            src = db.sources.get(ch["source"], {}).get("cite", ch["source"])
            measured = ch["what"].startswith("measured")
            how = (
                f"{ch['what'].replace('_', ' ')} of {ch['virus']} "
                f"({ch['tier'].replace('_', ' ')}); "
                f"{src}"
            )
            return (
                float(E),
                (lo, hi),
                how,
                measured and ch["tier"] in ("same_entry", "exact_protein"),
            )
        if E:
            return float(E), (lo, hi), s["how"], False
    E = math.sqrt(lo * hi)
    return float(E), (lo, hi), f"generic value (geometric mean of {lo}-{hi} GPa)", False


def _beads(cap, max_beads=24000):
    n_res = sum(len(c) for c in cap.chain_ca) * len(cap.rots)
    per = max(10, int(math.ceil(n_res / max_beads)))
    pts, lab, shade = [], [], []
    rng = np.random.default_rng(1)
    for i, ca in enumerate(cap.chain_ca):
        e = cap.chain_entity[i]
        cls = 0 if e == cap.major else 1 if e in cap.minor else 2
        nb = max(1, len(ca) // per)
        b = np.array([blk.mean(axis=0) for blk in np.array_split(ca, nb)])
        for R in cap.rots:
            pts.append(b @ R.T)
            lab.append(np.full(len(b), cls, "u1"))
            shade.append(np.full(len(b), rng.integers(0, 256), "u1"))
    X = np.concatenate(pts) @ cap.Q
    q = np.clip(np.round(X / 0.5), -32767, 32767).astype("<i2")

    def b64(a):
        return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()

    return dict(
        n=int(len(X)),
        scale_nm=0.05,
        xyz=b64(q),
        lab=b64(np.concatenate(lab)),
        shade=b64(np.concatenate(shade)),
    )


def from_structure(
    pdb: str, blind: bool = False, E_GPa=None, k_N_per_m=None, progress=None
) -> Inputs:
    """Read a deposited or uploaded capsid structure and measure everything the model needs."""
    from .capsid.model import supported
    from .capsid.pipeline import (
        detect_lattice,
        estimator_EN,
        estimators,
        load,
        measure_zeta,
        pressure_prior,
    )
    from .capsid.profile import _rho_from_tiles

    _say(progress, f"Reading structure {pdb} and rebuilding the 60-fold shell")
    cap = load(pdb)
    _say(progress, "Finding the lattice (this is the slow step, about two minutes)")
    cap = detect_lattice(cap)
    est = estimators(cap)
    en = estimator_EN(cap)
    R_nm, h_nm = en["R"] * 0.1, en["h_eff"] * 0.1
    h_alt = est["E0"]["h_eff"] * 0.1
    _say(progress, "Measuring protein stiffness from the atomic coordinates")
    rho, rho_src, _tiles = _rho_from_tiles(cap)
    _say(progress, "Looking up stiffness constants in the reference database")
    E, rng, how, anchored = _modulus(cap.pdb, R_nm, h_nm, blind, E_GPa, k_N_per_m)
    inp = Inputs(
        source="pdb",
        pdb=cap.pdb,
        title=cap.title,
        lattice=cap.lattice,
        hk=tuple(int(x) for x in cap.hk),
        T=int(cap.T),
        R_nm=R_nm,
        h_nm=h_nm,
        h_alt_nm=h_alt,
        rho=rho,
        rho_source=rho_src,
        major=cap.entity_desc[cap.major],
        minor=[cap.entity_desc[e] for e in cap.minor],
        supported=supported(cap.title),
        p_prior=pressure_prior(cap),
        E_GPa=E,
        E_range=tuple(rng),
        E_how=how,
        E_anchored=anchored,
    )
    inp.zeta_measured = measure_zeta(cap)
    _say(progress, "Preparing the protein view")
    inp.beads = _beads(cap)
    return inp


def from_design(
    lattice: str = "kagome",
    T: int | None = None,
    hk=None,
    R_nm: float = 30.0,
    h_nm: float = 2.0,
    E_GPa=None,
    k_N_per_m=None,
    rho: float | None = None,
    pressurised: bool = False,
    supported: bool = False,
    name: str = "Custom capsid",
    major: str = "major protein",
    minor: str = "minor protein",
) -> Inputs:
    """A capsid described by a few numbers: lattice and size, radius, wall, stiffness."""
    from .capsid.pipeline import hk_solutions

    if lattice not in ("kagome", "triangular"):
        raise ValueError("lattice must be 'kagome' (two proteins) or 'triangular' (one protein)")
    if hk is None:
        if not T:
            raise ValueError("give T or (h, k)")
        sols = hk_solutions(int(T))
        if not sols:
            raise ValueError(f"T = {T} is not of the form h^2 + h*k + k^2")
        hk = sorted(sols, key=lambda s: (-s[0], s[1]))[0]
    hk = (int(hk[0]), int(hk[1]))
    T = hk[0] ** 2 + hk[0] * hk[1] + hk[1] ** 2
    E, rng, how, anchored = _modulus(None, R_nm, h_nm, True, E_GPa, k_N_per_m)
    two = lattice == "kagome"
    inp = Inputs(
        source="design",
        title=name,
        lattice=lattice,
        hk=hk,
        T=T,
        R_nm=float(R_nm),
        h_nm=float(h_nm),
        rho=(1.0 if rho is None else float(rho)) if two else None,
        rho_source=(
            "your value" if rho is not None else "default 1.0 (minor protein as stiff as the major)"
        )
        if two
        else "single protein lattice",
        major=major,
        minor=[minor] if two else [],
        supported=bool(supported),
        p_prior=[0.0, 2.0, 4.0] if pressurised else [0.0],
        E_GPa=E,
        E_range=tuple(rng),
        E_how=how,
        E_anchored=anchored,
    )
    return inp


# ---------------------------------------------------------------------------------------------
# computation
# ---------------------------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _calib(lattice: str, rho: float):
    from .energy.assign import Params
    from .solve.homogenize import bending_modulus, inplane_moduli, periodic_net

    net = periodic_net(lattice)
    Y = inplane_moduli(net, Params(rho=rho))["Y"]
    kap1 = bending_modulus(net, Params(rho=rho, kappa_large=1.0), ms=(16, 24))["kappa"]
    return float(Y), float(kap1)


def _worker_env():
    os.environ.setdefault(
        "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    )
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")


def _indent_job(spec: dict) -> dict:
    """One indentation run. kappa_large is set so the homogenised shell has the thin-shell gamma
    of `gamma` when the minor-contact stiffness is `rho_cal`; the run itself uses `rho_run`."""
    from .analysis.observables import edge_strains  # noqa: F401
    from .capsid.model import K_SUPPORT
    from .energy.assign import Params
    from .energy.model import EnergyModel
    from .geometry.triangulate import build_shell
    from .solve.indent import indent
    from .solve.minimize import relax

    s = build_shell(spec["lattice"], *spec["hk"])
    Y, kap1 = _calib(spec["lattice"], round(spec["rho_cal"], 6))
    kl = Y * s.R0**2 / (spec["gamma"] * kap1)
    m = EnergyModel(s)
    pr = Params(rho=spec["rho_run"], kappa_large=kl)
    rest = relax(m, pr, seed=0)
    kr = K_SUPPORT * kl * kap1 / s.R0**4 if spec["supported"] else 0.0
    ir = indent(
        m,
        pr,
        rest.X,
        axis=spec["axis"],
        n_steps=spec["n_steps"],
        depth_max_frac=0.25,
        kr_support=kr,
    )
    out = dict(
        tag=spec["tag"],
        k=float(ir.spring_constant()),
        Y=Y,
        R0=float(s.R0),
        depth=[float(x) for x in ir.depth],
        force=[float(x) for x in ir.force],
    )
    if spec.get("keep"):
        out["mesh"] = _lattice_mesh(s, ir.X[0], ir.X[-1])
    return out


def _lattice_mesh(s, X0, X1) -> dict:
    """Rest and deepest-indentation positions (model units), species and strain per triangle."""
    e = s.edges
    L0 = np.linalg.norm(X0[e[:, 1]] - X0[e[:, 0]], axis=1)
    L1 = np.linalg.norm(X1[e[:, 1]] - X1[e[:, 0]], axis=1)
    eps = L1 / L0 - 1.0
    node_eps = np.zeros(len(X0))
    for a, b, v in zip(e[:, 0], e[:, 1], np.abs(eps), strict=True):
        node_eps[a] = max(node_eps[a], v)
        node_eps[b] = max(node_eps[b], v)
    return dict(
        R0=float(s.R0),
        X0=X0,
        X1=X1,
        tris=s.tris,
        species=s.face_species[s.tri_face],
        strain=node_eps,
    )


def _shape(inp: Inputs, gamma: float, progress):
    from .capsid.model import E_GPA, K_SUPPORT, _model, relax_shape

    K = K_SUPPORT if inp.supported else 0.0
    R, h = inp.R_nm * 1e-9, inp.h_nm * 1e-9
    mesh = (2 * inp.hk[0], 2 * inp.hk[1])
    runs = []
    for pr in inp.p_prior:
        for E in E_GPA if pr else [None]:
            pt = (pr * 1e6 * R**3 / (E * 1e9 * h**3 / (12 * (1 - NU**2)))) if pr else 0.0
            runs.append(relax_shape(gamma, pt, K, mesh))
    runs.sort(key=lambda r: r[0])
    zs = [r[0] for r in runs]
    zeta = dict(
        low=float(zs[0]),
        med=float(np.median(zs)),
        high=float(zs[-1]),
        measured=inp.zeta_measured,
        n=len(zs),
    )
    z_mid, X = runs[len(runs) // 2]
    s = _model(tuple(mesh))[0]
    X = X - X.mean(axis=0)
    X = X * (inp.R_nm / s.R0)
    return zeta, dict(X=X, tris=s.tris)


def irregular_curve(depth, force, R0, tol=0.05) -> bool:
    """True if the force drops by more than `tol` of its maximum inside the depth window used for
    the spring constant (0 to 20 % of the shell radius), as happens on very coarse lattices."""
    depth, force = np.asarray(depth), np.asarray(force)
    f = force[depth <= 0.2 * R0]
    if len(f) < 3 or f.max() <= 0:
        return True
    return bool(np.max(np.maximum.accumulate(f) - f) > tol * f.max())


def _arr(a, nd=3):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def run(
    inp: Inputs,
    afm: bool = True,
    shape: bool = True,
    axis: str = "3",
    n_steps: int = 40,
    quick: bool = False,
    n_jobs: int | None = None,
    progress=None,
) -> Report:
    """Compute faceting and indentation results for prepared inputs."""
    t0 = time.time()
    gamma = gamma_fvk(inp.R_nm, inp.h_nm)
    d = dict(
        release=RELEASE,
        source=inp.source,
        pdb=inp.pdb,
        title=inp.title,
        name=(f"{inp.pdb}: " if inp.pdb else "") + inp.title,
        lattice=inp.lattice,
        hk=list(inp.hk),
        T=inp.T,
        major=inp.major,
        minor=inp.minor,
        R_nm=inp.R_nm,
        h_nm=inp.h_nm,
        gamma=gamma,
        rho=inp.rho,
        rho_source=inp.rho_source,
        supported=inp.supported,
        pressurised=len(inp.p_prior) > 1,
        notes=list(inp.notes),
        E=dict(E_GPa=inp.E_GPa, range=list(inp.E_range), how=inp.E_how, anchored=inp.E_anchored),
        beads=inp.beads,
        zeta=None,
        stiffness=None,
        curves=None,
        meshes={},
    )
    if shape:
        _say(progress, "Relaxing the shell to predict its faceting")
        zeta, sh = _shape(inp, gamma, progress)
        d["zeta"] = zeta
        d["meshes"]["shape"] = dict(X=_arr(sh["X"]), tris=sh["tris"].tolist())
    if afm:
        _afm(inp, d, gamma, axis, n_steps, quick, n_jobs, progress)
    d["seconds"] = time.time() - t0
    return Report(d)


def _afm(inp, d, gamma, axis, n_steps, quick, n_jobs, progress):
    from joblib import Parallel, delayed

    _worker_env()
    two = inp.lattice == "kagome" and inp.rho is not None
    # single-protein lattices are indented on the finer subunit mesh used for the shape model
    mesh_hk = list(inp.hk) if two else [2 * inp.hk[0], 2 * inp.hk[1]]
    base = dict(
        lattice=inp.lattice, hk=mesh_hk, axis=axis, n_steps=n_steps, supported=inp.supported
    )
    specs = [
        dict(
            base,
            tag=("abs",),
            gamma=gamma,
            rho_cal=inp.rho if two else 1.0,
            rho_run=inp.rho if two else 1.0,
            keep=not two,
        )
    ]
    grid = []
    if two:
        hs = [inp.h_nm]
        if inp.h_alt_nm and abs(inp.h_alt_nm / inp.h_nm - 1) > 0.03 and not quick:
            hs.append(inp.h_alt_nm)
        rho0s = (0.1,) if quick else RHO0_PRIOR
        for h in hs:
            g = gamma_fvk(inp.R_nm, h)
            for r0 in rho0s:
                grid.append((h, r0))
                specs.append(
                    dict(base, tag=("bare", h, r0), gamma=g, rho_cal=r0, rho_run=r0, keep=False)
                )
                specs.append(
                    dict(
                        base, tag=("with", h, r0), gamma=g, rho_cal=r0, rho_run=inp.rho, keep=False
                    )
                )
    nj = n_jobs or max(1, min(os.cpu_count() or 1, 8, len(specs)))
    _say(progress, f"Simulating AFM indentation ({len(specs)} runs on {nj} cores)")
    done, res = 0, {}
    for r in Parallel(n_jobs=nj, return_as="generator_unordered")(
        delayed(_indent_job)(sp) for sp in specs
    ):
        res[tuple(r["tag"])] = r
        done += 1
        _say(progress, f"Indentation run {done} of {len(specs)} finished")
    a = res[("abs",)]
    E_Pa, h_m = inp.E_GPa * 1e9, inp.h_nm * 1e-9
    K_large = E_Pa * h_m / a["Y"]  # N/m, from E h = Y_homogenised * k_large
    k_with = a["k"] * K_large
    st = dict(
        axis=axis,
        k_with_Nm=k_with,
        k_without_Nm=None,
        ratio=None,
        k_range_Nm=None
        if inp.E_anchored
        else [k_with * inp.E_range[0] / inp.E_GPa, k_with * inp.E_range[1] / inp.E_GPa],
    )
    if two:
        ratios = []
        for h, r0 in grid:
            kb, kw = res[("bare", h, r0)]["k"], res[("with", h, r0)]["k"]
            ratios.append((kw / kb, h, r0))
        ratios.sort()
        med = float(np.median([x[0] for x in ratios]))
        pick = min(ratios, key=lambda x: abs(x[0] - med))
        st["ratio"] = dict(
            median=med,
            low=ratios[0][0],
            high=ratios[-1][0],
            n=len(ratios),
            bare_contact_stiffness=list(rho0s),
        )
        pw, pb = res[("with", pick[1], pick[2])], res[("bare", pick[1], pick[2])]
        K2 = k_with / pw["k"]
        st["k_without_Nm"] = pb["k"] * K2
        a_nm = inp.R_nm / pw["R0"]
        d["curves"] = dict(
            depth_nm=_arr(np.array(pw["depth"]) * a_nm, 4),
            with_nN=_arr(np.array(pw["force"]) * K2 * a_nm, 5),
            without_nN=_arr(np.array(pb["force"]) * K2 * a_nm, 5),
        )
        # the shell view (species colours, load) at the picked contact stiffness
        mesh_spec = dict(
            base,
            tag=("mesh",),
            gamma=gamma_fvk(inp.R_nm, pick[1]),
            rho_cal=pick[2],
            rho_run=inp.rho,
            keep=True,
        )
        _say(progress, "Rendering the load map")
        mr = _indent_job(mesh_spec)
        a["mesh"] = mr["mesh"]
    else:
        a_nm = inp.R_nm / a["R0"]
        d["curves"] = dict(
            depth_nm=_arr(np.array(a["depth"]) * a_nm, 4),
            with_nN=_arr(np.array(a["force"]) * K_large * a_nm, 5),
            without_nN=None,
        )
    d["stiffness"] = st
    if irregular_curve(a["depth"], a["force"], a["R0"]):
        d["notes"].append(
            "The simulated force curve is irregular for the first few nanometres at this lattice "
            "size, so the spring constant is approximate."
        )
    m = a.get("mesh")
    if m:
        sc = inp.R_nm / m["R0"]
        c0 = m["X0"].mean(axis=0)
        d["meshes"]["lattice"] = dict(
            X0=_arr((m["X0"] - c0) * sc),
            X1=_arr((m["X1"] - c0) * sc),
            tris=m["tris"].tolist(),
            species=m["species"].tolist(),
            strain=_arr(m["strain"], 4),
        )


def predict(
    source: str | None = None,
    *,
    design: dict | None = None,
    blind: bool = False,
    E_GPa=None,
    k_N_per_m=None,
    afm: bool = True,
    quick: bool = False,
    progress=None,
    **kw,
) -> Report:
    """One call: a PDB id or structure file path, or `design=dict(...)`, to a Report."""
    if design is not None:
        inp = from_design(**design)
    elif source:
        inp = from_structure(
            _resolve_structure(source),
            blind=blind,
            E_GPa=E_GPa,
            k_N_per_m=k_N_per_m,
            progress=progress,
        )
    else:
        raise ValueError("give a PDB id / structure file, or design=dict(...)")
    return run(inp, afm=afm, quick=quick, progress=progress, **kw)


def _resolve_structure(source: str) -> str:
    """A PDB id stays as it is; a path to an mmCIF or PDB file is registered under its own name."""
    p = Path(source)
    if p.suffix.lower() in (".cif", ".gz", ".pdb", ".ent", ".mmcif") and p.exists():
        from .capsid.pipeline import register_local

        return register_local(p)
    return source


# ---------------------------------------------------------------------------------------------
# search by virus, protein or accession
# ---------------------------------------------------------------------------------------------


def search(query: str, limit: int = 25) -> list[dict]:
    """Capsid entries matching a PDB id, UniProt accession, virus or protein name."""
    import re

    from . import refdata

    q = query.strip()
    if not q:
        return []
    db = refdata.load()
    idx = db.pdb_index
    hits = []
    if re.fullmatch(r"[0-9][A-Za-z0-9]{3}", q) and q.upper() not in idx:
        return [
            dict(
                pdb=q.upper(),
                title="PDB entry (not in the reference database)",
                organism="",
                proteins=[],
                known=False,
            )
        ]
    toks = [t for t in re.split(r"[\s,;]+", q.lower()) if t]
    for pdb, e in idx.items():
        names = []
        for ent in e["entities"]:
            if ent.get("uniprot"):
                names.append(ent["name"])
        hay = " ".join(
            [
                pdb,
                e["title"],
                *(x["name"] for x in e["entities"]),
                *(x.get("organism") or "" for x in e["entities"]),
                *(u for x in e["entities"] for u in x.get("uniprot", [])),
            ]
        ).lower()
        score = sum(t in hay for t in toks)
        if score == len(toks):
            org = next((x["organism"] for x in e["entities"] if x.get("organism")), "")
            hits.append(
                (
                    -(pdb.lower() == q.lower()),
                    -score,
                    pdb,
                    dict(pdb=pdb, title=e["title"], organism=org, proteins=names[:4], known=True),
                )
            )
    hits.sort(key=lambda h: h[:3])
    return [h[3] for h in hits[:limit]]
