"""One call from a PDB entry to a full mechanical profile of the capsid.

    from disclina.capsid.profile import mechanical_profile
    p = mechanical_profile("7VIK")          # geometry, moduli, shape, stiffness, fracture

What this does that structure-only tools (ENM/pyCapsid-style) and continuum tools
(thin-shell FvK) do not do on their own: it reads the *two-species lattice* off the structure,
measures each species' in-plane modulus from its own atoms, and carries both into a nonlinear
shell calculation that returns shape, indentation stiffness and the first-failure site.

Every input is measured from the deposited coordinates. Nothing is fitted to a mechanical
measurement. The only calibrated constant is the internal-support stiffness K, and
it applies solely to enveloped shells and procapsids.

Provenance of each piece:
- lattice, (h, k), species assignment: capsid/pipeline.detect_lattice
- gamma from E_N (local-normal thickness; Spearman 0.81 on 101 held-out capsids)
- rho from per-tile elastic networks (lambda k-ratio 1.65 vs 1.67/1.82 measured)
- faceting zeta from the final shape model (mean abs error 0.021 on 101 held-out)
- AFM stiffness and first-failure site: nonlinear indentation of the two-species shell
  (stiffness validated on lambda; the strain-threshold failure rule is reported as a
  hypothesis in `fracture`)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NU = 1.0 / 3.0


@dataclass
class Profile:
    pdb: str
    title: str
    lattice: str
    hk: tuple
    T: int
    major: str
    minor: list
    R_nm: float
    h_nm: float
    gamma: float
    rho: float | None
    rho_source: str
    supported: bool
    zeta_predicted: tuple | None = None
    zeta_measured: float | None = None
    stiffness: dict = field(default_factory=dict)
    fracture: dict = field(default_factory=dict)
    tiles: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        L = [f"{self.pdb}  {self.title[:60]}",
             f"  lattice {self.lattice} (h,k)={tuple(self.hk)} T={self.T}",
             f"  R = {self.R_nm:.1f} nm, wall h = {self.h_nm:.2f} nm (E_N), gamma = "
             f"{self.gamma:.0f}"]
        if self.rho is not None:
            L.append(f"  rho = {self.rho:.3f}  ({self.rho_source})")
        if self.zeta_predicted:
            lo, med, hi = self.zeta_predicted
            m = (f", measured {self.zeta_measured:.3f}"
                 if self.zeta_measured is not None else "")
            L.append(f"  faceting zeta = {med:.3f} [{lo:.3f}, {hi:.3f}]{m}")
        for ax, v in sorted(self.stiffness.items()):
            L.append(f"  AFM stiffness, {ax}-fold axis: {v:.3g} k_large per a")
        if self.fracture:
            L.append(f"  first failure (hypothesis): {self.fracture.get('site')} "
                     f"on a {self.fracture.get('edge_class')} contact")
        for n in self.notes:
            L.append(f"  note: {n}")
        return "\n".join(L)


def _rho_from_tiles(cap) -> tuple[float | None, str, dict]:
    """Per-tile elastic-network moduli -> rho. None for one-species lattices."""
    from scipy.spatial import cKDTree  # noqa: F401  (used indirectly by pipeline)

    from ..geometry.icosa import fold
    from .enm import tile_moduli
    from .pipeline import _tile_fill

    if cap.lattice != "kagome" or not cap.minor:
        return None, "single species (Caspar-Klug lattice): rho does not apply", {}
    g = fold("kagome", *cap.hk)
    _, _, tile = _tile_fill(cap, g, set(cap.minor))
    tile2 = tile.reshape(len(cap.rots), len(cap.chain_ca))
    ent = np.array(cap.chain_entity)
    Y = {"hex": [], "tri": []}
    for f in range(len(g.faces)):
        ngon = int(g.face_ngon[f])
        if ngon not in (3, 6):
            continue
        rows = np.argwhere(tile2 == f)
        ok = (len(rows) == 6 and all(ent[i] == cap.major for _, i in rows)) if ngon == 6 \
            else (len(rows) == 3 and all(ent[i] in cap.minor for _, i in rows))
        if not ok:
            continue
        X = np.concatenate([cap.chain_ca[i] @ cap.rots[o].T for o, i in rows])
        try:
            Y["hex" if ngon == 6 else "tri"].append(tile_moduli(X)["Y_mean"])
        except Exception:  # noqa: BLE001  degenerate tile geometry
            continue
    if not Y["hex"] or not Y["tri"]:
        return None, "tile networks unavailable", {}
    Yh, Yt = float(np.median(Y["hex"])), float(np.median(Y["tri"]))
    return Yt / Yh, "per-tile elastic network", dict(
        Y_hex=Yh, Y_tri=Yt, n_hex=len(Y["hex"]), n_tri=len(Y["tri"]))


def mechanical_profile(pdb: str, shape: bool = True, afm: bool = True,
                       afm_axes: tuple = ("3",)) -> Profile:
    """Geometry, moduli, shape and indentation mechanics for one icosahedral capsid entry."""
    from .model import K_SUPPORT, supported
    from .pipeline import detect_lattice, estimator_EN, estimators, load, measure_zeta

    cap = detect_lattice(load(pdb))
    est = estimators(cap)
    en = estimator_EN(cap)
    R, h = en["R"] * 1e-10, en["h_eff"] * 1e-10
    gamma = 12 * (1 - NU**2) * (R / h) ** 2
    rho, rho_src, tiles = _rho_from_tiles(cap)
    sup = supported(cap.title)
    p = Profile(pdb=cap.pdb, title=cap.title, lattice=cap.lattice, hk=tuple(cap.hk), T=cap.T,
                major=cap.entity_desc[cap.major],
                minor=[cap.entity_desc[e] for e in cap.minor],
                R_nm=R * 1e9, h_nm=h * 1e9, gamma=gamma, rho=rho, rho_source=rho_src,
                supported=sup, tiles=tiles)
    p.notes.append(f"E0 thickness would give h = {est['E0']['h_eff'] / 10:.2f} nm "
                   f"(gamma {12 * (1 - NU**2) * (est['E0']['R'] / est['E0']['h_eff'])**2:.0f}); "
                   "E_N removes the faceting leak")

    if shape:
        from .model import E_GPA, relax_shape
        from .pipeline import pressure_prior

        K = K_SUPPORT if sup else 0.0
        mesh = (2 * cap.hk[0], 2 * cap.hk[1])
        zs = []
        for pr in pressure_prior(cap):
            for E in (E_GPA if pr else [None]):
                pt = (pr * 1e6 * R**3 / (E * 1e9 * h**3 / (12 * (1 - NU**2)))) if pr else 0.0
                zs.append(relax_shape(gamma, pt, K, mesh)[0])
        p.zeta_predicted = (min(zs), float(np.median(zs)), max(zs))
        p.zeta_measured = measure_zeta(cap)

    if afm and rho is not None:
        from ..energy.assign import Params
        from ..energy.model import EnergyModel
        from ..geometry.triangulate import build_shell
        from ..solve.homogenize import bending_modulus, inplane_moduli, periodic_net
        from ..solve.indent import indent
        from ..solve.minimize import relax

        s = build_shell("kagome", *cap.hk)
        net = periodic_net("kagome")
        Yl = inplane_moduli(net, Params(rho=rho))["Y"]
        kap1 = bending_modulus(net, Params(rho=rho, kappa_large=1.0), ms=(16, 24))["kappa"]
        kl = Yl * s.R0**2 / (gamma * kap1)  # calibrate so homogenised gamma_eff = gamma
        m = EnergyModel(s)
        pr = Params(rho=rho, kappa_large=kl)
        rest = relax(m, pr, seed=0)
        for ax in afm_axes:
            ir = indent(m, pr, rest.X, axis=ax, n_steps=40, depth_max_frac=0.25,
                        kr_support=K_SUPPORT * kl * kap1 / s.R0**4 if sup else 0.0)
            p.stiffness[ax] = ir.spring_constant()
            i = int(np.argmax(ir.eps_max))
            cls = ir.eps_max_by_class[i] if ir.eps_max_by_class else {}
            worst = max((k for k in cls if k != "k_weighted_max"),
                        key=lambda k: cls[k], default="?")
            p.fracture = dict(edge_class=worst, site="highest-strain contact",
                              eps_at_max_depth=float(ir.eps_max[-1]))
        p.notes.append("fracture rule (strain threshold) is NOT validated: the lambda "
                       "breaking-force ratio overshoots by ~100 %")
    return p
