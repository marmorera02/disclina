"""Mechanics of a protein tube: helical lattices, filaments, nanotubes.

    from disclina.tubes import tube_response

    r = tube_response("kagome", n=12, m=3, length_nm=200, a_nm=5.0, h_nm=2.0, E_GPa=1.0, rho=0.9)
    print(r.summary())

The tube is a planar Archimedean tiling rolled along the chiral vector (n, m) (`geometry/tube.py`);
(n, 0) and (n, n) are achiral, anything else is a helical lattice. Both ends are clamped rings and
the tube is pulled, twisted, bent and compressed through them (`solve/loads.py`).

Units. The model has edge length a = 1 and k_large = 1. The physical wall (Young's modulus E,
thickness h) fixes the 2D modulus Y = E h, hence the energy scale s = Y / Y_model, and the
slenderness gamma = Y R^2 / kappa = 12 (1 - nu^2) (R / h)^2. Every result stores `gamma_nom` (the
model's nominal number) and `gamma_eff` (measured by homogenisation); compare lattices by
`gamma_eff` only.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from .energy.assign import Params
from .energy.model import EnergyModel
from .geometry.tilings import get_tiling
from .geometry.triangulate import build_shell
from .geometry.tube import chiral_vector, roll
from .solve.homogenize import effective_moduli, triangular_network_tensor
from .solve.loads import drive_tube, end_rings
from .solve.minimize import relax

NU = 1.0 / 3.0
KB_T_298 = 1.380649e-23 * 298.0  # joule


@dataclass
class TubeResponse:
    lattice: str
    n: int
    m: int
    chiral: bool
    helix_angle_deg: float
    rho: float
    R_nm: float
    length_nm: float
    free_length_nm: float
    gamma_nom: float
    gamma_eff: float
    Y_model: float  # 2D Young's modulus of the model network, k_large = 1, a = 1
    scale_N_per_m: float  # physical 2D modulus Y per model unit: Y_phys / Y_model
    EA_N: float  # axial stiffness
    EI_Nm2: float  # bending rigidity
    GJ_Nm2: float  # torsional rigidity
    persistence_um: float  # EI / kB T at 298 K
    ratios: dict  # model / thin-shell continuum for EA, EI, GJ (1 = continuum theory)
    buckling: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)  # validity warnings

    def summary(self) -> str:
        kind = "helical" if self.chiral else "achiral"
        L = [
            f"{self.lattice} tube ({self.n},{self.m}), {kind}, helix angle "
            f"{self.helix_angle_deg:.1f} deg, radius {self.R_nm:.2f} nm, "
            f"length {self.length_nm:.0f} nm",
            f"  gamma_eff {self.gamma_eff:.0f}  (gamma_nom {self.gamma_nom:.0f}), rho {self.rho:g}",
            f"  axial stiffness EA   {self.EA_N * 1e9:.3g} nN",
            f"  bending rigidity EI  {self.EI_Nm2:.3g} N m^2   persistence length"
            f" {self.persistence_um:.3g} um",
            f"  torsional rigidity GJ {self.GJ_Nm2:.3g} N m^2",
            "  against thin-shell theory (EA, EI, GJ): "
            + ", ".join(f"{k} {v:.3f}" for k, v in self.ratios.items()),
        ]
        L += [f"  note: {n}" for n in self.notes]
        b = self.buckling
        if b and b["drop_force_nN"] == b["drop_force_nN"]:
            L.append(f"  compression: first force drop {b['drop_force_nN']:.3g} nN at strain "
                     f"{b['drop_strain']:.3f} ({b['drop_over_classical']:.2f} of the classical "
                     f"shell-buckling load, {b['classical_force_nN']:.3g} nN)")
        elif b:
            L.append(f"  compression: no force drop up to strain {b['max_strain']:.2f}; classical "
                     f"shell-buckling load {b['classical_force_nN']:.3g} nN")
        return "\n".join(L)


def calibrate(lattice: str, rho: float, R_a: float, gamma: float, rho_bend=None) -> Params:
    """Model parameters whose homogenised slenderness Y_eff R^2 / kappa_eff equals `gamma`."""
    kw = dict(rho=rho, rho_bend=rho_bend)
    kappa_large = 1.0
    # the homogenised bending modulus is not exactly linear in kappa_large (the cylinder
    # relaxation depends on the stiffness ratio), so refine at the target stiffness
    for _ in range(3):
        mod = effective_moduli(lattice, Params(kappa_large=kappa_large, **kw))
        new = kappa_large * mod["Y"] * R_a**2 / (gamma * mod["kappa"])
        done = abs(new / kappa_large - 1.0) < 1e-7
        kappa_large = new
        if done:
            break
    return Params(kappa_large=kappa_large, **kw)


def tube_response(
    lattice: str = "kagome",
    n: int = 12,
    m: int = 0,
    length_nm: float = 200.0,
    a_nm: float = 5.0,
    h_nm: float = 2.0,
    E_GPa: float = 1.0,
    rho: float = 1.0,
    rho_bend: float | None = None,
    strain: float = 0.01,
    buckling: bool = False,
    max_compression: float = 0.1,
    progress=None,
    basis_nm: tuple | None = None,
    k_class: tuple | None = None,
) -> TubeResponse:
    """Rigidities (and optionally the compression response) of a rolled lattice.

    a_nm is the tiling edge length (centre-to-centre distance of neighbouring tiles), h_nm the wall
    thickness and E_GPa its Young's modulus. rho is the stiffness of the minor (small) species
    relative to the major one for two-protein lattices. strain is the end-ring displacement of the
    linear-response tests, as a fraction of the free length (radian per free length for twist and
    bend).

    basis_nm = (a1, a2), optional, single-protein (triangular) lattice only: the measured, possibly
    oblique lattice vectors in nm (for instance from `capsid/helical.py`), which replace a_nm; the
    edge length is then |a1|. The spring constant is that of the ideal lattice of the same wall
    (k = sqrt(3)/2 E h), so the anisotropy comes from the geometry alone; the hinge stiffness is
    calibrated on the ideal lattice, which matters for buckling and indentation but not for the
    rigidities of a thin tube. The theory ratios then use the Cauchy-Born tensor of the strained
    network (EA always; EI and GJ when the principal axes of the lattice coincide with the
    tube's).

    k_class = (k1, k2, k3), optional, triangular lattice only: relative stretching stiffness of the
    three bond directions (a1, a2, a2 - a1), for instance measured from the contacts of a structure
    (`helix.bond_stiffness`). Normalised to mean 1, so the mean bond stiffness stays that of the
    ideal lattice of the same wall; only the anisotropy comes from the structure."""
    say = progress or (lambda msg: None)
    tiling = get_tiling(lattice)
    if k_class is not None:
        if lattice != "triangular":
            raise ValueError("k_class is supported for the triangular lattice only")
        k_class = tuple(float(v) for v in np.asarray(k_class, float) / np.mean(k_class))
    unit_basis = None
    if basis_nm is not None:
        if lattice != "triangular":
            raise ValueError("a measured basis is supported for the single-protein triangular "
                             "lattice only")
        b1, b2 = (np.asarray(v, float) for v in basis_nm)
        a_nm = float(np.linalg.norm(b1))
        unit_basis = (b1 / a_nm, b2 / a_nm)
        Cn = float(np.linalg.norm(n * unit_basis[0] + m * unit_basis[1]))
    else:
        Cn = float(np.linalg.norm(chiral_vector(tiling, n, m)))
    R_a = Cn / (2 * np.pi)
    length_a = length_nm / a_nm
    R_nm = R_a * a_nm
    gamma = 12 * (1 - NU**2) * (R_nm / h_nm) ** 2
    two = lattice not in ("triangular", "honeycomb")
    rho = float(rho) if two else 1.0
    prm = calibrate(lattice, rho, R_a, gamma, rho_bend)
    if k_class is not None:
        prm = dataclasses.replace(prm, k_class=k_class)
    say(f"Building the ({n},{m}) {lattice} tube, {length_a:.0f} edge lengths long")
    g = roll(lattice, n, m, length_a, basis=unit_basis)
    shell = build_shell(g)
    model = EnergyModel(shell)
    mod = effective_moduli(lattice, prm)
    Y, nu, kappa = mod["Y"], mod["nu"], mod["kappa"]
    X = relax(model, prm, perturb=0.0).X
    R = float(np.mean(np.linalg.norm(X[:, :2] - X[:, :2].mean(axis=0), axis=1)))
    ctl = np.linspace(0.0, 1.0, 4)[1:]

    bot, top = end_rings(X)
    L = float(X[top, 2].min() - X[bot, 2].max())  # free length between the clamped bands
    say("Pulling")
    pull = drive_tube(model, prm, X, "pull", ctl * strain * L)
    say("Bending")
    bend = drive_tube(model, prm, X, "bend", ctl * strain)
    say("Twisting")
    twist = drive_tube(model, prm, X, "twist", ctl * strain)
    EA, EI, GJ = pull.stiffness() * L, bend.stiffness() * L, twist.stiffness() * L

    a_m = a_nm * 1e-9
    s = E_GPa * 1e9 * h_nm * 1e-9 / Y  # N/m per model k
    out = dict(
        EA_N=EA * s * a_m, EI_Nm2=EI * s * a_m**3, GJ_Nm2=GJ * s * a_m**3,
    )
    if unit_basis is None and k_class is None:
        ratios = dict(
            EA=EA / (2 * np.pi * R * Y), EI=EI / (np.pi * R**3 * Y),
            GJ=GJ / (np.pi * R**3 * Y / (1 + nu)),
        )
    else:
        ub = unit_basis if unit_basis is not None else (tiling.a1, tiling.a2)
        T = triangular_network_tensor(*ub, k=1.0 if k_class is None else k_class,
                                      frame_x=n * ub[0] + m * ub[1])
        Yz = T["C22"] - T["C12"] ** 2 / T["C11"]  # axial modulus, free hoop, no twist
        ratios = dict(EA=EA / (2 * np.pi * R * Yz))
        if max(abs(T["C16"]), abs(T["C26"])) < 0.02 * T["C22"]:
            ratios.update(EI=EI / (np.pi * R**3 * Yz), GJ=GJ / (2 * np.pi * R**3 * T["C66"]))
    res = TubeResponse(
        lattice=lattice, n=n, m=m, chiral=g.chiral, helix_angle_deg=g.helix_angle_deg, rho=rho,
        R_nm=R_nm, length_nm=length_nm, free_length_nm=L * a_nm, gamma_nom=prm.gamma_nom(R_a),
        gamma_eff=float(Y * R_a**2 / kappa), Y_model=float(Y), scale_N_per_m=float(s),
        persistence_um=out["EI_Nm2"] / KB_T_298 * 1e6, ratios=ratios, **out,
        inputs=dict(a_nm=a_nm, h_nm=h_nm, E_GPa=E_GPa, strain=strain, nu_model=float(nu),
                    strained_basis=unit_basis is not None, k_class=k_class),
    )
    if k_class is not None and min(k_class) < 0.1:
        res.notes.append(
            f"the contact-derived bond stiffnesses {tuple(round(v, 2) for v in k_class)} leave a "
            f"lattice direction almost unloaded: a central-force triangular network is a mechanism "
            f"there (hinges only), so these rigidities are unreliable")
    if min(EA, EI, GJ) <= 0:
        res.notes.append("negative stiffness: the relaxed network is unstable under this load")
    if res.gamma_eff < 50:
        res.notes.append(
            f"gamma_eff = {res.gamma_eff:.0f} (wall {h_nm:.1f} nm on radius {R_nm:.1f} nm): the "
            f"wall is too thick for the thin-shell calibration; treat the numbers as a lower "
            f"bound on the stiffness of a solid rod and rely on ratios, not absolute values")
    if Cn < 8:
        res.notes.append(
            f"only {Cn:.1f} lattice constants around: thin-shell formulas are off by 10-50 % "
            f"here (see examples/tube_small_circumference.py); the discrete model is the "
            f"reference")
    if buckling:
        say("Compressing")
        steps = np.linspace(0.0, max_compression, 21)[1:] * L
        c = drive_tube(model, prm, X, "push", -steps, perturb=1e-4, stop_at_drop=0.1)
        d = c.first_force_drop()
        Fcl = 2 * np.pi * R * 2 * np.sqrt(Y * kappa) / R  # classical axial buckling load
        unit = s * a_m * 1e9  # model force -> nN
        res.buckling = dict(
            drop_strain=abs(d[0]) / L, drop_force_nN=abs(d[1]) * unit,
            classical_force_nN=Fcl * unit, max_strain=max_compression,
            drop_over_classical=abs(d[1]) / Fcl if d[1] == d[1] else float("nan"),
        )
    return res

