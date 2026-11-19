"""Physical parameters and species -> edge / dihedral stiffness rules."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..geometry.triangulate import LARGE, SMALL, SPOKE_EDGE, VOID, Shell


@dataclass(frozen=True)
class Params:
    """Physical parameters in units a = 1, k_large = 1.

    rho      = k_small / k_large
    rho_bend = kappa_small / kappa_large; None means "unknown, tie to rho"
    rho_void = k_void / k_large; required for lattices with a void species
    kappa_void_reg: void bending stiffness relative to kappa_large (regularisation)
    """

    rho: float = 1.0
    rho_bend: float | None = None
    rho_void: float | None = None
    kappa_large: float = 1.0
    p: float = 0.0
    k_large: float = 1.0
    kappa_void_reg: float = 1e-8
    c0: float = 0.0  # spontaneous curvature: 0 = flat-preferring hinges, 1 = sphere-preferring
    # relative stretching stiffness of the three bond direction classes of a triangular tube
    # (a1, a2, a2 - a1); from structure contacts (`helix.py`), mean 1. None = all equal.
    k_class: tuple | None = None

    @property
    def rho_bend_eff(self) -> float:
        return self.rho if self.rho_bend is None else self.rho_bend

    def gamma_nom(self, R0: float) -> float:
        """Nominal Foppl-von Karman number from the large species (triangular-lattice relation)."""
        return 4.0 / 3.0 * self.k_large * R0**2 / self.kappa_large

    def p_tilde(self, R0: float) -> float:
        return self.p * R0**3 / self.kappa_large

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rho_bend_eff"] = self.rho_bend_eff
        return d

    @classmethod
    def from_dimensionless(
        cls, gamma_nom: float, R0: float, rho: float = 1.0, p_tilde: float = 0.0, **kw
    ) -> Params:
        k_large = kw.pop("k_large", 1.0)
        kappa = 4.0 / 3.0 * k_large * R0**2 / gamma_nom
        return cls(rho=rho, kappa_large=kappa, p=p_tilde * kappa / R0**3, k_large=k_large, **kw)


def species_stiffness(shell: Shell, params: Params) -> tuple[np.ndarray, np.ndarray]:
    """Per-species (k_s, kappa_s), each of length 3 indexed by LARGE, SMALL, VOID."""
    if shell.has_species(VOID) and params.rho_void is None:
        raise ValueError(f"{shell.meta['lattice']} has a void species: set Params.rho_void")
    k = np.zeros(3)
    kap = np.zeros(3)
    k[LARGE] = params.k_large
    k[SMALL] = params.rho * params.k_large
    k[VOID] = (params.rho_void or 0.0) * params.k_large
    kap[LARGE] = params.kappa_large
    kap[SMALL] = params.rho_bend_eff * params.kappa_large
    kap[VOID] = params.kappa_void_reg * params.kappa_large
    return k, kap


def edge_stiffness(shell: Shell, params: Params) -> np.ndarray:
    """Spokes take the stiffness of their polygon; tiling edges average the two sides. A free rim
    edge of an open shell has a polygon on one side only and takes half its stiffness (the other
    side is empty), the same rule that gives every polygon an equal share of its edges."""
    k_s, _ = species_stiffness(shell, params)
    ks = k_s[shell.edge_species]
    k = np.where(shell.edge_kind == SPOKE_EDGE, ks[:, 0], 0.5 * (ks[:, 0] + ks[:, 1]))
    k = np.where(shell.edge_is_boundary, 0.5 * ks[:, 0], k)
    if params.k_class is not None:
        if shell.edge_class is None:
            raise ValueError("k_class needs a triangular tube (bond direction classes)")
        rel = np.asarray(params.k_class, float)
        k = np.where(shell.edge_class >= 0, k * rel[np.maximum(shell.edge_class, 0)], k)
    return k


def dihedral_stiffness(shell: Shell, params: Params) -> np.ndarray:
    """Inside a polygon: its kappa. Across a tiling edge: series rule 2ab / (a + b)."""
    _, kap_s = species_stiffness(shell, params)
    sp = shell.edge_species[shell.dihedral_edge]
    a, b = kap_s[sp[:, 0]], kap_s[sp[:, 1]]
    spoke = shell.edge_kind[shell.dihedral_edge] == SPOKE_EDGE
    return np.where(spoke, a, 2.0 * a * b / (a + b))
