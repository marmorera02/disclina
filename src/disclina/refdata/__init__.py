"""Reference database of capsid-protein mechanics and interface data.

Everything is stored as JSON in `refdata/data/` and every
number carries a source and a verification level:

    verbatim_table / verbatim_text   read by me from the article (table cell or running text)
    quoted_by_fetch_tool             quoted by a web-fetch summariser; not read from the PDF
    search_excerpt                   from a web-search result snippet; the paper was not obtained
    model_output                     output of a published model (not a measurement)
    computed_here                    calculated in this project from deposited coordinates
    derived / assumed                arithmetic on other entries / a modelling assumption

Lookup is by UniProt accession first (exact protein), then by shared Pfam/InterPro family, then by
generic ranges, and each answer says which tier it came from. Measurements are tied to a virus;
each virus has a train/test `split` (default `unassigned`). `measurements(purpose="fit")` returns
only train viruses and `purpose="test"` only test viruses, so a blind test cannot be fitted by
accident.

    from disclina import refdata
    db = refdata.load()
    db.measurements(virus="lambda", quantity="spring_constant")
    db.suggest("7VIK")            # educated-guess constants with provenance
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data"
VERIFICATION = ("verbatim_table", "verbatim_text", "quoted_by_fetch_tool", "search_excerpt",
                "model_output", "computed_here", "derived", "assumed")
SPLITS = ("train", "test", "unassigned")
UNITS = {"N/m", "nN", "GPa", "nm", "J", "1", "%", "MJ/mol", "kJ/mol", "pN nm", "cal/mol/A^2"}


def estimate_mechanics(R_nm: float, h_nm: float, k_N_per_m: float | None = None,
                       E_GPa: float | None = None, nu: float = 1 / 3,
                       inversion: str = "reissner") -> dict:
    """Thin-shell moduli from a spring constant or a Young's modulus.

    k -> E:  'reissner'  E = k R sqrt(12 (1 - nu^2)) / (8 h^2)   (linear point-load response)
             'alpha1'    E = k R / h^2   (the convention used by several AFM papers; it gives
                          ~2.4x larger E at nu = 1/3, which the AAV2 authors note overestimates)
    Then Y = E h (2D stretching modulus, N/m), kappa = E h^3 / (12 (1 - nu^2)) (J) and
    gamma = Y R^2 / kappa. The tile-network constants follow from the triangular-lattice relations
    used in the model: bond stiffness k_bond = (sqrt3 / 2) Y and hinge stiffness
    kappa_hinge = (2 / sqrt3) kappa."""
    R, h = R_nm * 1e-9, h_nm * 1e-9
    if E_GPa is None:
        if k_N_per_m is None:
            raise ValueError("give k_N_per_m or E_GPa")
        if inversion == "reissner":
            E = k_N_per_m * R * math.sqrt(12 * (1 - nu**2)) / (8 * h**2)
        elif inversion == "alpha1":
            E = k_N_per_m * R / h**2
        else:
            raise ValueError(inversion)
    else:
        E = E_GPa * 1e9
    Y = E * h
    kappa = E * h**3 / (12 * (1 - nu**2))
    kT = 4.14e-21  # J at 300 K
    return dict(E_GPa=E / 1e9, Y_N_per_m=Y, kappa_J=kappa, kappa_kT=kappa / kT,
                gamma=Y * R**2 / kappa, k_bond_N_per_m=math.sqrt(3) / 2 * Y,
                kappa_hinge_J=2 / math.sqrt(3) * kappa, nu=nu, inversion=inversion)


@dataclass
class RefDB:
    sources: dict
    constants: dict
    proteins: dict
    measurements_all: list
    qualitative: list
    glue_all: dict
    splits: dict
    pdb_index: dict

    # ---- proteins -------------------------------------------------------------------------
    def entities(self, pdb: str) -> list[dict]:
        return self.pdb_index.get(pdb.upper(), {}).get("entities", [])

    def proteins_for_pdb(self, pdb: str) -> list[dict]:
        return [self.proteins[a] for e in self.entities(pdb) for a in e["uniprot"]
                if a in self.proteins]

    def family_ids(self, uniprot: str) -> set[str]:
        return {f["id"] for f in self.proteins.get(uniprot, {}).get("families", [])
                if f["db"] == "Pfam"} or {f["id"] for f in
                                          self.proteins.get(uniprot, {}).get("families", [])}

    def related_proteins(self, uniprot: str) -> list[tuple[str, str]]:
        """(accession, tier) of proteins sharing this one's identity or family."""
        out = [(uniprot, "exact_protein")] if uniprot in self.proteins else []
        fam = self.family_ids(uniprot)
        for acc in self.proteins:
            if acc != uniprot and fam & self.family_ids(acc):
                out.append((acc, "same_family"))
        return out

    # ---- measurements ---------------------------------------------------------------------
    def measurements(self, virus=None, quantity=None, protein=None, state=None,
                     verification=None, purpose: str = "inspect") -> list[dict]:
        """Filter measurements. purpose: 'inspect' (all), 'fit' (train viruses only) or 'test'
        (test viruses only). Model-output records have no virus split restriction beyond this."""
        if purpose not in ("inspect", "fit", "test"):
            raise ValueError(purpose)
        out = []
        for m in self.measurements_all:
            if virus and m["virus"] != virus:
                continue
            if quantity and m["quantity"] != quantity:
                continue
            if protein and protein not in m["proteins"]:
                continue
            if state and state.lower() not in m["state"].lower():
                continue
            if verification and m["verification"] not in (
                    [verification] if isinstance(verification, str) else verification):
                continue
            sp = self.splits.get(m["virus"], {}).get("split", "unassigned")
            if purpose == "fit" and sp != "train":
                continue
            if purpose == "test" and sp != "test":
                continue
            out.append(m)
        return out

    # ---- glue -----------------------------------------------------------------------------
    def glue(self, protein_a=None, protein_b=None, kind=None, pdb=None) -> list[dict]:
        """Interface (glue) estimates; a protein pair matches in either order."""
        out = []
        for key, g in self.glue_all.items():
            if pdb and g["pdb"] != pdb.upper():
                continue
            if kind and g["kind"] != kind:
                continue
            pair = {g["protein_a"], g["protein_b"]}
            if protein_a and protein_a not in pair:
                continue
            if protein_b and protein_b not in pair:
                continue
            out.append(dict(g, key=key))
        return out

    # ---- educated guess for a capsid --------------------------------------------------------
    def suggest(self, pdb: str, R_nm: float | None = None, h_nm: float | None = None,
                blind: bool = False, exclude_viruses: tuple = ()) -> dict:
        """Educated-guess constants for a capsid entry, with provenance and tier.

        Tier order: a measurement on the same PDB entry (same structural state), then a measured
        spring constant / modulus of the same protein (possibly another state: check the
        `state` of the chosen record), then a model-based
        modulus of the same protein (Cieplak), then the same for a protein of the same Pfam
        family, then the generic range. Returns the chosen modulus, how it was obtained and
        every candidate considered, plus the glue estimates available for the entry.

        TARGET LEAKAGE: the evidence for a virus is often the very measurement a test scores
        against (lambda's AFM values). For any blind prediction pass `blind=True`, which drops the
        same-entry and same-protein tiers and keeps only other proteins of the same family and the
        generic range, and/or list the target virus in `exclude_viruses`."""
        majors = [p for p in self.proteins_for_pdb(pdb) if p["role"] == "major_capsid"]
        cands = []
        # a measurement made on the same structural state (same PDB entry) outranks everything
        for q, tag in (("youngs_modulus", "measured_E"), ("spring_constant", "measured_k")):
            for m in self.measurements(quantity=q):
                if pdb.upper() in m["pdb"]:
                    cands.append(dict(tier="same_entry", what=tag, protein=None,
                                      record=m["id"], virus=m["virus"], state=m["state"],
                                      value=m["value"], unit=m["unit"],
                                      verification=m["verification"], source=m["source"]))
        for p in majors:
            for acc, tier in self.related_proteins(p["uniprot"]):
                for q, tag in (("youngs_modulus", "measured_E"), ("spring_constant", "measured_k"),
                               ("model_youngs_modulus", "model_E"),
                               ("model_spring_constant", "model_k")):
                    for m in self.measurements(quantity=q, protein=acc):
                        cands.append(dict(tier=tier, what=tag, protein=acc, record=m["id"],
                                          virus=m["virus"], state=m["state"], value=m["value"],
                                          unit=m["unit"], verification=m["verification"],
                                          source=m["source"]))
        rank = {("same_entry", "measured_E"): -2, ("same_entry", "measured_k"): -1,
                ("exact_protein", "measured_E"): 0, ("exact_protein", "measured_k"): 1,
                ("exact_protein", "model_E"): 2, ("exact_protein", "model_k"): 3,
                ("same_family", "measured_E"): 4, ("same_family", "measured_k"): 5,
                ("same_family", "model_E"): 6, ("same_family", "model_k"): 7}
        own = {p["uniprot"] for p in majors}
        cands = [c for c in cands if c["virus"] not in exclude_viruses
                 and not (blind and (c["tier"] in ("same_entry", "exact_protein")
                                     or c["protein"] in own))]
        cands.sort(key=lambda c: rank[(c["tier"], c["what"])])
        lo, hi = self.constants["capsid_youngs_modulus_range"]["value"]
        chosen = cands[0] if cands else None
        if chosen is None:
            E, how = math.sqrt(lo * hi), "generic geometric mean of 0.14-2.8 GPa"
        elif chosen["what"] in ("measured_E", "model_E"):
            E, how = chosen["value"], f"{chosen['tier']} {chosen['what']}"
        else:
            how = f"{chosen['tier']} {chosen['what']}"
            E = None
        out = dict(pdb=pdb.upper(), major_proteins=[p["uniprot"] for p in majors],
                   chosen=chosen, how=how, candidates=cands, E_GPa=E,
                   E_range_GPa=[lo, hi],
                   glue=self.glue(pdb=pdb),
                   status="educated_guess: refine with measured data")
        if R_nm and h_nm:
            if E is None and chosen is not None:
                k = chosen["value"]
                out["mechanics"] = estimate_mechanics(R_nm, h_nm, k_N_per_m=k)
            elif E is not None:
                out["mechanics"] = estimate_mechanics(R_nm, h_nm, E_GPa=E)
        return out

    def validate(self) -> list[str]:
        """Consistency problems (empty list = fine)."""
        bad = []
        for m in self.measurements_all:
            if m["source"] not in self.sources:
                bad.append(f"measurement {m['id']}: unknown source {m['source']}")
            if m["verification"] not in VERIFICATION:
                bad.append(f"measurement {m['id']}: bad verification {m['verification']}")
            if m["unit"] not in UNITS:
                bad.append(f"measurement {m['id']}: unit {m['unit']}")
            if not isinstance(m["value"], (int, float)) or not math.isfinite(m["value"]):
                bad.append(f"measurement {m['id']}: non-finite value")
            if m["virus"] not in self.splits:
                bad.append(f"measurement {m['id']}: virus {m['virus']} has no split entry")
            for a in m["proteins"]:
                if a not in self.proteins:
                    bad.append(f"measurement {m['id']}: unknown protein {a}")
        for k, c in self.constants.items():
            if c["source"] not in self.sources or c["verification"] not in VERIFICATION:
                bad.append(f"constant {k}: bad source/verification")
        for v, s in self.splits.items():
            if s["split"] not in SPLITS:
                bad.append(f"split {v}: {s['split']}")
        return bad


@lru_cache(maxsize=1)
def load() -> RefDB:
    def j(name):
        return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))

    return RefDB(sources=j("sources"), constants=j("constants"), proteins=j("proteins"),
                 measurements_all=j("measurements"), qualitative=j("qualitative"),
                 glue_all=j("glue"), splits=j("splits"), pdb_index=j("pdb_index"))
