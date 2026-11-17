"""Buried interface areas between protein types of a capsid, from all-atom coordinates.

For every chain of the asymmetric unit, all contacting chains among the 60 icosahedral copies
are found; for each contacting pair the buried solvent-accessible surface area
    BSA = SASA(A) + SASA(B) - SASA(A+B)
is computed (Shrake-Rupley, probe 1.4 A, heavy atoms only, element radii C 1.70, N 1.55,
O 1.52, S 1.80 A) and split into apolar (C, S) and polar (N, O) parts. Pairs are grouped by the
entity classes of the two chains and, when a tile assignment is supplied, into intra-tile
(inside one capsomer) and inter-tile (between capsomers, the contacts that play the role of the
"glue" in the tile-and-glue model).

This is a geometric measurement, not an energy. `hydrophobic_energy_range` turns the apolar
buried area into a rough free-energy range with the empirical 15-25 cal/mol/A^2 band (see
refdata); treat the result as an order-of-magnitude estimate.
"""

from __future__ import annotations

import gemmi
import numpy as np
from scipy.spatial import cKDTree

RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90, "P": 1.80}
PROBE = 1.4
APOLAR = {"C", "S", "SE"}


def _sphere_points(n: int = 92) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


_PTS = _sphere_points()


def sasa_per_atom(xyz: np.ndarray, rad: np.ndarray, subset: np.ndarray | None = None
                  ) -> np.ndarray:
    """Shrake-Rupley accessible area (A^2) of each atom (or of `subset` indices only)."""
    r = rad + PROBE
    tree = cKDTree(xyz)
    idx = np.arange(len(xyz)) if subset is None else subset
    out = np.zeros(len(idx))
    for n, i in enumerate(idx):
        pts = xyz[i] + r[i] * _PTS
        nb = [j for j in tree.query_ball_point(xyz[i], r[i] + r.max()) if j != i]
        if nb:
            d = np.linalg.norm(pts[:, None, :] - xyz[nb][None, :, :], axis=2)
            free = np.all(d >= r[nb][None, :], axis=1)
        else:
            free = np.ones(len(pts), bool)
        out[n] = 4 * np.pi * r[i] ** 2 * free.mean()
    return out


def chain_atoms(pdb_path, cap) -> list[dict]:
    """Heavy atoms (centred coordinates, element, radius) of each asymmetric-unit chain, in the
    same order as `Capsid.chain_ca`. The chain order replicates pipeline.load (first residue
    with a CA defines a chain key); the centring offset is recovered from the first CA."""
    st = gemmi.read_structure(str(pdb_path))
    atoms: dict = {}
    first_ca = None
    for ch in st[0]:
        for res in ch:
            ca = res.find_atom("CA", "*")
            if ca is None:
                continue
            if first_ca is None:
                first_ca = np.array(ca.pos.tolist())
            key = (ch.name, res.subchain)
            for a in res:
                el = a.element.name.upper()
                if el in RADII:
                    atoms.setdefault(key, []).append((*a.pos.tolist(), el))
    keys = list(atoms)
    if len(keys) != len(cap.chain_ca):
        raise RuntimeError(f"chain count mismatch: {len(keys)} vs {len(cap.chain_ca)}")
    offset = first_ca - cap.chain_ca[0][0]
    out = []
    for key in keys:
        arr = atoms[key]
        xyz = np.array([[x, y, z] for x, y, z, _ in arr]).reshape(-1, 3) - offset
        el = np.array([e for *_, e in arr])
        out.append(dict(xyz=xyz, el=el, rad=np.array([RADII[e] for e in el])))
    return out


def pair_bsa(A: dict, B_xyz: np.ndarray, B: dict, cutoff: float = 5.0):
    """(total BSA, apolar BSA, n contacting atoms) of chains A and B (B pre-transformed)."""
    ta, tb = cKDTree(A["xyz"]), cKDTree(B_xyz)
    near_a = np.array([i for i, x in enumerate(ta.query_ball_tree(tb, cutoff)) if x], int)
    if len(near_a) == 0:
        return 0.0, 0.0, 0
    near_b = np.array([j for j, x in enumerate(tb.query_ball_tree(ta, cutoff)) if x], int)
    # accessibility of the interface atoms of each chain alone vs in the complex
    xyz_c = np.concatenate([A["xyz"], B_xyz])
    rad_c = np.concatenate([A["rad"], B["rad"]])
    alone_a = sasa_per_atom(A["xyz"], A["rad"], near_a)
    alone_b = sasa_per_atom(B_xyz, B["rad"], near_b)
    cplx = sasa_per_atom(xyz_c, rad_c, np.concatenate([near_a, len(A["xyz"]) + near_b]))
    d_a = alone_a - cplx[: len(near_a)]
    d_b = alone_b - cplx[len(near_a):]
    apolar = d_a[np.isin(A["el"][near_a], list(APOLAR))].sum() + \
        d_b[np.isin(B["el"][near_b], list(APOLAR))].sum()
    return float(d_a.sum() + d_b.sum()), float(apolar), int(len(near_a) + len(near_b))


def hydrophobic_energy_range(apolar_bsa: float) -> tuple[float, float]:
    """Rough free-energy range (kJ/mol, negative = favourable) from apolar buried area, using
    15-25 cal/mol/A^2 (see refdata constants). Order-of-magnitude only."""
    cal_to_kj = 4.184e-3
    return (-25.0 * apolar_bsa * cal_to_kj, -15.0 * apolar_bsa * cal_to_kj)


def interface_table(cap, atoms: list[dict], classes: list[str], tile2: np.ndarray | None = None,
                    contact_cutoff: float = 5.0) -> dict:
    """Pair statistics grouped by (class_i, class_j) and, if tile2 is given, intra/inter tile.

    classes[i] is the protein class of ASU chain i; tile2[op, chain] the tile id (or -1).
    Each unordered contact is counted once per ordered reference chain, so per-ASU totals are
    for the asymmetric unit; divide by the number of chains of a class for a per-chain value."""
    rots = cap.rots
    ident = int(np.argmin([np.linalg.norm(R - np.eye(3)) for R in rots]))
    n = len(atoms)
    out: dict = {}
    ca_trees = [cKDTree(c) for c in cap.chain_ca]
    for i in range(n):
        if not len(atoms[i]["xyz"]):
            continue
        for j in range(n):
            if not len(atoms[j]["xyz"]):
                continue
            for o, R in enumerate(rots):
                if i == j and o == ident:
                    continue
                # cheap prefilter on C-alpha positions before any all-atom work
                d_ca, _ = ca_trees[i].query(cap.chain_ca[j] @ R.T, distance_upper_bound=12.0)
                if not np.isfinite(d_ca).any():
                    continue
                Bxyz = atoms[j]["xyz"] @ R.T
                bsa, apol, nat = pair_bsa(atoms[i], Bxyz, atoms[j], contact_cutoff)
                if bsa < 50.0:  # ignore incidental contacts below 50 A^2
                    continue
                ci, cj = sorted((classes[i], classes[j]))
                kind = "all"
                if tile2 is not None:
                    ti, tj = tile2[ident, i], tile2[o, j]
                    kind = "unassigned" if min(ti, tj) < 0 else (
                        "intra_tile" if ti == tj else "inter_tile")
                nca = ca_trees[i].count_neighbors(cKDTree(cap.chain_ca[j] @ R.T), 8.0)
                d = out.setdefault((ci, cj, kind), dict(n=0, bsa=[], apolar=[], nca=[]))
                d["n"] += 1
                d["bsa"].append(bsa)
                d["apolar"].append(apol)
                d["nca"].append(nca)
    res = {}
    for (ci, cj, kind), d in out.items():
        b, a = np.array(d["bsa"]), np.array(d["apolar"])
        lo, hi = hydrophobic_energy_range(float(np.mean(a)))
        res[f"{ci}|{cj}|{kind}"] = dict(
            n_contacts_asu=d["n"], bsa_mean_A2=float(b.mean()), bsa_std_A2=float(b.std()),
            apolar_mean_A2=float(a.mean()), apolar_fraction=float(a.sum() / b.sum()),
            n_ca_contacts_8A_mean=float(np.mean(d["nca"])),
            dG_hydrophobic_kJmol=[lo, hi])
    return res
