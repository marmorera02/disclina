"""Buried interface areas between protein classes for a list of capsid entries.

Usage: python -m uv run python examples/interfaces.py [--tiles] PDB [PDB ...]
Writes data/interfaces/<PDB>.json (geometric measurement; no energy fitted to anything).
`--tiles` also runs lattice detection to split contacts into intra-tile / inter-tile (slow).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def one(pdb: str, tiles: bool):
    from disclina.capsid.interfaces import chain_atoms, interface_table
    from disclina.capsid.pipeline import (
        _tile_fill,
        classify_entities,
        detect_lattice,
        fetch,
        load,
    )
    from disclina.geometry.icosa import fold

    t0 = time.perf_counter()
    cap = load(pdb)
    classify_entities(cap)
    tile2 = None
    lattice_info = None
    if tiles:
        cap = detect_lattice(cap)
        g = fold("kagome" if cap.lattice == "kagome" else "honeycomb", *cap.hk)
        _, _, tile = _tile_fill(cap, g, set(cap.minor))
        tile2 = tile.reshape(len(cap.rots), len(cap.chain_ca))
        lattice_info = dict(lattice=cap.lattice, hk=list(cap.hk))
    atoms = chain_atoms(fetch(pdb), cap)
    classes = [cap.entity_desc[e] for e in cap.chain_entity]
    table = interface_table(cap, atoms, classes, tile2)
    r = np.linalg.norm(cap.expanded(np.array(cap.chain_entity) == cap.major), axis=1)
    out = dict(pdb=pdb.upper(), title=cap.title, T=cap.T, major=cap.entity_desc[cap.major],
               R_median_A=float(np.median(r)), lattice=lattice_info,
               n_chains_asu=len(cap.chain_ca), interfaces=table,
               seconds=time.perf_counter() - t0)
    d = ROOT / "data" / "interfaces"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{pdb.upper()}.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    args = sys.argv[1:]
    tiles = "--tiles" in args
    for pdb in [a for a in args if not a.startswith("--")]:
        try:
            o = one(pdb, tiles)
            print(f"{pdb}: {len(o['interfaces'])} interface classes in {o['seconds']:.0f}s")
            for k, v in sorted(o["interfaces"].items(), key=lambda kv: -kv[1]["bsa_mean_A2"])[:6]:
                print(f"   {k[:70]:70s} n={v['n_contacts_asu']:4d} BSA {v['bsa_mean_A2']:7.0f} A2 "
                      f"apolar {v['apolar_fraction']:.2f} dG "
                      f"{v['dG_hydrophobic_kJmol'][0]:.0f}..{v['dG_hydrophobic_kJmol'][1]:.0f} kJ/mol")
        except Exception as e:  # noqa: BLE001
            print(f"{pdb}: FAILED {str(e)[:150]}")


if __name__ == "__main__":
    main()
