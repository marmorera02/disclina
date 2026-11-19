# Data and third-party components

Disclina's own code is under the PolyForm Noncommercial License (LICENSE.md) with the terms in
ADDITIONAL_TERMS.md. The following parts come from others and keep their own terms. Please cite them
when you publish results that use them.

## Data in this repository

| Files | Source | Terms |
|---|---|---|
| `src/disclina/refdata/data/*.json` (measurement records, constants, interface estimates) | Numbers taken from the publications named in `sources.json`, each with a verification level. Interface areas are computed here from deposited coordinates | Facts reported in the cited papers; cite the original papers |
| `src/disclina/refdata/data/cieplak2013_rows.json` | Tables 1 and 2 of Cieplak & Robbins, PLoS ONE 8, e63640 (2013) | Published results; cite the paper |
| Protein names, organisms and families in `proteins.json` | [UniProt](https://www.uniprot.org/) | CC BY 4.0 |
| Entity and entry information in `pdb_index.json` | [RCSB Protein Data Bank](https://www.rcsb.org/) | CC0 |
| Unit-spring calibration in `constants.json` (`enm_unit_spring_*`) | Computed here from the B-factors of 40 X-ray structures of the [RCSB Protein Data Bank](https://www.rcsb.org/) (high-resolution, single chain, 288 to 300 K) | CC0 (inputs); computed values are ours |

## Data downloaded when needed (not included)

| What | Source |
|---|---|
| Atomic structures of capsids and helical filaments (`capsid/pipeline.py`, `helix.py`, cached in `data/structures/`), and EMDB helical parameters of the filament entries | RCSB PDB (CC0), [EMDB](https://www.ebi.ac.uk/emdb/) (CC0) |

## Methods and reference values used in the code

Föppl–von Kármán buckling of icosahedral shells (Lidmar, Mirny & Nelson, Phys. Rev. E 68, 051910, 2003;
Seung & Nelson, Phys. Rev. A 38, 1005, 1988); Archimedean lattices of capsids (Twarock & Luque, Nat.
Commun. 10, 4414, 2019); AFM stiffness and breaking force of phage λ and HSV-1 (Sae-Ueng et al., Nucleic
Acids Res. 42, 9096, 2014; Klug, Roos & Wuite, Phys. Rev. Lett. 109, 168104, 2012); coarse-grained
nanoindentation of 35 capsids (Cieplak & Robbins, PLoS ONE 8, e63640, 2013); thin-shell finite-element
estimates of capsid moduli (Gibbons & Klug, Phys. Rev. E 75, 031901, 2007).

## Python packages (installed separately, not included)

| Package | License |
|---|---|
| NumPy | BSD-3-Clause (with 0BSD, MIT, Zlib, CC0-1.0 components) |
| SciPy, pandas, joblib | BSD-3-Clause |
| JAX / jaxlib, PyArrow | Apache-2.0 |
| gemmi | MPL-2.0 |
| matplotlib | Python Software Foundation License |
| meshio, PyVista | MIT |

None of these restricts how Disclina itself is licensed.
