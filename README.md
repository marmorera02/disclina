# Disclina: capsid mechanics from structure

Disclina turns a deposited icosahedral capsid structure into an elastic-shell model on the lattice its
proteins occupy, and predicts how faceted the capsid is, how much a minor protein stiffens it, and where
the load goes. It reads the PDB entry, rebuilds the 60-fold shell, finds the Caspar–Klug or Archimedean
(kagome) lattice and its handedness, measures each protein's stiffness from the coordinates, and relaxes
the shell. Everything runs on an ordinary multi-core CPU without a GPU: about four minutes per capsid
from PDB id to prediction, including the simulated indentation. It describes the mechanics of the protein shell only and makes no statement
about infectivity or host range.

## Getting started

    git clone https://github.com/marmorera02/disclina
    cd disclina
    uv sync                      # Python 3.11 or newer; uv from https://docs.astral.sh/uv/
    uv run disclina gui          # opens the interface in your browser

The interface takes whatever you have and returns the results an experiment would show:

| You have | What to do | Time |
|---|---|---|
| A known capsid or virus | Type a virus or protein name, UniProt accession or PDB id and pick the entry | about 4 min |
| Your own cryo-EM model | Upload the mmCIF or PDB file with the 60 icosahedral copies (the biological assembly) | about 4 min |
| Only size and stiffness | "Describe a capsid": lattice and T, radius, wall thickness, and a Young's modulus or a measured spring constant | about 1 min |

You get the faceting ζ, the AFM spring constant in N/m, the stiffening by the minor protein with its
range, the expected force curve in nN against nm, and a rotatable 3D view (deposited structure,
predicted shape, protein lattice, load under the tip). The result page can be saved as one `.html` file
that works offline, so it can be sent to a colleague. Everything runs on your own computer.

The same from the command line:

    uv run disclina search lambda
    uv run disclina predict 7VIK --html lambda.html --json lambda.json
    uv run disclina predict --lattice kagome --T 7 --R 30 --h 2 --rho 0.9 --E 0.9

```
7VIK: Asymmetric unit of cryoEM structure of bacteriophage lambda capsid at 3.76 Angstrom
  lattice kagome (h,k)=(2, 1)  T=7  radius 29.7 nm  wall 2.03 nm  gamma 2287
  Faceting zeta: 0.139 [0.139 - 0.139]  (deposited structure: 0.104)
  AFM spring constant (3-fold axis): 0.104 N/m  [E = 0.88 GPa: measured E of lambda (same entry); ...]
  without the minor protein: 0.0669 N/m  -> stiffening x1.63 (range 1.39 - 2.21)
```

and from Python:

```python
from disclina.predict import predict

rep = predict("7VIK")                      # a PDB id or a path to your own .cif / .pdb
print(rep.summary())
rep.save_html("lambda.html")               # report page with the 3D view

rep = predict(design=dict(lattice="kagome", T=7, R_nm=30, h_nm=2.0, rho=0.9, E_GPa=0.9))
rep["stiffness"]["ratio"]                  # stiffening by the minor protein, with its range

from disclina import refdata
refdata.load().suggest("6CGR", blind=True) # constants for a capsid, with their source and tier
```

When a measurement of the capsid's stiffness exists (in the reference database, or entered as `--k` in
N/m), the absolute spring constant follows it; otherwise a typical capsid modulus is used and the range
of possible values is shown. The stiffening ratio does not depend on that choice.

## Method

| Step | What happens | Code |
|---|---|---|
| Rebuild | Asymmetric unit copied 60 times with its symmetry operators; centre and orientation recovered from the cryo-EM map box when the deposited operators are missing | `capsid/pipeline.py` |
| Lattice | Every (h,k) with T = h² + hk + k² laid over the shell on the Caspar–Klug and the kagome lattice; the best fit, with handedness, wins | `capsid/pipeline.py`, `geometry/tilings.py`, `geometry/icosa.py` |
| Slenderness | Radius and wall thickness (radial spread of the Cα atoms, or measured along the local surface normal at the face centres) give the Föppl–von Kármán number γ | `capsid/pipeline.py` |
| Shell model | Triangulated network of springs and hinges with pressure and optional internal support, minimised in double precision with JAX | `energy/`, `solve/minimize.py` |
| Shape | Faceting ζ fitted from the l = 6 icosahedral invariant, measured identically on model and deposited structure | `capsid/model.py`, `analysis/observables.py` |
| Two-protein mechanics | Species on the faces of the lattice, homogenised moduli, simulated AFM indentation with a Newton–Krylov solver and failure read as the first force drop | `energy/assign.py`, `solve/homogenize.py`, `solve/indent.py` |
| Minor-protein stiffness | Per-tile elastic networks on the atoms give the stiffness ratio ρ directly from the structure | `capsid/enm.py` |
| Interfaces | Buried surface area between protein types, split into inside and between capsomers | `capsid/interfaces.py` |
| Tile and glue | Protein tiles joined by Morse-bond glue, tiles removable (for example the 12 pentons) | `energy/glue.py`, `geometry/variants.py` |
| Reference data | Published capsid constants by protein, with source and verification level, train and test split by protein family | `refdata/` |

## Results

Every test below was fixed in advance: the model and the scoring rule were frozen before the held-out
values were looked at.

**Faceting of unseen capsids.** For 101 capsids of 101 virus species that were never used to build the
model, the predicted faceting has a mean error of 0.021 in ζ and a rank correlation of 0.76 with the
measured value (assigning the average gives 0.040). With the local-normal thickness estimator the same
set gives an error of 0.021 and a rank correlation of 0.81.

**Faceting across protein families.** Holding out one protein family at a time (210 capsids, 67
families), the model reaches a mean error of 0.023 and a rank correlation of 0.79. Predictors that use
no mechanics do worse: a constant 0.039, the triangulation number T alone 0.033, radius with T and
support 0.027. The model also places more capsids within the scatter between repeated structures of the
same virus (0.01): 35 % against 20 % for the best of these. On 110 capsids of 35 families kept apart
from every calibration, the error is 0.025 and the rank correlation 0.71.

**Stiffening by a minor protein.** For phage λ, the stiffening by the decoration protein gpD is predicted
at 1.65 (range 1.35 to 2.07) from a stiffness ratio measured on the structure, against 1.67 and 1.82
measured by atomic force microscopy in two laboratories.

**Immature and mature capsids.** Across 7 groups of procapsid and mature structures (28 entries), the
model makes the mature capsid the more faceted one in all 6 groups where the change can be measured.

**Scaling and load sharing.** The buckling threshold of kagome, snub and 3.12.12 shells collapses onto
the homogenised Föppl–von Kármán number as shells grow (residual spread falling as roughly T^-0.8 for
kagome). On kagome capsids, the share of the peak strain carried by the connecting proteins varies from
0.2 to 0.7 as their stiffness varies 25-fold. In the chiral snub lattice, hexamers rotate coherently
under pressure with a sign set by the stiffness ratio, and the effect vanishes in the achiral lattices.

**Control.** The buckling threshold of a single disclination in a planar disk is 145 (N = 20), against
the published value of about 154.

**Reference database.** 302 proteins, 292 measurement records and 106 interface estimates from 14
sources: AFM spring constants and breaking forces for phage λ, HSV-1, the minute virus of mice and
others, the stretching and bending constants of the HSV-1 shell, and the simulated stiffness of 35
capsids. Capsids that share a protein share its entries, and `suggest(..., blind=True)` keeps the
evidence for a capsid out of its own prediction.

**Compute cost.** About four minutes per capsid end to end on 8 cores, of which two are lattice
detection and the rest the indentation runs; a capsid described by its size takes about a minute.
Relaxing a shell for its shape takes seconds. 186 fast tests run in under a minute.

## What it is good for

- **A reference for new structures.** For any capsid it states how faceted the shell should be given its
  size, wall and support, so that capsids that stand out can be singled out.
- **Planning minor-protein experiments.** It turns "how much should this protein stiffen the capsid"
  into a ratio with a range and shows where the extra load goes, so that mutant series can be designed.
- **Comparing states of one virus.** It orders procapsid, mature and filled capsids by faceting.
- **Comparing lattices on paper.** Lattice, size and subunit stiffness ratio are parameters, so
  engineered cages, including chiral lattices, can be compared before building them.
- **Choosing where to spend heavier simulation.** The load map and the buried interface areas point to
  the connections worth simulating in atomic detail.

## Tools

| Command | Purpose |
|---|---|
| `uv run disclina gui` | Browser interface: search, upload or describe a capsid, view results |
| `uv run disclina predict PDB [--html f.html]` | Prediction for one capsid from the command line |
| `uv run disclina search TEXT` | Find capsid entries by virus, protein, accession or PDB id |
| `uv run python examples/profile_demo.py PDB [PDB ...]` | Raw profile of one or more capsids in model units |
| `uv run python examples/lambda_afm.py` | Simulated AFM indentation of phage λ with and without gpD |
| `uv run python examples/hsv1_penton_removal.py` | HSV-1 indentation with the pentons removed |
| `uv run python examples/interfaces.py [--tiles] PDB ...` | Buried interface areas between proteins |
| `uv run python examples/buckling_collapse.py T [fine]` | Buckling scan and collapse onto the effective γ |
| `uv run python examples/hexamer_rotation.py [b]` | Hexamer rotation under pressure in chiral lattices |
| `uv run python examples/disk_disclination.py [N ...]` | Buckling of a single disclination in a planar disk |
| `uv run pytest -m "not slow"` | Fast test suite |

Structures are downloaded from the PDB on first use.

## License

Source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): free for research,
teaching, personal use and non-profit organisations. **Commercial use needs a separate license**; please
contact marmorera@gmail.com. Ownership, contributions and commercial rights are set out in
[ADDITIONAL_TERMS.md](ADDITIONAL_TERMS.md) and [CONTRIBUTING.md](CONTRIBUTING.md). To cite Disclina, see
[CITATION.cff](CITATION.cff).

Data and third-party components: [THIRD_PARTY.md](THIRD_PARTY.md).

Required Notice: Copyright (c) 2026 Christoph Deuel, Wittenbach Switzerland
