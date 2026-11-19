# Disclina: capsid mechanics from structure

Disclina turns a deposited icosahedral capsid structure into an elastic-shell model on the lattice its
proteins occupy, and predicts how faceted the capsid is, how much a minor protein stiffens it, and where
the load goes. It reads the PDB entry, rebuilds the 60-fold shell, finds the Caspar–Klug or Archimedean
(kagome) lattice and its handedness, measures each protein's stiffness from the coordinates, and relaxes
the shell. Everything runs on an ordinary multi-core CPU without a GPU: about four minutes per capsid
from PDB id to prediction, including the simulated indentation. It describes the mechanics of the protein shell only and makes no statement
about infectivity or host range.

The same machinery reads helical filaments (flagella, pili, actin, nanotubes): from a deposited structure
it returns bending, stretching and torsional rigidity, the persistence length and the contact that gives
first, in seconds (see *Filaments, tubes and helices*).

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

## Filaments, tubes and helices

Capsids close a lattice into a sphere; flagella, pili, actin and nanotubes close it into a tube.
Disclina handles both. Give it a deposited helical structure and it returns what a bending, stretching
or twisting experiment would measure:

    uv run disclina helix 6BNO --rigid

```
6BNO: Structure of bare actin filament
  rigid-body contact network: 13 subunits, 23 contacts in 2 symmetry classes, radius 1.59 nm, length 34 nm
  EI / (EA r^2) = 0.592 (0.25 solid rod, 0.5 thin ring);  GJ / EI = 0.51
  most loaded contact over the mean (pull / bend / twist): 1.9 / 1.8 / 1.2  (the contact that gives first)
  with a unit spring of 7.27 N/m (B-factor calibration at 8 A): EA 142 nN, EI 2.12e-25 N m^2,
    GJ 1.08e-25 N m^2, persistence length 51.5 um
  band over the spring's interquartile range: EI 1.8e-25 to 4.2e-25 N m^2, EA 120 to 283 nN
```

**How it works.** Every subunit is a rigid body with six degrees of freedom, and every pair of touching
subunits gets the 12 x 12 stiffness measured on its atoms (stretch, shear, bend and torsion of the
contact, from a clamped-boundary elastic network of the two chains). A short model is lengthened by its
own screw symmetry, measured and refined on the coordinates until it reproduces the deposited chains;
the filament is clamped at one end and pulled, bent and twisted at the other. No lattice has to be
assumed, so it works for thin-walled tubes, thick filaments and solid rods alike, in about a second.
The ratios EI / (EA r²) and GJ / EI need no input at all. Absolute values use a unit spring calibrated
to the deposited B-factors of 40 room-temperature X-ray structures (median 10.5 kcal/mol/Å² = 7.3 N/m
at the 8 Å contact cutoff, interquartile range 8.8 to 21; tabulated for 7, 8 and 10 Å in `refdata/`)
and printed with its band. `--k-unit` sets your own value, `--ratios-only` drops the absolute scale.

**Where it gives first.** The output names the most loaded contact under pull, bend and twist, and
removes contacts one at a time, re-solving each time, to give the failure load in units of the rupture
force of one contact. Filaments held together by few contacts (a single string of subunits, rings
stacked with weak links, a curved segment) are flagged with the likely reason.

```python
from disclina.helix import predict_rigid

r = predict_rigid("6BNO")                 # a PDB id with helical symmetry
r.si["EI_Nm2"], r.si["GJ_Nm2"], r.si["persistence_um"]
r.ratios["EI_over_EAr2"], r.si_band       # structure-only ratio; absolute values with their band
r.load_sharing, r.strength_fc             # first contact to give; failure load in units of f_c
```

### Rolled lattices: tubes and helical shells

A tube is the same planar tiling rolled along a chiral vector (n, m) instead of folded onto an
icosahedron, so the two-protein lattices, the stiffness rules and the solvers carry over unchanged.
(n, 0) and (n, n) are achiral, any other (n, m) is a helical lattice (TMV, filamentous phages,
flagellar filaments, microtubules). The ends are clamped rings, and the tube is pulled, twisted, bent,
compressed or pressed from the side:

    uv run disclina tube --lattice kagome --n 12 --m 3 --length 200 --a 5 --h 2 --E 1 --rho 0.9
    uv run disclina tube --lattice triangular --n 40 --length 300 --a 4 --h 1 --buckling

```python
from disclina.tubes import tube_response

r = tube_response("kagome", n=12, m=3, length_nm=150, a_nm=5.0, h_nm=2.0, E_GPa=1.0, rho=0.9)
r.EA_N, r.EI_Nm2, r.GJ_Nm2, r.persistence_um      # axial, bending, torsional rigidity
r.gamma_nom, r.gamma_eff                           # both stored; compare lattices by gamma_eff
```

`uv run disclina helix PDB` (without `--rigid`) reads a helical assembly, finds the subunit lattice,
its chiral vector (n, m), radius and wall, rolls the measured lattice into a shell and returns the
same rigidities. Real lattices are distorted: across 161 EMDB helical structures with a recoverable
lattice, the median second lattice vector is 1.2 times the first at an angle of 79°, and only 14 are
hexagonal-like, so Disclina rolls the measured lattice, not an ideal one. An oblique lattice makes a
tube twist when it is stretched (a closed-form prediction from the anisotropic shell, reproduced to
1 to 6 %). Tubes only a few subunits around are not described by thin-shell formulas (bending
rigidity is 54 % of the formula at 3 subunits, 90 % at 6, 98 % at 12:
`examples/tube_small_circumference.py`); the discrete model covers that range. Lower-level control
(`solve/loads.py`): `drive_tube(model, params, X, "pull" | "twist" | "bend", ...)` prescribes one
end-ring coordinate and relaxes the rest, so a stretch of a helical tube is free to twist;
`indent(..., axis=[1, 0, 0])` presses on a tube lying on the substrate.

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
| Helical lattice | Subunit lattice, chiral vector (n, m) and screw symmetry recovered from the coordinates; oblique lattices rolled as measured | `capsid/helical.py`, `geometry/tube.py`, `helix.py` |
| Filament contact network | Subunits as rigid bodies, a 12 x 12 stiffness per touching pair from the atoms, clamped-end pull, bend and twist, contact loads and progressive failure | `rigid.py`, `capsid/enm.py` |
| Spring calibration | Unit spring of the C-alpha network fitted to X-ray B-factors, tabulated per contact cutoff | `capsid/enm.py`, `refdata/` |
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

**Filaments.** Point bodies on a rolled triangular lattice reproduce thin-shell theory with no shell in
the model (EA to 0.4 %, EI / (EA r²) = 0.5, GJ / EI = 3/4), and a bar of point bodies gives the textbook EA
and EI to 10⁻⁶. For bare F-actin, with no parameter fitted to any filament, the predicted bending rigidity
(EI 0.8 to 2.1 × 10⁻²⁵ N m² for two deposited structures) and torsional rigidity (GJ 0.5 to 1.1 × 10⁻²⁵)
fall within a factor of 3 of the published measurements (EI 6.0, 7.3 and 8 × 10⁻²⁶ N m²; GJ 2.8, 8.0 and
8.5 × 10⁻²⁶ N m²; Yasuda 1996, Gittes 1993, Pänke 2001, Tsuda 1996), a tolerance set before the run. Over
95 helical structures the ratio EI / (EA r²) changes by a median 22 % when the contact cutoff or
the anchor distance of the pair probe is varied, and with the spring calibrated per cutoff the absolute
rigidity of well-connected filaments stays within about ±25 % between cutoffs of 7 and 10 Å.

**Reference database.** 302 proteins, 292 measurement records and 106 interface estimates from 14
sources: AFM spring constants and breaking forces for phage λ, HSV-1, the minute virus of mice and
others, the stretching and bending constants of the HSV-1 shell, and the simulated stiffness of 35
capsids. Capsids that share a protein share its entries, and `suggest(..., blind=True)` keeps the
evidence for a capsid out of its own prediction.

**Compute cost.** About four minutes per capsid end to end on 8 cores, of which two are lattice
detection and the rest the indentation runs; a capsid described by its size takes about a minute.
Relaxing a shell for its shape takes seconds. 303 fast tests run in a few minutes.

## What it is good for

- **A reference for new structures.** For any capsid it states how faceted the shell should be given its
  size, wall and support, so that capsids that stand out can be singled out.
- **Planning minor-protein experiments.** It turns "how much should this protein stiffen the capsid"
  into a ratio with a range and shows where the extra load goes, so that mutant series can be designed.
- **Comparing states of one virus.** It orders procapsid, mature and filled capsids by faceting.
- **Comparing lattices on paper.** Lattice, size and subunit stiffness ratio are parameters, so
  engineered cages, including chiral lattices, can be compared before building them.
- **Filament mechanics from a structure.** Bending and torsional rigidity, persistence length and the
  first contact to give for an actin filament, flagellum, pilus or nanotube, so that states, mutants and
  families can be compared on one scale.
- **Choosing where to spend heavier simulation.** The load map and the buried interface areas point to
  the connections worth simulating in atomic detail.

## Tools

| Command | Purpose |
|---|---|
| `uv run disclina gui` | Browser interface: search, upload or describe a capsid, view results |
| `uv run disclina predict PDB [--html f.html]` | Prediction for one capsid from the command line |
| `uv run disclina search TEXT` | Find capsid entries by virus, protein, accession or PDB id |
| `uv run disclina tube --lattice L --n N --m M` | Rigidities, persistence length and buckling of a rolled lattice (tube, helix) |
| `uv run disclina helix PDB` | Lattice, (n, m) and tube rigidities of a helical assembly from its structure |
| `uv run disclina helix PDB --rigid` | Rigid-body contact network: EA, EI, GJ, persistence length and failure of a filament of any width (`--k-unit`, `--ratios-only`) |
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
