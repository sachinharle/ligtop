# ligtop

[![CI](https://github.com/sachinharle/ligtop/actions/workflows/publish.yml/badge.svg?branch=main)](https://github.com/sachinharle/ligtop/actions/workflows/publish.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/sachinharle/ligtop/badges/coverage.json)](https://github.com/sachinharle/ligtop/actions/workflows/publish.yml)
[![PyPI](https://img.shields.io/pypi/v/ligtop)](https://pypi.org/project/ligtop/)
[![Downloads](https://img.shields.io/pepy/dt/ligtop)](https://pepy.tech/projects/ligtop)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://github.com/sachinharle/ligtop/actions/workflows/publish.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25509121.svg)](https://doi.org/10.5281/zenodo.25509121)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Build protein–ligand GROMACS systems from a docked complex, with the ligand force field chosen by evidence
rather than habit.

`ligtop` parametrizes the ligand with up to three free force-field routes, scores each one, checks that the
conversion to GROMACS is exact, and writes a ready-to-run system: solvated, neutralized, with position
restraints, index groups, `.mdp` files and `run.sh`.

| Route | Protein | Ligand | Charges | Built with |
|---|---|---|---|---|
| `openff` | AMBER ff14SB | OpenFF Sage 2.3.0 | AM1-BCC (sqm) | OpenFF toolkit, openmmforcefields |
| `gaff2` | AMBER ff14SB | GAFF 2.11 | AM1-BCC (sqm) | AmberTools, openmmforcefields |
| `cgenff` | CHARMM36m | CGenFF (from CHARMM-GUI) | CGenFF, or your corrected `.str` | CHARMM-GUI PSF + toppar, ParmEd |

Water is TIP3P (CHARMM-modified TIP3P on the CHARMM route). Ions are Joung–Cheatham (AMBER) or CHARMM
SOD/CLA with their NBFIX terms.

## Install
```bash
git clone https://github.com/sachinharle/ligtop.git
cd ligtop
conda env create -f environment.yml
```
`ligtop.sh` runs the tool in that environment; there's nothing to activate. Set `LIGTOP_ENV` if the
environment lives somewhere else.

Or, into an environment you already have:
```bash
pip install ligtop
```
This installs the `ligtop` command and the pip-installable dependencies (OpenMM, RDKit, ParmEd, PDBFixer,
PROPKA). The `openff` and `gaff2` routes also need OpenFF toolkit, openmmforcefields and AmberTools, and
building systems needs GROMACS; all of these are conda-only, so for the full tool use `environment.yml`.
In the examples below, `ligtop` and `./ligtop.sh` are interchangeable.

## Tests
```bash
pip install -e ".[test]"
pytest
```
The tests use small synthetic inputs (a peptide, a toy CGenFF ethanol and a CHARMM-GUI-like folder built on
the fly), so they need only the pip dependencies. They cover input parsing, protein preparation and
protonation, scoring, the GROMACS topology edits, the report, the CGenFF route and every `ligtop fit` step.
They don't cover the OpenFF and GAFF2 routes or the GROMACS runs themselves (conda-only tools), nor the
CHARMM-GUI gap repair beyond its geometry helpers.

## Citing
Each GitHub release is archived on Zenodo with its own DOI; cite the version you used (see
[CITATION.cff](CITATION.cff), or "Cite this repository" on GitHub).

## Commands

### `build`: parametrize, compare, write GROMACS systems
```bash
./ligtop.sh build complex.pdb --ligand ligand.sdf -o out_dir
./ligtop.sh build complex.pdb -o out_dir                  # ligand taken from the PDB itself
```
| Option | Meaning |
|---|---|
| `--ligand LIG.sdf` | ligand with all hydrogens, docked pose; repeat for several ligands (an SDF may also hold several). Optional: without it the ligand is read from the complex PDB |
| `--ligand-resname RES` | only match ligands to HETATM groups with these residue names; repeatable |
| `--ligand-smiles [RES:]SMILES` | reference structure for a ligand read from the PDB: bond orders are copied from it rather than perceived; repeatable |
| `--ligand-charge [RES:]N` | net formal charge of a ligand read from the PDB (default 0); repeatable |
| `--charmm-gui ARCHIVE` | CHARMM-GUI `.tgz` or folder; adds the CGenFF route |
| `--cgenff-str FIXED.str` | overrides the archive's ligand charges/parameters |
| `--qm-opt [RES:]OPT.xyz` | QM-optimized ligand (same atom order) for the geometry test; `RES:` picks the ligand |
| `--qm-scan [RES:]SCAN.xyz:a,b,c,d` | QM relaxed torsion scan (each frame's comment holds `E <hartree>`), 1-based atoms; repeatable |
| `--protonation propka\|openmm\|charmm-gui` | PROPKA 3 pKa at `--ph` with the ligand present (default); OpenMM's fixed rules; or copy CHARMM-GUI's states so all routes match |
| `--sequence FULL.fasta` | model missing residues from the full sequence (PDBFixer), relaxed with the rest of the protein fixed |
| `--model-termini` | with `--sequence`, also build missing N/C-terminal tails (off by default: they are usually disordered) |
| `--caps gaps\|none` | unmodelled gaps get neutral ACE/NME caps (default) or charged termini |
| `--no-metals` | drop metal ions instead of keeping them |
| `--routes openff,gaff2,cgenff` | routes to try |
| `--build best\|all\|<routes>` | which routes to turn into GROMACS systems (default: the best) |
| `--ph 7.4 --pad 1.0 --box dodecahedron --conc 0.15 --temp 310.15 --md-ns 100` | system settings |
| `--run-em` | also run energy minimization as a final check |

The ligand SDF must have all hydrogens and the same pose as the PDB. Atom order may differ: atoms are matched
by position, and each SDF molecule is matched to the HETATM group at the same place. Different molecules that
share a residue name are renamed (`L01`, ...). Identical copies share one parameter set.

**Without an SDF.** `--ligand` may be left out, and then the ligand's chemistry is read from the complex PDB.
A PDB has elements and coordinates but no bond orders, so they are recovered: from `--ligand-smiles` if given,
else from CONECT records with the orders perceived from valences, else from distance-based bonding. The run
reports which route it took and the formula and net charge it arrived at — check them, because perception is a
guess, however good. Give `--ligand-smiles` whenever you know the compound: it is the only route that cannot
invent chemistry. Give `--ligand-charge` for an ionised ligand. Two caveats: a PDB without hydrogens has them
added geometrically, so the protonation state is an assumption; and stereocentres come from the coordinates,
so a pose docked with the wrong stereochemistry is reproduced faithfully. With several candidate HETATM groups
of different residue names, ligtop stops and asks for `--ligand-resname` rather than guessing.

`ligtop pdb2sdf` writes the same perceived ligand out as an SDF, with an Open Babel cross-check
(`--compare-obabel`), when you want to inspect it before building:

```bash
./ligtop.sh pdb2sdf complex.pdb -o ligand.sdf --compare-obabel
./ligtop.sh pdb2sdf complex.pdb --list        # what HETATM groups the file holds
```

**Metals.** Single-atom ions (Zn, Mg, Ca, Mn, Fe, Co, Ni, Cu, Cd, Hg, Sr, Ba) are kept on the AMBER routes as
12-6 nonbonded ions from `amber14/tip3p.xml` (Li/Merz parameters, matched to TIP3P). Residues within 2.8 Å are
set to the coordinating state: Cys becomes CYM, and His keeps its proton on the nitrogen that doesn't bind.
Waters, buffer ions and common additives (GOL, SO4, PEG, ...) are dropped and listed in the report.

**Covalent ligands** (a ligand heavy atom within 2.0 Å of a protein heavy atom) stop the build with a message
naming the two atoms.

### `pdb2sdf`: write a complex PDB's ligand out as an SDF
```bash
./ligtop.sh pdb2sdf complex.pdb -o ligand.sdf --compare-obabel
```
The ligand is read exactly as a `build` without `--ligand` reads it, so the SDF and the build agree. It
prints the formula, net charge, ring sizes, bond orders, SMILES and InChIKey, and `--compare-obabel` adds
Open Babel's independent perception of the same atoms to compare against.

| Option | Meaning |
|---|---|
| `--list` | list the file's HETATM groups (marking solvent, additives and metal ions) and stop |
| `--resname RES` | choose between several HETATM groups; repeatable |
| `--smiles [RES:]SMILES` | copy bond orders from a reference structure instead of perceiving them |
| `--charge [RES:]N` | net formal charge (default 0) |
| `--heavy-only` | strip hydrogens |
| `--compare-obabel` | cross-check the perception against Open Babel |

### `fix-gaps`: repair a CHARMM-GUI system that bonds across missing residues
If a chain has missing residues and the gap is not modelled, CHARMM-GUI's PDB Reader can renumber the chain
and join the residues on either side with one very long peptide bond. In MD that bond pulls the two ends
together.
```bash
./ligtop.sh fix-gaps charmm-gui.tgz -o charmm-gui-gapfixed            # neutral ACE/CT3 caps (default)
./ligtop.sh fix-gaps charmm-gui.tgz -o charmm-gui-gapfixed --caps charged
./ligtop.sh build complex.pdb --ligand ligand.sdf --charmm-gui charmm-gui-gapfixed ...
```
For each C–N bond longer than 2.5 Å, it:
1. removes the bond and every bonded term that spans the gap;
2. applies CHARMM's own patches from the archive's `top_all36_prot.rtf`: neutral caps CT3 (N-methylamide)
   before the gap and ACE after it, with their CMAP terms and built coordinates; or, with `--caps charged`,
   CTER and NTER (GLYP or PROP for Gly or Pro). The neutral caps match the AMBER routes' ACE/NME;
3. regenerates the angles and dihedrals around the patched residues from the bond graph, as CHARMM's
   autogenerate does.

The originals are kept as `*.orig.*`. The regeneration routine reproduces CHARMM-GUI's own angle and
dihedral lists exactly when it's run on untouched residues.

### `fit`: CGenFF ligand parameters from QM data
CGenFF assigns parameters by analogy. Penalties above 10 need checking and above 50 need fitting
(Vanommeslaeghe et al. 2010). `ligtop fit` does that fitting against QM data you compute with
`qm/psi4_qm.py`, and writes a new `.str` with every changed line marked `! fitted ...`. Then
`build --cgenff-str` uses that file and scores it against the same QM data.

**1. QM data** (Psi4 environment: `conda env create -f environment-psi4.yml`; each step is minutes to hours).
Atom numbers are 1-based, in the SDF order.
```bash
P="conda run -n psi4 python qm/psi4_qm.py"
$P opt   ligand.xyz -o opt.xyz                       # MP2/6-31G* minimum (geomeTRIC)
$P scan  opt.xyz --atoms 9,8,1,2 -o scan_C7-C6-O1-C1  # relaxed 360° scan, 15° steps, restartable
$P water opt.xyz --str lig.str -o water_qm.json      # HF/6-31G* water profiles + MP2 dipole
$P opt   ring_shape.xyz -o B.xyz                     # other ring conformers, for `fit rings`
```

**2. Fit**, in this order. Each step reads the previous `.str`.
```bash
C="--complex complex.pdb --ligand ligand.sdf --charmm-gui charmm-gui-gapfixed"
./ligtop.sh fit charges --charmm-gui charmm-gui-gapfixed --str lig.str --geom opt.xyz --water water_qm.json -o s1.str
./ligtop.sh fit torsions $C --str s1.str --scan scan_C7-C6-O1-C1.xyz:9,8,1,2 -o s2.str
./ligtop.sh fit rings    $C --str s2.str --conf A=A.xyz --conf B=B.xyz --relax C=C_start.xyz:B \
                         --angle CG3RC1-CG3RC1-CG3RC1 -o s3.str
./ligtop.sh fit torsions $C --str s3.str --scan ... -o s4.str      # ring and torsion terms interact: alternate
./ligtop.sh fit confsearch $C --str s4.str --ref A=A.xyz --ref B=B.xyz --openff --write 3 shapes/
./ligtop.sh build complex.pdb --ligand ligand.sdf --charmm-gui charmm-gui-gapfixed --cgenff-str s4.str \
                  --qm-opt opt.xyz --qm-scan scan_C7-C6-O1-C1.xyz:9,8,1,2 -o out
```
- **charges**: fits the groups around the polar atoms that have a usable water minimum to the CGenFF
  targets: E_MM = 1.16 × E_HF, r_MM = r_HF − 0.2 Å, and an MM dipole 1.2–1.5 × MP2 within 15°. Each group
  keeps its total charge. Sites with no QM minimum, or where the MM distance is set by steric contact, are
  reported and left out.
- **torsions**: iterates MM relaxed scans on the QM geometries and a ridge-regularised linear fit of
  signed K·cos(nφ), n = 1–4, for the `.str` dihedral types across each scanned bond.
- **rings**: fits the penalised ring dihedral types (penalty ≥ 10) and, with `--angle`, angle equilibria.
  Targets: each QM conformer stays put on MM minimization, the MM energy gaps match QM, and each `--relax`
  start relaxes into its QM target. It warns about angle types whose θ₀ is more than 15° from the QM angle.
  Example: a cyclopropane-type angle (θ₀ 83°) assigned inside a larger fused ring can add 20+ kcal/mol of strain.
- **confsearch**: ETKDG conformers, minimized and clustered by ring dihedrals, labelled against the QM
  shapes. Any MM minimum below the QM ones that QM hasn't seen is a candidate artefact. Optimize it at MP2
  with `qm/psi4_qm.py opt` and add it to `fit rings`: as a `--conf` if it stays a minimum, as a `--relax` if it
  falls into a known one (`--relax NAME=start.xyz:TARGET+E` also fits its MM energy to the target's QM energy, for an MM basin that is too stable). A fit is only as good as the conformers it was given.

## What it checks
1. **Input structure.** Chain breaks are detected from peptide C–N distances. With `--sequence` the missing
   residues are built. Otherwise the AMBER routes cap the gap with ACE/NME. Any route with a bond longer than
   2.5 Å is marked *not buildable*, but is still scored. Covalent ligand contacts stop the build.
2. **Parameter assignment.** CGenFF parameter and charge penalties (above 50 = poor analogy), and GAFF2 terms
   that parmchk2 had to guess or could not find.
3. **Charges.** Positive O or neutral N acceptors, negative polar H, net charge not equal to the formal charge.
4. **Geometry.** Heavy-atom RMSD after MM minimization, starting from the QM structure (or from the input pose).
5. **Torsions.** MM relaxed-scan RMSE against the QM scan.
6. **Conversion.** Bonded energy and 1-4 nonbonded energy of the dry complex, OpenMM against GROMACS
   (`gmx mdrun -rerun`). Both must agree. This check found, and ligtop now corrects, two ParmEd 4.3 issues on
   the CHARMM route: negative LJ epsilons copied from CHARMM files, and missing CHARMM 1-4 `[ pairtypes ]`.
7. **GROMACS.** `grompp` of the minimization input, and optionally the minimization itself.

The score is a weighted sum shown in `report.html`. Lower is better. Without QM data the comparison rests on
assignment and charge checks only, and the report says so.

## Output (`out_dir/`)
- `report.html`, `report.json`: route comparison, flagged atoms, worst guessed terms, charges side by side,
  QM vs MM torsion plots, conversion checks, and notes (chain breaks, modelled loops, caps, protonation
  changes, metal sites, dropped HETATMs). With several ligands each one is scored, and the route score is the sum.
- `<route>/`: `topol.top` (with `#ifdef POSRES` and `POSRES_FC_BB/SC/LIG`; metal ions use the SC strength),
  `system.gro`, `index.ndx` (`SOLU`, `SOLV`, `Protein`, `Ligands`, one group per ligand, `Metals`), `em/nvt/npt/md.mdp`, `run.sh`, dry `complex.top/.gro`, and `validate/`.

The `.mdp` settings follow CHARMM-GUI on the CHARMM route (1.2 nm force-switch, no dispersion correction) and
the AMBER standard on the others (1.0 nm, EnerPres). Stages: EM, 125 ps NVT (BB 400 / SC 40 restraints),
1 ns NPT (C-rescale), production.

## Known limits
- **Loops.** `--sequence` builds missing residues with PDBFixer and relaxes them, but there is no loop
  sampling: long loops (more than about 10 residues) should come from a dedicated modeller (MODELLER,
  AlphaFold) before ligtop.
- **Protonation.** PROPKA pKa values are estimates (±1 unit). Residues with a pKa within 1 unit of `--ph`
  deserve a manual look. Histidine tautomers (HID/HIE) still come from OpenMM's H-bond choice unless
  `--protonation charmm-gui` copies them.
- **Metals.** Ions use a nonbonded 12-6 model. It keeps ions in place in most sites, but it overbinds or
  shifts the coordination of some transition-metal sites, Zn²⁺ in particular. For a catalytic or structural
  Zn/Fe/Cu site, use a bonded model (MCPB.py / ZAFF) or a 12-6-4 model. Metals on the CGenFF route come from
  the CHARMM-GUI system as it is.
- **Covalent ligands** are detected but not built. Parametrize the ligand together with its residue
  (CHARMM-GUI Ligand Reader & Modeler covalent option, or a capped-fragment fit), then use `--charmm-gui`.
- **QM fitting** (`fit`) follows the CGenFF protocol, but it does not replace an expert check. Look at the fitted
  terms (large K, or θ₀ far from similar angles), and run `confsearch` after every ring fit.
- **CGenFF route.** It still needs a CHARMM-GUI system, because building a CHARMM PSF needs psfgen/CHARMM,
  which isn't available for every platform. The OpenMM CHARMM36 files lack cap and protonation-variant
  templates. To compare like with like, run `fix-gaps` (neutral caps, like the AMBER routes) and
  `--protonation charmm-gui`. On that route, multiple ligands must also be present in the CHARMM-GUI system.

## License
MIT; see [LICENSE](LICENSE). The force fields and tools ligtop drives (OpenFF, AMBER/GAFF, CHARMM/CGenFF,
GROMACS, OpenMM, ParmEd) keep their own licenses. CGenFF parameters come from CHARMM-GUI or the CGenFF
program under their terms.
