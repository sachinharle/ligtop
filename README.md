# ligtop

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
git clone https://github.com/sachinmitwpu/ligtop.git
cd ligtop
conda env create -f environment.yml
```
`ligtop.sh` runs the tool in that environment; there's nothing to activate. Set `LIGTOP_ENV` if the
environment lives somewhere else.

## Commands

### `build`: parametrize, compare, write GROMACS systems
```bash
./ligtop.sh build complex.pdb --ligand ligand.sdf -o out_dir
```
| Option | Meaning |
|---|---|
| `--charmm-gui ARCHIVE` | CHARMM-GUI `.tgz` or folder; adds the CGenFF route |
| `--cgenff-str FIXED.str` | overrides the archive's ligand charges/parameters |
| `--qm-opt OPT.xyz` | QM-optimized ligand (same atom order) for the geometry test |
| `--qm-scan SCAN.xyz:a,b,c,d` | QM relaxed torsion scan (each frame's comment holds `E <hartree>`), 1-based atoms; repeatable |
| `--routes openff,gaff2,cgenff` | routes to try |
| `--build best\|all\|<routes>` | which routes to turn into GROMACS systems (default: the best) |
| `--ph 7.4 --pad 1.0 --box dodecahedron --conc 0.15 --temp 310.15 --md-ns 100` | system settings |
| `--run-em` | also run energy minimization as a final check |

The ligand SDF must have all hydrogens and the same pose as the PDB. Atom order may differ: atoms are matched
by position.

### `fix-gaps`: repair a CHARMM-GUI system that bonds across missing residues
If a chain has missing residues and the gap is not modelled, CHARMM-GUI's PDB Reader can renumber the chain
and join the residues on either side with one very long peptide bond. In MD that bond pulls the two ends
together.
```bash
./ligtop.sh fix-gaps charmm-gui.tgz -o charmm-gui-gapfixed
./ligtop.sh build complex.pdb --ligand ligand.sdf --charmm-gui charmm-gui-gapfixed ...
```
For each C–N bond longer than 2.5 Å, it:
1. removes the bond and every bonded term that spans the gap;
2. applies CHARMM's own patches from the archive's `top_all36_prot.rtf`: CTER before the gap, and NTER
   (GLYP or PROP for Gly or Pro) after it;
3. regenerates the angles and dihedrals around the patched residues from the bond graph, as CHARMM's
   autogenerate does.

The originals are kept as `*.orig.*`. The regeneration routine reproduces CHARMM-GUI's own angle and
dihedral lists exactly when it's run on untouched residues.

## What it checks
1. **Input structure.** Chain breaks are detected from peptide C–N distances. The AMBER/OpenFF routes split the
   chain there. Any route with a bond longer than 2.5 Å is marked *not buildable*, but is still scored.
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
  QM vs MM torsion plots, conversion checks, and notes (chain breaks, histidine states, dropped HETATMs).
- `<route>/`: `topol.top` (with `#ifdef POSRES` and `POSRES_FC_BB/SC/LIG`), `system.gro`, `index.ndx`
  (`SOLU`, `SOLV`, `Protein`, `LIG`), `em/nvt/npt/md.mdp`, `run.sh`, dry `complex.top/.gro`, and `validate/`.

The `.mdp` settings follow CHARMM-GUI on the CHARMM route (1.2 nm force-switch, no dispersion correction) and
the AMBER standard on the others (1.0 nm, EnerPres). Stages: EM, 125 ps NVT (BB 400 / SC 40 restraints),
1 ns NPT (C-rescale), production.

## Known limits
- Missing loops are not modelled. Gaps become chain ends with charged termini; neutral ACE/NME caps are not
  added.
- Protonation uses OpenMM's pH rules plus H-bond-based histidine choice. For critical sites, check with PROPKA.
- Metals, covalent ligands and multiple ligands are not handled.
- The CGenFF route needs CHARMM-GUI (the CGenFF program itself is licensed). Its protein protonation comes from
  CHARMM-GUI, so it can differ from the AMBER routes.

## License
MIT; see [LICENSE](LICENSE). The force fields and tools ligtop drives (OpenFF, AMBER/GAFF, CHARMM/CGenFF,
GROMACS, OpenMM, ParmEd) keep their own licenses. CGenFF parameters come from CHARMM-GUI or the CGenFF
program under their terms.
