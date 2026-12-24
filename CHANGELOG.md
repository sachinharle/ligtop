# Changelog

## 0.5.1 — 2026-12-24
- New `ligtop pdb2sdf`: write a complex PDB's ligand out as an SDF, reading it exactly as a
  build without `--ligand` does, with `--list`, `--smiles`, `--charge`, `--heavy-only` and an
  Open Babel cross-check. It ships with the package; `scripts/pdb2sdf.py` now just forwards to
  it, and its old `--chain`, `--resnum` and `--name` options are gone (use `--resname`).

## 0.5.0 — 2026-12-24
- `build`: `--ligand` is now optional. Without it the ligand is read from the complex PDB, its bond
  orders taken from `--ligand-smiles` if given, else from CONECT records and valences, else from
  distance-based bonding; the route, formula and net charge are reported. New `--ligand-smiles` and
  `--ligand-charge`.
- Add `ligtop/pdbligand.py` (the perception above) and `scripts/pdb2sdf.py`, which writes the same
  ligand out as an SDF and can cross-check it against Open Babel.

## 0.4.2 — 2026-12-22
- Fix: the report's "Worst guessed parameters" list could include the ligand's RESI header line, and angle and
  bond entries showed a force constant after the atom types. Scores were not affected for files with a CGenFF header.

## 0.4.1 — 2026-12-22
- Test suite (`pytest`, 62 tests on synthetic inputs) run in CI on Python 3.10–3.13, with a coverage badge.
- Fix: `fit rings` without `--angle` crashed (TypeError) before fitting.
- Package metadata lists the tested Python versions (3.10–3.13).

## 0.4.0 — 2026-12-22
- `fit rings`: `--relax NAME=start.xyz:TARGET+E` also fits the relaxed start's MM energy to TARGET's QM energy,
  so an MM basin that is too stable can be penalised.
- Packaging: `pip install ligtop` (core dependencies; the full tool still uses `environment.yml`), a `ligtop`
  console command, CITATION.cff and Zenodo metadata for a citable DOI per release.

## 0.3.0
- `ligtop fit torsions | rings | charges | confsearch`: CGenFF parameters from QM data; `qm/psi4_qm.py` for the
  QM targets (opt, relaxed scans, water interactions).

## 0.2.0
- `ligtop build`: OpenFF, GAFF2 and CGenFF routes, scoring, exact-conversion checks, CHARMM-GUI gap fixing,
  protonation options, ready-to-run GROMACS systems.
