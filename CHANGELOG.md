# Changelog

## Unreleased
- Add `scripts/pdb2sdf.py`: extract a ligand from a complex PDB as an SDF with
  bond orders from a `--smiles` template, from CONECT records, or perceived from valences,
  reporting which route it used and checking the formula, charge and InChIKey.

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
