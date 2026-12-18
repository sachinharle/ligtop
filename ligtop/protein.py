"""Protein preparation for the AMBER/OpenFF routes (PDBFixer + OpenMM hydrogen placement)."""
from __future__ import annotations

from openmm import app
from pdbfixer import PDBFixer


def prepare_protein(pdb_path, ph=7.4, add_missing_loops=False, ff_files=("amber14/protein.ff14SB.xml",)):
    """Return (topology, positions, notes). Existing hydrogens are replaced so names match the force field."""
    notes = []
    fixer = PDBFixer(filename=pdb_path)
    fixer.findMissingResidues()
    if fixer.missingResidues and not add_missing_loops:
        n = sum(len(v) for v in fixer.missingResidues.values())
        notes.append(f"{n} missing residues (gaps) were NOT modelled; chain breaks are left open "
                     "(same as CHARMM-GUI default). Use --add-missing-loops to model them.")
        fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    if fixer.nonstandardResidues:
        notes.append("Replaced nonstandard residues: " +
                     ", ".join(f"{r.name}{r.id}->{s}" for r, s in fixer.nonstandardResidues))
        fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    n_heavy = sum(len(v) for v in fixer.missingAtoms.values())
    n_term = sum(len(v) for v in fixer.missingTerminals.values())
    if n_heavy or n_term:
        notes.append(f"Added {n_heavy} missing heavy atoms and {n_term} terminal atoms.")
    fixer.addMissingAtoms()

    modeller = app.Modeller(fixer.topology, fixer.positions)
    hs = [a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"]
    if hs:
        modeller.delete(hs)
        notes.append(f"Removed {len(hs)} input hydrogens (docking polar-H) and re-added all hydrogens at pH {ph}.")
    ff = app.ForceField(*ff_files)
    variants = modeller.addHydrogens(ff, pH=ph)
    his = {}
    for res, v in zip(modeller.topology.residues(), variants):
        if res.name in ("HIS", "HID", "HIE", "HIP") and v:
            his[v] = his.get(v, 0) + 1
    if his:
        notes.append("Histidine states (H-bond based): " + ", ".join(f"{k} x{v}" for k, v in sorted(his.items())))
    return modeller.topology, modeller.positions, notes
