"""Perceive a ligand's chemistry from the complex PDB itself, when no SDF is given.

A PDB stores elements and coordinates but no bond orders, so they have to be recovered.
In order of reliability:

  1. a reference SMILES (``template``), whose bond orders are mapped onto the PDB atoms;
  2. CONECT records for connectivity, with orders perceived from valences (xyz2mol);
  3. distance-based bonding, only when the file has no CONECT records for the ligand.

Perception is a guess, however good: every caller is expected to report which route was
used, and the resulting formula and charge, so the user can check them.
"""
from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds

_SERIAL = slice(6, 11)


def serials(atom_lines):
    return {l[_SERIAL].strip() for l in atom_lines}


def conects_for(all_lines, keep):
    """CONECT lines wholly inside `keep` (a set of atom serial strings), re-emitted."""
    out = []
    for ln in all_lines:
        if ln.startswith("CONECT"):
            refs = [ln[i:i + 5].strip() for i in range(6, min(len(ln), 31), 5)]
            refs = [r for r in refs if r]
            if refs and refs[0] in keep:
                kept = [refs[0]] + [r for r in refs[1:] if r in keep]
                out.append("CONECT" + "".join(f"{r:>5s}" for r in kept))
    return out


def mol_from_pdb(atom_lines, conects=(), charge=0, template=None):
    """Return (mol with explicit H and the PDB pose, description of how it was perceived).

    Raises SystemExit with an actionable message when perception fails or cannot be trusted.
    """
    lines = [l.rstrip("\n") for l in atom_lines]  # callers may pass lines straight from a file
    block = "\n".join(lines + [c.rstrip("\n") for c in conects]) + "\nEND\n"
    have_conect = bool(conects)
    mol = Chem.MolFromPDBBlock(block, removeHs=False, sanitize=False,
                               proximityBonding=not have_conect)
    if mol is None:
        raise SystemExit("RDKit could not read the ligand's HETATM records as a PDB fragment.")
    how = "CONECT records" if have_conect else "distance-based bonding (no CONECT records)"
    had_h = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())

    if template:
        ref = Chem.MolFromSmiles(template)
        if ref is None:
            raise SystemExit(f"could not parse the reference SMILES: {template}")
        try:
            Chem.SanitizeMol(mol, Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES
                             ^ Chem.SANITIZE_KEKULIZE ^ Chem.SANITIZE_SETAROMATICITY)
        except Exception:
            pass
        try:
            fitted = AllChem.AssignBondOrdersFromTemplate(ref, Chem.RemoveHs(mol, sanitize=False))
        except Exception as exc:
            raise SystemExit(f"the reference SMILES does not match the ligand in the PDB: {exc} "
                             "(check it is the same molecule in the same protonation state)")
        mol, how = Chem.AddHs(fitted, addCoords=True), f"{how} + bond orders from the reference SMILES"
    else:
        try:
            rdDetermineBonds.DetermineBondOrders(mol, charge=charge, embedChiral=True)
        except Exception as exc:
            raise SystemExit(f"could not perceive the ligand's bond orders: {exc}\n"
                             "Give --ligand-charge if it is not neutral, --ligand-smiles with a reference "
                             "structure, or --ligand with an SDF.")
        how = f"{how} + bond orders perceived from valences"

    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise SystemExit(f"the perceived ligand is not a valid molecule: {exc}\n"
                         "Give --ligand-smiles with a reference structure, or --ligand with an SDF.")
    Chem.AssignStereochemistryFrom3D(mol)
    # Drop the per-atom PDB residue info the parser attaches: OpenFF carries it into the OpenMM
    # topology as an integer residue id, which ParmEd then cannot read. ligtop takes the ligand's
    # atom names from the PDB lines themselves, so nothing here needs it.
    for atom in mol.GetAtoms():
        atom.SetMonomerInfo(None)
    if not had_h:
        how += "; hydrogens added (the PDB had none)"
    return mol, how
