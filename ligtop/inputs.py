"""Read a docked complex PDB and the matching ligand SDF."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem

SKIP_HET = {"HOH", "WAT", "DOD", "TIP", "TIP3", "SOL", "NA", "CL", "K", "MG", "CA", "ZN",
            "SOD", "CLA", "POT", "SO4", "PO4", "GOL", "EDO", "ACT", "DMS", "PEG"}


@dataclass
class ComplexInput:
    protein_lines: list
    ligand_resname: str
    ligand_lines: list
    rdmol: Chem.Mol                 # explicit H, conformer = complex pose, atom order = PDB order
    atom_names: list
    notes: list = field(default_factory=list)

    @property
    def formal_charge(self):
        return Chem.GetFormalCharge(self.rdmol)


def _pdb_xyz(lines):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines])


def _pdb_element(line):
    el = line[76:78].strip()
    if not el:
        el = "".join(c for c in line[12:16] if c.isalpha())[:1]
    return el.capitalize()


def _unique_names(names, elements):
    seen, out = set(), []
    counts = {}
    for n, e in zip(names, elements):
        if not n or n in seen:
            while True:
                counts[e] = counts.get(e, 0) + 1
                n = f"{e.upper()}{counts[e]}"
                if n not in seen:
                    break
        seen.add(n)
        out.append(n)
    return out


def read_complex(pdb_path, sdf_path, ligand_resname=None):
    prot, het = [], {}
    for line in open(pdb_path):
        rec = line[:6]
        if rec.startswith("ATOM"):
            prot.append(line)
        elif rec.startswith("TER"):
            prot.append(line)
        elif rec.startswith("HETATM"):
            het.setdefault(line[17:20].strip(), []).append(line)
    notes = []
    if ligand_resname is None:
        cands = {k: v for k, v in het.items() if k.upper() not in SKIP_HET}
        if not cands:
            raise SystemExit("No ligand HETATM residue found; pass --ligand-resname.")
        ligand_resname = max(cands, key=lambda k: len(cands[k]))
        if len(cands) > 1:
            notes.append(f"Several HETATM groups found ({', '.join(cands)}); using {ligand_resname}.")
    lig_lines = het.get(ligand_resname)
    if not lig_lines:
        raise SystemExit(f"Ligand residue {ligand_resname} not found in {pdb_path}.")
    dropped = [k for k in het if k != ligand_resname]
    if dropped:
        notes.append(f"Dropped other HETATM groups: {', '.join(dropped)} (crystal waters/ions/additives).")

    sup = Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=True)
    mol = next(iter(sup), None)
    if mol is None:
        raise SystemExit(f"RDKit could not read a valid molecule from {sdf_path}.")
    if any(a.GetNumImplicitHs() for a in mol.GetAtoms()):
        raise SystemExit("Ligand SDF has implicit hydrogens; give an SDF with all hydrogens explicit.")

    pdb_xyz = _pdb_xyz(lig_lines)
    pdb_el = [_pdb_element(l) for l in lig_lines]
    sdf_xyz = mol.GetConformer().GetPositions()
    sdf_el = [a.GetSymbol() for a in mol.GetAtoms()]

    if len(lig_lines) == mol.GetNumAtoms():
        same = (pdb_el == sdf_el) and np.abs(pdb_xyz - sdf_xyz).max() < 0.05
        if not same:
            # map SDF atoms onto PDB atoms by element + nearest position, then renumber
            order = []
            used = set()
            for i, (e, x) in enumerate(zip(pdb_el, pdb_xyz)):
                d = [(np.linalg.norm(x - sdf_xyz[j]), j) for j in range(len(sdf_el))
                     if sdf_el[j] == e and j not in used]
                if not d or min(d)[0] > 0.3:
                    raise SystemExit("Ligand SDF atoms do not match the PDB ligand coordinates "
                                     "(different pose or protonation). Use pdb2sdf.py to make a matching SDF.")
                j = min(d)[1]
                used.add(j)
                order.append(j)
            mol = Chem.RenumberAtoms(mol, order)
            notes.append("Ligand SDF atom order differed from the PDB; renumbered to PDB order.")
        names = [l[12:16].strip() for l in lig_lines]
    else:
        heavy_pdb = sum(1 for e in pdb_el if e != "H")
        heavy_sdf = sum(1 for e in sdf_el if e != "H")
        if heavy_pdb != heavy_sdf:
            raise SystemExit(f"PDB ligand has {len(lig_lines)} atoms, SDF has {mol.GetNumAtoms()}; "
                             "heavy-atom counts differ too.")
        notes.append("PDB ligand lacks some hydrogens; using SDF coordinates and generated atom names.")
        names = [""] * mol.GetNumAtoms()
    renamed = _unique_names(names, [a.GetSymbol() for a in mol.GetAtoms()])
    if any(a and a != b for a, b in zip(names, renamed)):
        notes.append("Some ligand atom names were duplicated and were renamed.")
    names = renamed
    if not mol.GetConformer().Is3D():
        raise SystemExit("Ligand SDF has no 3D coordinates.")
    for a, n in zip(mol.GetAtoms(), names):
        a.SetProp("_Name", n)
    return ComplexInput(prot, ligand_resname, lig_lines, mol, names, notes)


def find_chain_breaks(lines, cutoff=2.0):
    """Peptide C(i)-N(i+1) distances above cutoff (A) inside a chain: [(chain, res_i, res_j, dist)]."""
    res, order = {}, []
    for l in lines:
        if not l.startswith("ATOM"):
            continue
        key = (l[21], l[22:27])
        if key not in res:
            res[key] = {}
            order.append(key)
        res[key][l[12:16].strip()] = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    breaks = []
    for a, b in zip(order, order[1:]):
        if a[0] == b[0] and "C" in res[a] and "N" in res[b]:
            d = float(np.linalg.norm(res[a]["C"] - res[b]["N"]))
            if d > cutoff:
                breaks.append((a[0], a[1].strip(), b[1].strip(), d))
    return breaks


def write_protein_pdb(lines, path, split_breaks=True):
    """Write the protein; at each chain break start a new chain ID so no bond is made across the gap."""
    breaks = find_chain_breaks(lines) if split_breaks else []
    after = {(c, j) for c, _, j, _ in breaks}
    used = {l[21] for l in lines if l.startswith("ATOM")}
    free = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" if c not in used]
    remap, cur_new, prev_key = {}, None, None
    with open(path, "w") as f:
        for l in lines:
            if l.startswith("ATOM"):
                ch, rid = l[21], l[22:27].strip()
                if (ch, rid) in after and (ch, rid) != prev_key:
                    f.write("TER\n")
                    remap[ch] = free.pop(0)
                prev_key = (ch, rid)
                l = l[:21] + remap.get(ch, ch) + l[22:]
            elif l.startswith("TER"):
                remap.clear()
            f.write(l if l.endswith("\n") else l + "\n")
        f.write("END\n")
    return os.path.abspath(path), breaks
