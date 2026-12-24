"""Read a docked complex PDB and the matching ligand SDF(s), or the ligand from the PDB alone."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from . import pdbligand

WATER = {"HOH", "WAT", "DOD", "TIP", "TIP3", "SOL"}
BULK_IONS = {"NA", "CL", "K", "SOD", "CLA", "POT", "BR", "IOD"}
ADDITIVES = {"SO4", "PO4", "GOL", "EDO", "ACT", "DMS", "PEG", "PG4", "MPD", "FMT", "BME", "TRS", "EPE"}
# structural metal ions kept by default (residue name -> (element, charge)); bonded/nonbonded models: see README
METALS = {"ZN": ("Zn", 2), "MG": ("Mg", 2), "CA": ("Ca", 2), "MN": ("Mn", 2), "FE2": ("Fe", 2), "FE": ("Fe", 3),
          "CO": ("Co", 2), "NI": ("Ni", 2), "CU": ("Cu", 2), "CU1": ("Cu", 1), "CD": ("Cd", 2), "HG": ("Hg", 2),
          "SR": ("Sr", 2), "BA": ("Ba", 2)}
COVALENT_CUTOFF = 2.0   # A, ligand heavy atom to protein heavy atom


@dataclass
class Ligand:
    resname: str
    lines: list
    rdmol: Chem.Mol                 # explicit H, conformer = complex pose, atom order = PDB order
    atom_names: list
    source: str

    @property
    def formal_charge(self):
        return Chem.GetFormalCharge(self.rdmol)

    @property
    def xyz(self):
        return self.rdmol.GetConformer().GetPositions()


@dataclass
class Metal:
    resname: str
    element: str
    charge: int
    xyz: np.ndarray
    line: str


@dataclass
class ComplexInput:
    protein_lines: list
    ligands: list
    metals: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def _pdb_xyz(lines):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines])


def _pdb_element(line):
    el = line[76:78].strip()
    if not el:
        el = "".join(c for c in line[12:16] if c.isalpha())[:1]
    return el.capitalize()


def _unique_names(names, elements):
    seen, out, counts = set(), [], {}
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


def _match_group(mol, groups):
    """Find the HETATM group whose heavy atoms coincide with the SDF's heavy atoms."""
    sx = mol.GetConformer().GetPositions()
    s_heavy = [i for i, a in enumerate(mol.GetAtoms()) if a.GetAtomicNum() > 1]
    best = None
    for key, lines in groups.items():
        el = [_pdb_element(l) for l in lines]
        h = [i for i, e in enumerate(el) if e != "H"]
        if len(h) != len(s_heavy):
            continue
        px = _pdb_xyz(lines)[h]
        d = max(np.min(np.linalg.norm(px - sx[j], axis=1)) for j in s_heavy)
        if d < 0.3 and (best is None or d < best[0]):
            best = (d, key)
    return best[1] if best else None


def _ligand_from(mol, lines, key, sdf_path, notes):
    pdb_xyz = _pdb_xyz(lines)
    pdb_el = [_pdb_element(l) for l in lines]
    sdf_xyz = mol.GetConformer().GetPositions()
    sdf_el = [a.GetSymbol() for a in mol.GetAtoms()]
    if len(lines) == mol.GetNumAtoms():
        if not ((pdb_el == sdf_el) and np.abs(pdb_xyz - sdf_xyz).max() < 0.05):
            order, used = [], set()
            for e, x in zip(pdb_el, pdb_xyz):
                d = [(np.linalg.norm(x - sdf_xyz[j]), j) for j in range(len(sdf_el))
                     if sdf_el[j] == e and j not in used]
                if not d or min(d)[0] > 0.3:
                    raise SystemExit(f"{os.path.basename(sdf_path)}: atoms do not match the PDB ligand {key} "
                                     "(different pose or protonation). Use pdb2sdf.py to make a matching SDF.")
                used.add(min(d)[1])
                order.append(min(d)[1])
            mol = Chem.RenumberAtoms(mol, order)
            notes.append(f"{key[0]}: SDF atom order differed from the PDB; renumbered to PDB order.")
        names = [l[12:16].strip() for l in lines]
    else:
        notes.append(f"{key[0]}: PDB lacks some hydrogens; using SDF coordinates and generated atom names.")
        names = [""] * mol.GetNumAtoms()
    renamed = _unique_names(names, [a.GetSymbol() for a in mol.GetAtoms()])
    if any(a and a != b for a, b in zip(names, renamed)):
        notes.append(f"{key[0]}: some ligand atom names were duplicated and were renamed.")
    for a, n in zip(mol.GetAtoms(), renamed):
        a.SetProp("_Name", n)
    return Ligand(key[0], lines, mol, renamed, sdf_path)


def read_complex(pdb_path, sdf_paths=None, resnames=None, keep_metals=True, smiles=None, charges=None):
    """With no SDF, the ligand's chemistry is perceived from the PDB (see pdbligand)."""
    if isinstance(sdf_paths, str):
        sdf_paths = [sdf_paths]
    sdf_paths = sdf_paths or []
    prot, het, all_lines = [], {}, []
    for line in open(pdb_path):
        all_lines.append(line.rstrip('\n'))
        rec = line[:6]
        if rec.startswith("ATOM") or rec.startswith("TER"):
            prot.append(line)
        elif rec.startswith("HETATM"):
            key = (line[17:20].strip(), line[21], line[22:27].strip())
            het.setdefault(key, []).append(line)
    notes = []

    metals = []
    if keep_metals:
        for key, lines in list(het.items()):
            if key[0].upper() in METALS and len(lines) == 1:
                el, q = METALS[key[0].upper()]
                metals.append(Metal(key[0].upper(), el, q, _pdb_xyz(lines)[0], lines[0]))
                del het[key]
        if metals:
            notes.append("Kept metal ions: " + ", ".join(f"{m.resname}" for m in metals) +
                         " (nonbonded 12-6 ion model; see README for coordination-site caveats).")

    cands = {k: v for k, v in het.items() if k[0].upper() not in WATER | BULK_IONS | ADDITIVES}
    if resnames:
        cands = {k: v for k, v in cands.items() if k[0] in resnames}
    ligands = []
    for sdf in sdf_paths:
        sup = Chem.SDMolSupplier(sdf, removeHs=False, sanitize=True)
        mols = [m for m in sup if m is not None]
        if not mols:
            raise SystemExit(f"RDKit could not read a valid molecule from {sdf}.")
        for mol in mols:
            if any(a.GetNumImplicitHs() for a in mol.GetAtoms()):
                raise SystemExit(f"{sdf}: implicit hydrogens; give an SDF with all hydrogens explicit.")
            if not mol.GetConformer().Is3D():
                raise SystemExit(f"{sdf}: no 3D coordinates.")
            key = _match_group(mol, cands)
            if key is None:
                raise SystemExit(f"{os.path.basename(sdf)}: no HETATM group in {os.path.basename(pdb_path)} "
                                 "has the same heavy atoms at the same positions.")
            ligands.append(_ligand_from(mol, cands.pop(key), key, sdf, notes))

    if not sdf_paths:
        if not cands:
            raise SystemExit(
                f"No --ligand given and no ligand-like HETATM group in {os.path.basename(pdb_path)}"
                + (f" named {', '.join(resnames)}." if resnames else
                   " (waters, bulk ions and common additives are ignored)."))
        distinct = sorted({k[0] for k in cands})
        if len(distinct) > 1:
            raise SystemExit(
                f"No --ligand given and {len(distinct)} HETATM groups could be the ligand: "
                f"{', '.join(distinct)}. Choose with --ligand-resname, or give an SDF with --ligand.")
        for key in sorted(cands, key=lambda k: (k[0], k[2])):
            lines = cands[key]
            mol, how = pdbligand.mol_from_pdb(
                lines, pdbligand.conects_for(all_lines, pdbligand.serials(lines)),
                charge=(charges or {}).get(key[0], (charges or {}).get(None, 0)),
                template=(smiles or {}).get(key[0], (smiles or {}).get(None)))
            notes.append(
                f"{key[0]}: no SDF given, so its chemistry was perceived from the PDB "
                f"({how}); got {CalcMolFormula(mol)}, formal charge {Chem.GetFormalCharge(mol):+d}. "
                "Check that is the molecule you mean before trusting the parameters.")
            ligands.append(_ligand_from(mol, lines, key, os.path.basename(pdb_path), notes))

    if not ligands:
        raise SystemExit("No ligand given.")

    # distinct molecules need distinct residue names; identical copies may share one
    by_name = {}
    for lg in ligands:
        smi = Chem.MolToSmiles(Chem.RemoveHs(lg.rdmol))
        if lg.resname in by_name and by_name[lg.resname] != smi:
            new = next(f"L{i:02d}" for i in range(1, 100) if f"L{i:02d}" not in by_name)
            notes.append(f"Two different ligands were both named {lg.resname}; renamed one to {new}.")
            lg.resname = new
        by_name.setdefault(lg.resname, smi)

    dropped = [f"{k[0]}{k[2]}" for k in het if k not in [(lg.resname, lg.lines[0][21], lg.lines[0][22:27].strip())
                                                      for lg in ligands]]
    dropped = [d for d in dropped if not any(d.startswith(lg.resname) for lg in ligands)]
    if dropped:
        notes.append(f"Dropped other HETATM groups: {', '.join(sorted(set(dropped)))[:300]}.")

    # covalent ligands: a ligand heavy atom bonded-distance from a protein heavy atom
    pxyz = _pdb_xyz([l for l in prot if l.startswith("ATOM") and _pdb_element(l) != "H"])
    patoms = [l for l in prot if l.startswith("ATOM") and _pdb_element(l) != "H"]
    for lg in ligands:
        for a in lg.rdmol.GetAtoms():
            if a.GetAtomicNum() == 1:
                continue
            d = np.linalg.norm(pxyz - lg.xyz[a.GetIdx()], axis=1)
            k = int(np.argmin(d))
            if d[k] < COVALENT_CUTOFF:
                p = patoms[k]
                raise SystemExit(
                    f"Covalent ligand: {lg.resname} atom {lg.atom_names[a.GetIdx()]} is {d[k]:.2f} A from protein "
                    f"atom {p[17:20].strip()}{p[22:26].strip()}:{p[12:16].strip()}. Covalent complexes need the "
                    "ligand and the linked residue parametrized together, which ligtop does not do; use "
                    "CHARMM-GUI Ligand Reader & Modeler (covalent ligand option) or a capped-fragment "
                    "parametrization, then build with --charmm-gui.")
    return ComplexInput(prot, ligands, metals, notes)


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
    """Write the protein; at each chain break start a new chain ID so no bond is made across the gap.
    Returns (path, breaks, pairs) with pairs = [(chain_before_gap, chain_after_gap)]."""
    breaks = find_chain_breaks(lines)
    after = {(c, j) for c, _, j, _ in breaks} if split_breaks else set()
    used = {l[21] for l in lines if l.startswith("ATOM")}
    free = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" if c not in used]
    remap, prev_key, pairs = {}, None, []
    with open(path, "w") as f:
        for l in lines:
            if l.startswith("ATOM"):
                ch, rid = l[21], l[22:27].strip()
                if (ch, rid) in after and (ch, rid) != prev_key:
                    f.write("TER\n")
                    old = remap.get(ch, ch)
                    remap[ch] = free.pop(0)
                    pairs.append((old, remap[ch]))
                prev_key = (ch, rid)
                l = l[:21] + remap.get(ch, ch) + l[22:]
            elif l.startswith("TER"):
                remap.clear()
            f.write(l if l.endswith("\n") else l + "\n")
        f.write("END\n")
    return os.path.abspath(path), breaks, pairs
