#!/usr/bin/env python
"""Extract a ligand from a complex PDB as a chemically correct SDF.

A PDB stores elements and coordinates but no bond orders, so the orders have to be
recovered. This script uses, in order of reliability:

  1. --smiles TEMPLATE  - bond orders copied from a reference SMILES (best; use it
     whenever you know what the ligand is, e.g. from the vendor or the docking input).
  2. CONECT records     - connectivity straight from the file, bond orders then perceived
     from valences with RDKit's xyz2mol implementation.
  3. distance-based bonds - only when the file has no CONECT records for the ligand.

It never guesses silently: every run prints which path it took, the formula it ended up
with against the raw atom counts in the PDB, the net charge, and the InChIKey.

  python pdb2sdf.py complex.pdb -o lig.sdf
  python pdb2sdf.py complex.pdb -o lig.sdf --resname LIG --chain L --resnum 1
  python pdb2sdf.py complex.pdb -o lig.sdf --smiles 'CC1=C...'      # template path
  python pdb2sdf.py complex.pdb -o lig.sdf --compare-obabel          # second opinion
  python pdb2sdf.py complex.pdb --list                               # what HETATMs are in there

Needs rdkit. --compare-obabel additionally needs obabel on PATH.
"""
import argparse
import collections
import os
import subprocess
import sys
import tempfile

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdDetermineBonds, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# PDB column slices (the format is fixed-width; splitting on whitespace breaks on
# negative coordinates that run together, and on 4-character atom names).
SERIAL, NAME, ALT, RESNAME = slice(6, 11), slice(12, 16), slice(16, 17), slice(17, 20)
CHAIN, RESSEQ, ELEMENT = slice(21, 22), slice(22, 26), slice(76, 78)


def read_pdb(path):
    with open(path, errors="replace") as fh:
        return fh.read().splitlines()


def het_inventory(lines):
    """Every (resname, chain, resseq) HETATM group in the file, with its atom count."""
    inv = collections.Counter()
    for ln in lines:
        if ln.startswith("HETATM"):
            inv[(ln[RESNAME].strip(), ln[CHAIN].strip(), ln[RESSEQ].strip())] += 1
    return inv


def pick_residue(inv, resname, chain, resnum):
    """Choose the ligand group, ignoring water and common crystallisation junk."""
    skip = {"HOH", "WAT", "TIP3", "SOL", "DOD", "NA", "CL", "K", "MG", "ZN", "CA", "SO4",
            "PO4", "GOL", "EDO", "PEG", "DMS", "ACT", "MPD", "TRS", "IMD", "FMT"}
    cands = [k for k in inv
             if (resname is None or k[0] == resname)
             and (chain is None or k[1] == chain)
             and (resnum is None or k[2] == str(resnum))
             and (resname is not None or k[0] not in skip)]
    if not cands:
        sys.exit(f"no HETATM group matches that selection. Found: "
                 f"{', '.join(f'{r}/{c}/{n} ({inv[(r, c, n)]} atoms)' for r, c, n in inv) or 'none'}")
    if len(cands) > 1:
        # Prefer the biggest; a complex usually has one real ligand and smaller extras.
        cands.sort(key=lambda k: -inv[k])
        print(f"note: {len(cands)} candidate groups; taking the largest, "
              f"{cands[0][0]}/{cands[0][1]}/{cands[0][2]} ({inv[cands[0]]} atoms). "
              f"Others: {', '.join(f'{r}/{c}/{n}' for r, c, n in cands[1:])}", file=sys.stderr)
    return cands[0]


def extract(lines, keyed):
    """Ligand ATOM/HETATM lines plus the CONECT lines wholly inside the selection."""
    resname, chain, resseq = keyed
    atoms, serials = [], set()
    for ln in lines:
        if ln.startswith(("HETATM", "ATOM  ")) and len(ln) >= 27:
            if (ln[RESNAME].strip(), ln[CHAIN].strip(), ln[RESSEQ].strip()) == (resname, chain, resseq):
                if ln[ALT].strip() not in ("", "A"):
                    continue  # keep only the first altloc
                atoms.append(ln)
                serials.add(ln[SERIAL].strip())
    conects = []
    for ln in lines:
        if ln.startswith("CONECT"):
            refs = [ln[i:i + 5].strip() for i in range(6, min(len(ln), 31), 5)]
            refs = [r for r in refs if r]
            if refs and refs[0] in serials:
                kept = [refs[0]] + [r for r in refs[1:] if r in serials]
                conects.append("CONECT" + "".join(f"{r:>5s}" for r in kept))
    return atoms, conects


def counts(atom_lines):
    """Element counts from the PDB itself, for checking the result against."""
    c = collections.Counter()
    for ln in atom_lines:
        el = ln[ELEMENT].strip() if len(ln) >= 78 and ln[ELEMENT].strip() else ln[NAME].strip()[:1]
        c[el.capitalize()] += 1
    return c


def formula(c):
    order = ["C", "H"] + sorted(k for k in c if k not in ("C", "H"))
    return "".join(f"{k}{c[k]}" if c[k] > 1 else k for k in order if c.get(k))


def build(atom_lines, conects, charge, template_smiles):
    block = "\n".join(atom_lines + conects) + "\nEND\n"
    have_conect = bool(conects)
    mol = Chem.MolFromPDBBlock(block, removeHs=False, sanitize=False,
                               proximityBonding=not have_conect)
    if mol is None:
        sys.exit("RDKit could not read the extracted ligand as a PDB fragment")
    how = "CONECT records" if have_conect else "distance-based bonding (no CONECT in file)"

    if template_smiles:
        ref = Chem.MolFromSmiles(template_smiles)
        if ref is None:
            sys.exit("could not parse --smiles as a SMILES string")
        try:
            Chem.SanitizeMol(mol, Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES
                             ^ Chem.SANITIZE_KEKULIZE ^ Chem.SANITIZE_SETAROMATICITY)
        except Exception:
            pass
        heavy = Chem.RemoveHs(mol, sanitize=False)
        try:
            fitted = AllChem.AssignBondOrdersFromTemplate(ref, heavy)
        except Exception as exc:
            sys.exit(f"the template does not match the ligand in the PDB: {exc}\n"
                     f"(check the SMILES is the same molecule, same protonation)")
        fitted = Chem.AddHs(fitted, addCoords=True)
        return fitted, f"{how} + bond orders from --smiles template"

    try:
        rdDetermineBonds.DetermineBondOrders(mol, charge=charge, embedChiral=True)
    except Exception as exc:
        sys.exit(f"could not perceive bond orders: {exc}\n"
                 f"Try --charge if the ligand is not neutral, or --smiles with a reference structure.")
    return mol, f"{how} + bond orders perceived from valences"


def obabel_inchikey(atom_lines, conects):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "lig.pdb")
        with open(p, "w") as fh:
            fh.write("\n".join(atom_lines + conects) + "\nEND\n")
        try:
            out = subprocess.run(["obabel", p, "-oinchikey"], capture_output=True,
                                 text=True, timeout=120)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
        key = out.stdout.strip().splitlines()
        return key[0].strip() if key else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdb")
    ap.add_argument("-o", "--out", help="output .sdf (default: <resname>.sdf)")
    ap.add_argument("--resname", help="ligand residue name, e.g. LIG")
    ap.add_argument("--chain", help="chain id")
    ap.add_argument("--resnum", help="residue number")
    ap.add_argument("--charge", type=int, default=0, help="net formal charge (default 0)")
    ap.add_argument("--smiles", help="reference SMILES to copy bond orders from")
    ap.add_argument("--name", help="molecule title in the SDF (default: residue name)")
    ap.add_argument("--heavy-only", action="store_true", help="strip hydrogens")
    ap.add_argument("--compare-obabel", action="store_true",
                    help="perceive the same file with Open Babel and compare InChIKeys")
    ap.add_argument("--list", action="store_true", help="list HETATM groups and exit")
    a = ap.parse_args()

    lines = read_pdb(a.pdb)
    inv = het_inventory(lines)
    if a.list:
        for (r, c, n), k in sorted(inv.items(), key=lambda kv: -kv[1]):
            print(f"{r:>4s} chain {c or '-':>1s} res {n:>5s}   {k:4d} atoms")
        return

    keyed = pick_residue(inv, a.resname, a.chain, a.resnum)
    atom_lines, conects = extract(lines, keyed)
    pdb_counts = counts(atom_lines)
    print(f"ligand   {keyed[0]} chain {keyed[1] or '-'} res {keyed[2]}: "
          f"{len(atom_lines)} atoms, {len(conects)} CONECT records")
    print(f"in PDB   {formula(pdb_counts)}")

    mol, how = build(atom_lines, conects, a.charge, a.smiles)
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        sys.exit(f"the perceived structure does not make chemical sense: {exc}")
    Chem.AssignStereochemistryFrom3D(mol)
    if a.heavy_only:
        mol = Chem.RemoveHs(mol)
    mol.SetProp("_Name", a.name or keyed[0])

    got = collections.Counter(at.GetSymbol() for at in mol.GetAtoms())
    print(f"perceived {rdMolDescriptors.CalcMolFormula(mol)}   via {how}")
    if not a.heavy_only and got != pdb_counts:
        print(f"WARNING: formula changed - PDB had {formula(pdb_counts)}, "
              f"result has {formula(got)}. Hydrogens may have been added or dropped.",
              file=sys.stderr)

    net = Chem.GetFormalCharge(mol)
    ri = mol.GetRingInfo()
    arom = sum(1 for r in ri.AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r))
    print(f"charge   {net:+d}" + ("" if net == a.charge else f"  (asked for {a.charge:+d})"))
    print(f"rings    {ri.NumRings()} ({arom} aromatic), sizes "
          f"{sorted(len(r) for r in ri.AtomRings())}")
    print(f"bonds    " + ", ".join(
        f"{n} {t.lower()}" for t, n in collections.Counter(
            str(b.GetBondType()) for b in mol.GetBonds()).most_common()))
    print(f"MW       {Descriptors.MolWt(mol):.2f}")
    print(f"SMILES   {Chem.MolToSmiles(mol)}")
    key = Chem.MolToInchiKey(mol)
    print(f"InChIKey {key}")

    if a.compare_obabel:
        ob = obabel_inchikey(atom_lines, conects)
        if ob is None:
            print("obabel  not available, skipped comparison", file=sys.stderr)
        elif ob.split("-")[0] == key.split("-")[0]:
            print(f"obabel   {ob}  - skeleton agrees")
        else:
            print(f"obabel   {ob}  - DISAGREES with RDKit ({key}); "
                  f"check the bond orders by hand", file=sys.stderr)

    out = a.out or f"{keyed[0]}.sdf"
    w = Chem.SDWriter(out)
    w.write(mol)
    w.close()
    print(f"wrote    {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
