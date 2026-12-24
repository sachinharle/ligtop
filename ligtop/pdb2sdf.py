"""`ligtop pdb2sdf`: write a complex PDB's ligand out as an SDF.

The ligand is read exactly as `ligtop build` reads it without `--ligand` (see pdbligand), so the SDF
written here and a build straight from the PDB give the same molecule. Use it to look the perceived
structure over before committing to a build, or to keep an SDF alongside the complex.
"""
from __future__ import annotations

import collections
import os
import subprocess
import sys
import tempfile

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from . import inputs, pdbligand


def add_parser(sub):
    p = sub.add_parser("pdb2sdf", help="write the ligand of a complex PDB out as an SDF",
                       description=__doc__, formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    p.add_argument("pdb", help="complex PDB (protein ATOM + ligand HETATM)")
    p.add_argument("-o", "--out", help="output .sdf (default: <RESNAME>.sdf next to the PDB)")
    p.add_argument("--resname", action="append", help="ligand residue name, if the PDB has several; repeatable")
    p.add_argument("--smiles", action="append", default=[],
                   help="[RES:]SMILES reference whose bond orders are copied instead of perceived; repeatable")
    p.add_argument("--charge", action="append", default=[],
                   help="[RES:]N net formal charge (default 0); repeatable")
    p.add_argument("--heavy-only", action="store_true", help="strip hydrogens from the SDF")
    p.add_argument("--compare-obabel", action="store_true",
                   help="perceive the same atoms with Open Babel too and compare InChIKeys")
    p.add_argument("--list", action="store_true", help="list the PDB's HETATM groups and exit")
    return p


def _inventory(path):
    inv = collections.Counter()
    for ln in open(path, errors="replace"):
        if ln.startswith("HETATM") and len(ln) >= 27:
            inv[(ln[17:20].strip(), ln[21].strip(), ln[22:27].strip())] += 1
    return inv


def _obabel_inchikey(lines):
    """Open Babel's own perception of the same atoms, as an independent check."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "lig.pdb")
        with open(p, "w") as fh:
            fh.write("\n".join(l.rstrip("\n") for l in lines) + "\nEND\n")
        try:
            out = subprocess.run(["obabel", p, "-oinchikey"], capture_output=True, text=True, timeout=120)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
    first = out.stdout.strip().splitlines()
    return first[0].strip() if first else None


def run(a, log=print):
    if a.list:
        inv = _inventory(a.pdb)
        kinds = inputs.WATER | inputs.BULK_IONS | inputs.ADDITIVES
        for (r, c, n), k in sorted(inv.items(), key=lambda kv: -kv[1]):
            tag = "  (skipped as solvent/additive)" if r.upper() in kinds else \
                  "  (metal ion)" if r.upper() in inputs.METALS else ""
            log(f"{r:>4s} chain {c or '-':1s} res {n:>5s}   {k:4d} atoms{tag}")
        if not inv:
            log("no HETATM records in this file")
        return

    from .cli import _keyed
    cx = inputs.read_complex(a.pdb, None, a.resname, smiles=_keyed(a.smiles, str),
                             charges=_keyed(a.charge, int))
    for n in cx.notes:
        log(n)

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.pdb)), f"{cx.ligands[0].resname}.sdf")
    w = Chem.SDWriter(out)
    for lg in cx.ligands:
        mol = Chem.RemoveHs(lg.rdmol) if a.heavy_only else Chem.Mol(lg.rdmol)
        mol.SetProp("_Name", lg.resname)
        key = Chem.MolToInchiKey(mol)
        log(f"{lg.resname}: {CalcMolFormula(mol)}, formal charge {lg.formal_charge:+d}, "
            f"MW {Descriptors.MolWt(mol):.2f}")
        rings = mol.GetRingInfo()
        log(f"  rings {rings.NumRings()} {sorted(len(r) for r in rings.AtomRings())}, bonds " +
            ", ".join(f"{c} {t.lower()}" for t, c in collections.Counter(
                str(b.GetBondType()) for b in mol.GetBonds()).most_common()))
        log(f"  SMILES   {Chem.MolToSmiles(mol)}")
        log(f"  InChIKey {key}")
        if a.compare_obabel:
            ob = _obabel_inchikey(lg.lines + pdbligand.conects_for(
                [l.rstrip("\n") for l in open(a.pdb, errors="replace")], pdbligand.serials(lg.lines)))
            if ob is None:
                log("  obabel   not available, comparison skipped")
            elif ob.split("-")[0] == key.split("-")[0]:
                log(f"  obabel   {ob}  - skeleton agrees")
            else:
                log(f"  obabel   {ob}  - DISAGREES; check the bond orders by hand")
                print(f"warning: Open Babel and RDKit disagree on {lg.resname}", file=sys.stderr)
        w.write(mol)
    w.close()
    log(f"wrote {out}")
