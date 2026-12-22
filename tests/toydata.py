"""Small synthetic inputs for the tests: a toy CGenFF ethanol (.str), a peptide, a complex PDB + SDF, and a
CHARMM-GUI-like folder (toppar.str, ligand stream, PSF/CRD) that ffbuild.build_cgenff can read."""
from __future__ import annotations

import os

import numpy as np
import parmed
from parmed.topologyobjects import Angle, Dihedral
from rdkit import Chem
from rdkit.Chem import AllChem

NAMES = ["C1", "C2", "O1", "H11", "H12", "H13", "H21", "H22", "HO1"]

TOY_STR = """* toy CGenFF ethanol for ligtop tests
*
read rtf card append
* topology
*
36 1

MASS  -1  CG331     12.01100 C
MASS  -1  CG321     12.01100 C
MASS  -1  OG311     15.99940 O
MASS  -1  HGA3       1.00800 H
MASS  -1  HGA2       1.00800 H
MASS  -1  HGP1       1.00800 H

RESI LIG          0.000 ! param penalty=  60.000 ; charge penalty=  25.000
GROUP
ATOM C1     CG331  -0.270 !    0.000
ATOM C2     CG321   0.050 !   25.000
ATOM O1     OG311  -0.650 !   10.000
ATOM H11    HGA3    0.090 !    0.000
ATOM H12    HGA3    0.090 !    0.000
ATOM H13    HGA3    0.090 !    0.000
ATOM H21    HGA2    0.090 !    0.000
ATOM H22    HGA2    0.090 !    0.000
ATOM HO1    HGP1    0.420 !    0.000

BOND C1   C2
BOND C2   O1
BOND C1   H11
BOND C1   H12
BOND C1   H13
BOND C2   H21
BOND C2   H22
BOND O1   HO1

END

read param card flex append
* parameters
*

BONDS
CG331  CG321   222.50     1.5280
CG331  HGA3    322.00     1.1110
CG321  HGA2    309.00     1.1110
CG321  OG311   428.00     1.4200
OG311  HGP1    545.00     0.9600

ANGLES
HGA3   CG331  HGA3     35.50    108.40    5.40   1.80200
HGA3   CG331  CG321    34.60    110.10   22.53   2.17900
CG331  CG321  HGA2     34.60    110.10   22.53   2.17900
HGA2   CG321  HGA2     35.50    109.00    5.40   1.80200
CG331  CG321  OG311    75.70    110.10 ! from CG321 CG321 OG311, penalty= 12.0
HGA2   CG321  OG311    45.90    108.89
CG321  OG311  HGP1     50.00    106.00

DIHEDRALS
HGA3   CG331  CG321  HGA2       0.1600  3     0.00
HGA3   CG331  CG321  OG311      0.1600  3     0.00
CG331  CG321  OG311  HGP1       1.1300  1     0.00 ! from CG321 CG321 OG311 HGP1, penalty= 60.0
CG331  CG321  OG311  HGP1       0.1400  2     0.00 ! from CG321 CG321 OG311 HGP1, penalty= 60.0
CG331  CG321  OG311  HGP1       0.2400  3     0.00 ! from CG321 CG321 OG311 HGP1, penalty= 60.0
HGA2   CG321  OG311  HGP1       0.1800  3     0.00

IMPROPERS

NONBONDED nbxmod  5 atom cdiel fshift vatom vdistance vfswitch -
cutnb 14.0 ctofnb 12.0 ctonnb 10.0 eps 1.0 e14fac 1.0 wmin 1.5
CG331    0.0       -0.0780     2.0500   0.0 -0.01 1.9
CG321    0.0       -0.0560     2.0100   0.0 -0.01 1.9
OG311    0.0       -0.1921     1.7650
HGA3     0.0       -0.0240     1.3400
HGA2     0.0       -0.0350     1.3400
HGP1     0.0       -0.0460     0.2245

END
RETURN
"""


def ethanol():
    """Ethanol with explicit H, embedded, atoms in NAMES order (input order of the tests)."""
    m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(m, randomSeed=11)
    AllChem.MMFFOptimizeMolecule(m)
    # RDKit order: C, C, O, H(C1)x3, H(C2)x2, H(O)
    for a, n in zip(m.GetAtoms(), NAMES):
        a.SetProp("_Name", n)
    return m


def peptide(seq="GEHKA"):
    m = Chem.AddHs(Chem.MolFromSequence(seq))
    AllChem.EmbedMolecule(m, randomSeed=3)
    return Chem.RemoveHs(m)


def peptide_pdb_lines(seq="GEHKA", chain="A"):
    m = peptide(seq)
    for a in m.GetAtoms():
        a.GetPDBResidueInfo().SetChainId(chain)
    return [l for l in Chem.MolToPDBBlock(m).splitlines() if l.startswith("ATOM")]


def ligand_pdb_lines(mol, resname="LIG", chain="B", resnum=1, names=None, heavy_only=False):
    names = names or [a.GetProp("_Name") for a in mol.GetAtoms()]
    x = mol.GetConformer().GetPositions()
    out = []
    for i, a in enumerate(mol.GetAtoms()):
        if heavy_only and a.GetAtomicNum() == 1:
            continue
        el = a.GetSymbol()
        out.append(f"HETATM{i + 1:5d} {names[i]:<4s} {resname:>3s} {chain}{resnum:4d}    "
                   f"{x[i][0]:8.3f}{x[i][1]:8.3f}{x[i][2]:8.3f}  1.00  0.00          {el:>2s}")
    return out


def place(mol, center):
    """Translate the conformer so its centroid is at center."""
    m = Chem.Mol(mol)
    c = m.GetConformer()
    x = c.GetPositions()
    x = x - x.mean(0) + np.asarray(center)
    for i, p in enumerate(x):
        c.SetAtomPosition(i, p.tolist())
    return m


def write_complex(d, lig, extra_het=(), seq="GEHKA", lig_kw=None):
    """complex.pdb (peptide + ligand 15 A away) and lig.sdf; returns their paths and the placed ligand."""
    pep = peptide_pdb_lines(seq)
    px = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in pep])
    lig = place(lig, px.mean(0) + np.array([0.0, 0.0, 30.0]))
    pdb = os.path.join(d, "complex.pdb")
    with open(pdb, "w") as f:
        f.write("\n".join(pep + ["TER"] + ligand_pdb_lines(lig, **(lig_kw or {})) + list(extra_het) + ["END"]) + "\n")
    sdf = os.path.join(d, "lig.sdf")
    w = Chem.SDWriter(sdf)
    w.write(lig)
    w.close()
    return pdb, sdf, lig


def _autogen(struct):
    """Angles and proper dihedrals from the bond graph (CHARMM autogenerate)."""
    nb = {a.idx: [] for a in struct.atoms}
    for b in struct.bonds:
        nb[b.atom1.idx].append(b.atom2.idx)
        nb[b.atom2.idx].append(b.atom1.idx)
    at = struct.atoms
    for j in nb:
        for i in nb[j]:
            for k in nb[j]:
                if i < k:
                    struct.angles.append(Angle(at[i], at[j], at[k]))
    for b in struct.bonds:
        j, k = b.atom1.idx, b.atom2.idx
        for i in nb[j]:
            for l in nb[k]:
                if i != k and l != j and i != l:
                    struct.dihedrals.append(Dihedral(at[i], at[j], at[k], at[l]))


def write_charmm_gui(d, lig, str_text=TOY_STR):
    """A minimal CHARMM-GUI-like folder holding only the ligand: toppar.str, lig/lig.str, step1 PSF and CRD."""
    os.makedirs(os.path.join(d, "lig"), exist_ok=True)
    open(os.path.join(d, "lig", "lig.str"), "w").write(str_text)
    open(os.path.join(d, "toppar.str"), "w").write("* toppar\n*\nstream lig/lig.str\n")
    params = parmed.charmm.CharmmParameterSet(os.path.join(d, "lig", "lig.str"))
    st = params.residues["LIG"].to_structure()
    pos = {a.GetProp("_Name"): p for a, p in zip(lig.GetAtoms(), lig.GetConformer().GetPositions())}
    st.coordinates = np.array([pos[a.name] for a in st.atoms])
    for a in st.atoms:
        a.residue.segid = "HETA"
    _autogen(st)
    psf = parmed.charmm.CharmmPsfFile.from_structure(st)
    psf.write_psf(os.path.join(d, "step1_pdbreader.psf"))
    parmed.charmm.CharmmCrdFile.write(st, os.path.join(d, "step1_pdbreader.crd"))
    return d
