import os
import sys

import numpy as np
import openmm
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import toydata  # noqa: E402


def toy_system(mol, charges=None):
    """OpenMM system for an RDKit molecule: harmonic bonds and angles at the current geometry, n=3 torsions
    and (optionally) charges with 1-4 exceptions. Enough for minimization and energy tests."""
    x = mol.GetConformer().GetPositions() * 0.1
    s = openmm.System()
    for a in mol.GetAtoms():
        s.addParticle(a.GetMass())
    hb, ha, pt = openmm.HarmonicBondForce(), openmm.HarmonicAngleForce(), openmm.PeriodicTorsionForce()
    nb = {a.GetIdx(): [n.GetIdx() for n in a.GetNeighbors()] for a in mol.GetAtoms()}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        hb.addBond(i, j, float(np.linalg.norm(x[i] - x[j])), 2e5)
    for j, ns in nb.items():
        for i in ns:
            for k in ns:
                if i < k:
                    u, v = x[i] - x[j], x[k] - x[j]
                    th = float(np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))
                    ha.addAngle(i, j, k, th, 400.0)
    pairs14 = set()
    for b in mol.GetBonds():
        j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for i in nb[j]:
            for l in nb[k]:
                if i != k and l != j and i != l:
                    pt.addTorsion(i, j, k, l, 3, 0.0, 1.5)
                    pairs14.add((min(i, l), max(i, l)))
    for f in (hb, ha, pt):
        s.addForce(f)
    if charges is not None:
        nbf = openmm.NonbondedForce()
        nbf.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
        for q in charges:
            nbf.addParticle(q, 0.3, 0.2)
        excl = {(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                for b in mol.GetBonds()}
        for j, ns in nb.items():
            for i in ns:
                for k in ns:
                    if i < k:
                        excl.add((i, k))
        for i, k in excl - pairs14:
            nbf.addException(i, k, 0.0, 0.1, 0.0)
        for i, k in pairs14 - excl:
            nbf.addException(i, k, charges[i] * charges[k] / 1.2, 0.3, 0.1)
        s.addForce(nbf)
    return s


@pytest.fixture
def ethanol():
    return toydata.ethanol()


@pytest.fixture
def toy_str():
    return toydata.TOY_STR


@pytest.fixture
def cgenff_case(tmp_path, ethanol):
    """complex.pdb + lig.sdf + a CHARMM-GUI-like folder + the ligand .str, all for the toy ethanol."""
    pdb, sdf, lig = toydata.write_complex(str(tmp_path), ethanol)
    cg = toydata.write_charmm_gui(str(tmp_path / "cg"), lig)
    s = tmp_path / "lig.str"
    s.write_text(toydata.TOY_STR)
    return dict(pdb=pdb, sdf=sdf, cg=cg, str=str(s), lig=lig, dir=tmp_path)
