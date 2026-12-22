import math

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from conftest import toy_system
from ligtop import quality


def test_kabsch_rmsd_invariant_to_rotation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(8, 3))
    th = 0.7
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    assert quality.kabsch_rmsd(a, a @ R.T + 3.0) == pytest.approx(0.0, abs=1e-6)
    assert quality.kabsch_rmsd(a, a + rng.normal(scale=0.1, size=a.shape)) > 0.01


def test_dihedral():
    x = np.array([[1.0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, 1]])
    assert math.degrees(quality.dihedral(x, [0, 1, 2, 3])) == pytest.approx(-90.0) or \
        math.degrees(quality.dihedral(x, [0, 1, 2, 3])) == pytest.approx(90.0)
    x2 = np.array([[1.0, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]])
    assert math.degrees(quality.dihedral(x2, [0, 1, 2, 3])) == pytest.approx(0.0, abs=1e-9)


def test_charge_checks(ethanol):
    q = np.array([-0.27, 0.05, -0.65, 0.09, 0.09, 0.09, 0.09, 0.09, 0.42])
    assert quality.charge_checks(ethanol, q) == []
    bad = q.copy()
    bad[2], bad[8] = 0.3, -0.1          # positive O, negative polar H
    flags = quality.charge_checks(ethanol, bad)
    assert any("O1 (O)" in f for f in flags) and any("polar H" in f for f in flags)
    assert any("net charge" in f for f in flags)
    big = q.copy()
    big[0], big[1] = -1.9, 1.73
    assert any("> 1.5" in f for f in quality.charge_checks(ethanol, big))


def test_charge_check_nitrogen():
    m = Chem.AddHs(Chem.MolFromSmiles("CN"))
    q = np.zeros(m.GetNumAtoms())
    q[1] = 0.3
    q[0] = -0.3
    assert any("nitrogen" in f for f in quality.charge_checks(m, q))


def test_charges_input_order(ethanol):
    q = [-0.27, 0.05, -0.65, 0.09, 0.09, 0.09, 0.09, 0.09, 0.42]
    s = toy_system(ethanol, q)
    order = list(range(9))[::-1]
    got = quality.charges_input_order(dict(lig_system=s, lig_order=order))
    assert np.allclose(got, q[::-1])
    assert np.allclose(quality.charges_input_order(dict(lig_system=s)), q)


def test_minimize_and_geometry_check(ethanol):
    s = toy_system(ethanol)
    x0 = ethanol.GetConformer().GetPositions()
    route = dict(lig_system=s, lig_order=None)
    assert quality.geometry_check(route, ethanol, x0) < 0.05
    rng = np.random.default_rng(1)
    e, x = quality.minimize(s, x0 + rng.normal(scale=0.05, size=x0.shape), list(range(9)))
    assert e < 1.0 and quality.kabsch_rmsd(x, x0) < 0.1


def _scan(tmp_path, mol, idx, angles):
    p = tmp_path / "scan.xyz"
    lines = []
    for k, ang in enumerate(angles):
        m = Chem.Mol(mol)
        rdMolTransforms.SetDihedralDeg(m.GetConformer(), *idx, ang)
        x = m.GetConformer().GetPositions()
        e = -100.0 + 0.002 * (1 + math.cos(math.radians(3 * ang)))
        lines += [str(m.GetNumAtoms()), f"frame {k} E {e:.10f}"]
        lines += [f"{a.GetSymbol()} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for a, p in zip(m.GetAtoms(), x)]
        lines.append("")
    p.write_text("\n".join(lines))
    return str(p)


def test_read_scan_and_scan_check(tmp_path, ethanol):
    idx = (0, 1, 2, 8)
    path = _scan(tmp_path, ethanol, idx, [-180, -120, -60, 0, 60, 120])
    frames = quality.read_scan(path)
    assert len(frames) == 6 and frames[0][0].shape == (9, 3)
    route = dict(lig_system=toy_system(ethanol), lig_order=None)
    r = quality.scan_check(route, ethanol, path, [i + 1 for i in idx])
    assert r["n"] == 6 and np.isfinite(r["rmse"]) and len(r["angle"]) == 6
    assert r["angle"] == sorted(r["angle"])
    bad = tmp_path / "bad.xyz"
    bad.write_text("1\nno energy\nC 0 0 0\n")
    with pytest.raises(SystemExit):
        quality.read_scan(str(bad))


def test_scores():
    cg = dict(assign=dict(scheme="cgenff", max_penalty=60, max_charge_penalty=25), charge_flags=["x"],
              geom_rmsd=0.2, scans=[dict(rmse=1.0), dict(rmse=0.5)])
    s, parts = quality.score_ligand(cg)
    assert parts == dict(assignment=8, charges=10, geometry=2.0, torsions=3.75) and s == 23.75
    gaff = dict(assign=dict(scheme="parmchk2", max_penalty=20, missing=["a"]))
    assert quality.score_ligand(gaff)[1]["assignment"] == 5
    assert quality.score_ligand({})[0] == 0
    route = dict(ligands=[dict(cg), dict(gaff)])
    total, parts = quality.score_route(route)
    assert total == 28.75 and parts["assignment"] == 13
    assert route["ligands"][0]["score"] == 23.75
