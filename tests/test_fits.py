"""CGenFF route and the `ligtop fit` steps on the toy ethanol (synthetic CHARMM-GUI folder)."""
import math

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from conftest import toy_system
from ligtop import charmm_gaps, cli, ffbuild, inputs, quality
from ligtop.qmfit import charges, core, rings, torsions
from ligtop.qmfit import cli as fitcli

OH = core.key(("CG331", "CG321", "OG311", "HGP1"))


@pytest.fixture
def lig(cgenff_case):
    c = cgenff_case
    return core.Ligand(c["pdb"], c["sdf"], c["cg"], c["str"], workdir=str(c["dir"] / "work"), log=lambda *a: None)


def test_build_cgenff(cgenff_case):
    c = cgenff_case
    cx = inputs.read_complex(c["pdb"], c["sdf"])
    r = ffbuild.build_cgenff(c["cg"], cx.ligands, str(c["dir"] / "w"), lambda *a: None, c["str"])
    assert r["kind"] == "cgenff" and r["water"] == "charmm" and "(corrected .str)" in r["ff_label"]
    le = r["ligands"][0]
    assert le["lig_order"] == list(range(9)) and le["assign"]["max_penalty"] == 60.0
    q = quality.charges_input_order(le)
    assert q.sum() == pytest.approx(0.0, abs=1e-6)
    assert quality.charge_checks(cx.ligands[0].rdmol, q) == []
    assert quality.geometry_check(le, cx.ligands[0].rdmol, cx.ligands[0].xyz) < 0.5
    other = ffbuild._cgenff_text(c["cg"], None, "LIG")
    assert "RESI LIG" in other and ffbuild._cgenff_text(c["cg"], None, "XXX") == ""


def test_ligand_queries(lig):
    assert lig.names == ["C1", "C2", "O1", "H11", "H12", "H13", "H21", "H22", "HO1"]
    assert lig.types(2) == "OG311"
    inst = lig.dihedral_instances()
    assert len(inst[OH]) == 1 and set(inst[OH][0]) == {0, 1, 2, 8}
    assert len(lig.angle_instances(("CG331", "CG321", "OG311"))) == 1
    assert lig.ring_atoms() == set() and lig.ring_dihedrals() == []
    cur = lig.current_coefs([OH, core.key(("HGA3", "CG331", "CG321", "HGA2"))])
    assert cur[OH] == {1: 1.13, 2: 0.14, 3: 0.24}
    assert lig.rmsd(lig.pose, lig.pose) == pytest.approx(0.0, abs=1e-6)


def test_builder_changes_energy(lig):
    build = lig.builder([OH], [("CG331", "CG321", "OG311")])
    x = lig.pose
    e0, _ = lig.minimize(build({OH: {1: 1.13, 2: 0.14, 3: 0.24}}), x)
    e1, _ = lig.minimize(build({OH: {1: 5.0}}, {("CG331", "CG321", "OG311"): (75.7, 100.0)}), x)
    assert e0 != pytest.approx(e1)
    f = lig.restrain([[0, 1, 2, 8]], x)
    assert f.getNumTorsions() == 1


def _scan_file(path, lig, idx, step=60):
    lines = []
    for ang in range(-180, 180, step):
        m = Chem.Mol(lig.rdmol)
        rdMolTransforms.SetDihedralDeg(m.GetConformer(), *idx, float(ang))
        e = -154.0 + 0.0015 * (1 + math.cos(math.radians(3 * ang))) + 0.0004 * (1 + math.cos(math.radians(ang)))
        x = m.GetConformer().GetPositions()
        lines += [str(m.GetNumAtoms()), f"scan {ang} E {e:.10f}"]
        lines += [f"{a.GetSymbol()} {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for a, v in zip(m.GetAtoms(), x)]
    open(path, "w").write("\n".join(lines) + "\n")
    return path


def test_fit_torsions(lig, tmp_path):
    idx1 = (1, 2, 3, 9)
    assert set(torsions.auto_types(lig, idx1)) == {OH, core.key(("HGA2", "CG321", "OG311", "HGP1"))}
    assert torsions.auto_types(lig, idx1, min_penalty=10.0) == [OH]
    assert torsions.auto_types(lig, idx1, min_penalty=100.0) == []
    scan = _scan_file(str(tmp_path / "scan.xyz"), lig, [i - 1 for i in idx1])
    coefs, rep = torsions.fit_torsions(lig, [(scan, idx1)], max_iter=3, log=lambda *a: None)
    path, before, after, ang, qm, mm = rep[0]
    assert set(coefs[OH]) == {1, 2, 3, 4} and after <= before + 1e-6 and len(ang) == 6
    with pytest.raises(SystemExit, match="no .str dihedral types"):
        torsions.fit_torsions(lig, [(scan, (4, 1, 2, 7))], types=[[]], log=lambda *a: None)


def test_fit_rings_and_helpers(lig):
    a = ("CG331", "CG321", "OG311")
    x0 = lig.pose
    m = Chem.Mol(lig.rdmol)
    rdMolTransforms.SetDihedralDeg(m.GetConformer(), 0, 1, 2, 8, 60.0)
    x1 = m.GetConformer().GetPositions()
    targets = [dict(name="A", start=x0, target=x0, energy=-154.0),
               dict(name="B", start=x1, target=x1, energy=-153.999),
               dict(name="B->A", start=x1, target=x0, energy=None)]
    coefs, ang, summ = rings.fit_rings(lig, targets, [OH], {core.key(a): 75.7}, starts=(110.0,), maxfev=40,
                                       log=lambda *s: None)
    assert OH in coefs and core.key(a) in ang and 90 < ang[core.key(a)][1] < 130
    with pytest.raises(SystemExit, match="needs a QM energy"):
        rings.fit_rings(lig, targets[2:], [OH], log=lambda *s: None)
    assert rings.lig_angle(lig, a) == pytest.approx(110.1)
    with pytest.raises(SystemExit):
        rings.lig_angle(lig, ("X", "Y", "Z"))
    assert rings.auto_ring_types(lig) == []
    assert rings.suspicious_angles(lig, x0) == {}


def test_ring_signature_and_conf_search():
    m = Chem.AddHs(Chem.MolFromSmiles("C1CCCCC1"))
    AllChem.EmbedMolecule(m, randomSeed=5)
    AllChem.MMFFOptimizeMolecule(m)
    x = m.GetConformer().GetPositions()
    sig = rings.ring_signature(x, m)
    assert len(sig) == 6 and all(40 < abs(v) < 70 for v in sig)        # chair
    assert rings._sig_dist(sig, sig) == 0.0
    assert rings._sig_dist(np.array([179.0]), np.array([-179.0])) == pytest.approx(2.0)
    s = toy_system(m)
    cl = rings.conf_search(s, list(range(m.GetNumAtoms())), m, {"chair": x}, n_conf=6, seed=1)
    assert cl and cl[0]["label"] == "chair" and sum(c["count"] for c in cl) == 6
    assert all(cl[i]["e"] <= cl[i + 1]["e"] for i in range(len(cl) - 1))


def test_charge_helpers(toy_str):
    xs = [1.6, 1.8, 2.0, 2.2]
    ys = [(v - 1.9) ** 2 - 3 for v in xs]
    x0, y0 = charges.parabola_min(xs, ys)
    assert x0 == pytest.approx(1.9) and y0 == pytest.approx(-3.0)
    assert charges.parabola_min([1, 2, 3], [0, 1, 0]) == (1, 0.0)        # no minimum: lowest point
    g = charges.auto_groups(toy_str, ["O1", "HO1"])
    assert g == [("C2", "O1", "HO1")]


def test_fit_cli_torsions_and_confsearch(cgenff_case, lig, tmp_path, capsys):
    c = cgenff_case
    scan = _scan_file(str(tmp_path / "s.xyz"), lig, [0, 1, 2, 8], step=90)
    common = ["--complex", c["pdb"], "--ligand", c["sdf"], "--charmm-gui", c["cg"], "--str", c["str"]]
    out = tmp_path / "t.str"
    a = cli.parse_args(["fit", "torsions", *common, "--scan", f"{scan}:1,2,3,9", "-o", str(out)])
    assert fitcli.run(a, log=lambda *s: None) == str(out)
    text = out.read_text()
    assert "fitted to QM torsion scan" in text and "(fitted: QM torsions)" in text
    ref = tmp_path / "ref.xyz"
    core.write_xyz(str(ref), [x.GetSymbol() for x in lig.rdmol.GetAtoms()], lig.pose, "ref E -154.0")
    a = cli.parse_args(["fit", "confsearch", *common, "--ref", f"A={ref}", "--n", "4", "--write", "2",
                        str(tmp_path / "shapes")])
    logs = []
    assert fitcli.run(a, log=logs.append) is None
    assert any("ring shapes from 4 starts" in s for s in logs)
    assert fitcli._types(["A-B-C-D"]) == [("A", "B", "C", "D")] and fitcli._types(None) is None


def test_fit_cli_relax_energy(cgenff_case, lig, tmp_path):
    c = cgenff_case
    A = tmp_path / "A.xyz"
    core.write_xyz(str(A), [x.GetSymbol() for x in lig.rdmol.GetAtoms()], lig.pose, "A E -154.0")
    m = Chem.Mol(lig.rdmol)
    rdMolTransforms.SetDihedralDeg(m.GetConformer(), 0, 1, 2, 8, 70.0)
    S = tmp_path / "S.xyz"
    core.write_xyz(str(S), [x.GetSymbol() for x in m.GetAtoms()], m.GetConformer().GetPositions(), "start")
    a = cli.parse_args(["fit", "rings", "--complex", c["pdb"], "--ligand", c["sdf"], "--charmm-gui", c["cg"],
                        "--str", c["str"], "-o", str(tmp_path / "r.str"), "--conf", f"A={A}",
                        "--relax", f"S={S}:A+E", "--types", "CG331-CG321-OG311-HGP1", "--maxfev", "20",
                        "--angle", "CG331-CG321-OG311"])
    logs = []
    fitcli.run(a, log=logs.append)
    start = [s for s in logs if "start:" in s][0]
    assert "S->A" in start and "dE MM" in start          # the relax target carries A's energy
    assert "theta0" in " ".join(logs)


def test_fit_cli_bad_conf(cgenff_case, tmp_path):
    c = cgenff_case
    bad = tmp_path / "bad.xyz"
    bad.write_text("1\nno energy\nC 0 0 0\n")
    a = cli.parse_args(["fit", "rings", "--complex", c["pdb"], "--ligand", c["sdf"], "--charmm-gui", c["cg"],
                        "--str", c["str"], "--conf", f"A={bad}"])
    with pytest.raises(SystemExit, match="no 'E <hartree>'"):
        fitcli.run(a, log=lambda *s: None)


def test_charmm_gaps_geometry():
    a, b, c = np.array([0.0, 1, 0]), np.array([0.0, 0, 0]), np.array([1.0, 0, 0])
    d = charmm_gaps._nerf(a, b, c, 1.5, 110.0, 180.0)
    assert np.linalg.norm(d - c) == pytest.approx(1.5)
    ang = math.degrees(math.acos(np.dot(b - c, d - c) / np.linalg.norm(b - c) / 1.5))
    assert ang == pytest.approx(110.0)
    t = charmm_gaps._place_trigonal(b, a, c, 1.0)
    assert np.linalg.norm(t - b) == pytest.approx(1.0) and t[0] < 0 and t[1] < 0
    p1, p2 = charmm_gaps._place_tetrahedral(b, a, c, 1.0)
    assert np.linalg.norm(p1 - b) == pytest.approx(1.0) and not np.allclose(p1, p2)


def test_read_patch(tmp_path):
    rtf = tmp_path / "top.rtf"
    rtf.write_text("RESI ALA 0\nATOM N NH1 -0.47\n\nPRES CTER -1.00\nGROUP\nATOM C CC 0.34\nATOM OT1 OC -0.67\n"
                   "DELETE ATOM O\nBOND C OT1 C OT2\nIMPR OT1 CA OT2 C\nCMAP -C N CA C N CA C +N\n\nPRES NTER 1\n")
    p = charmm_gaps.read_patch(str(rtf), "CTER")
    assert p["atoms"]["OT1"] == ("OC", -0.67) and p["delete"] == ["O"]
    assert p["bonds"] == [("C", "OT1"), ("C", "OT2")] and len(p["impr"]) == 1 and len(p["cmap"]) == 1
    with pytest.raises(SystemExit):
        charmm_gaps.read_patch(str(rtf), "GLYP")


def test_build_cgenff_route_without_gromacs(cgenff_case, lig, tmp_path):
    """`ligtop build` with only the CGenFF route and no system written: inputs, scoring, QM checks, report."""
    c = cgenff_case
    opt = tmp_path / "opt.xyz"
    core.write_xyz(str(opt), [x.GetSymbol() for x in lig.rdmol.GetAtoms()], lig.pose, "opt E -154.0")
    scan = _scan_file(str(tmp_path / "s.xyz"), lig, [0, 1, 2, 8], step=90)
    out = tmp_path / "out"
    cli.main(["build", c["pdb"], "--ligand", c["sdf"], "--charmm-gui", c["cg"], "--cgenff-str", c["str"],
              "--routes", "cgenff,bogus", "--build", "none", "--qm-opt", str(opt), "--qm-scan", f"{scan}:1,2,3,9",
              "--protonation", "openmm", "-o", str(out)])
    import json
    rep = json.loads((out / "report.json").read_text())
    assert rep["recommended"] == "cgenff" and rep["routes"][0]["ligands"][0]["scans"][0]["rmse"] >= 0
    assert "QM-optimized" in rep["geom_ref"]["LIG"] and (out / "report.html").exists()


def test_build_requires_charmm_gui_for_cgenff_only(cgenff_case, tmp_path):
    c = cgenff_case
    with pytest.raises(SystemExit, match="No route can be built"):
        cli.main(["build", c["pdb"], "--ligand", c["sdf"], "--routes", "cgenff", "-o", str(tmp_path / "o")])


def test_fix_gaps_nothing_to_fix(cgenff_case, tmp_path, capsys):
    c = cgenff_case
    cli.main(["fix-gaps", c["cg"], "-o", str(tmp_path / "fixed")])
    assert "nothing to fix" in capsys.readouterr().out
