import numpy as np
import openmm
import pytest

from ligtop.qmfit import core


def test_key_and_tname():
    assert core.key(("D", "C", "B", "A")) == ("A", "B", "C", "D")
    assert core.key(["A", "B", "C"]) == ("A", "B", "C")
    assert core.tname(("A", "B")) == "A-B"


def test_atoms_and_bonds(toy_str):
    atoms = core.str_atoms(toy_str)
    assert [a[0] for a in atoms][:3] == ["C1", "C2", "O1"]
    assert atoms[1] == ("C2", "CG321", 0.05, 25.0)
    nb = core.str_bonds(toy_str)
    assert sorted(nb["C2"]) == ["C1", "H21", "H22", "O1"]
    assert nb["HO1"] == ["O1"]


def test_dihedrals_penalties_fitted(toy_str):
    k = core.key(("CG331", "CG321", "OG311", "HGP1"))
    d = core.str_dihedrals(toy_str)
    assert d[k] == {1: 1.13, 2: 0.14, 3: 0.24}
    pen = core.str_penalties(toy_str)
    assert pen[k] == 60.0
    assert core.str_penalties(toy_str, "ANGLES", 3)[core.key(("CG331", "CG321", "OG311"))] == 12.0
    assert core.str_fitted(toy_str) == {}
    assert core.str_dihedrals("no sections") == {}
    assert core.str_penalties("no sections") == {}
    assert core.str_fitted("no sections") == {}


def test_set_dihedrals_replaces_and_adds(toy_str):
    k = core.key(("CG331", "CG321", "OG311", "HGP1"))
    new = core.key(("HGA2", "CG321", "CG331", "HGA3"))
    text = core.set_dihedrals(toy_str, {k: {1: -0.5, 2: 0.001, 3: 0.3}, ("X1", "X2", "X3", "X4"): {2: 1.0}},
                              "fitted to test")
    d = core.str_dihedrals(text)
    assert d[k] == {1: -0.5, 3: 0.3}                       # K below min_k dropped, sign kept via phase
    assert d[("X1", "X2", "X3", "X4")] == {2: 1.0}
    assert d[new] == {3: 0.16}                              # untouched type kept
    assert k in core.str_fitted(text)
    assert "180.00 ! fitted to test" in text
    with pytest.raises(SystemExit):
        core.set_dihedrals("RESI X 0\n", {k: {1: 1.0}}, "x")


def test_angles(toy_str):
    t = ("CG331", "CG321", "OG311")
    assert core.str_angle(toy_str, t) == (75.7, 110.1)
    text = core.set_angle(toy_str, t, 75.7, 105.0, "fitted")
    assert core.str_angle(text, t[::-1]) == (75.7, 105.0)
    assert core.str_fitted(text, "ANGLES", 3)
    no_angles = toy_str.replace("ANGLES\n", "ANGLESX\n").split("ANGLESX")[0] + "DIHEDRALS\nEND\n"
    added = core.set_angle(no_angles, ("A", "B", "C"), 50.0, 100.0, "new")
    assert core.str_angle(added, ("A", "B", "C")) == (50.0, 100.0)
    with pytest.raises(SystemExit):
        core.str_angle(toy_str, ("Q", "Q", "Q"))


def test_str_angle_from_params():
    class P:
        angle_types = {("A", "B", "C"): type("T", (), {"k": 40.0, "theteq": 109.0})()}
    assert core.str_angle("", ("C", "B", "A"), P()) == (40.0, 109.0)


def test_charges_and_header(toy_str):
    text = core.set_charges(toy_str, {"C2": 0.1, "O1": -0.7}, "fitted q")
    atoms = {a[0]: a for a in core.str_atoms(text)}
    assert atoms["C2"][2:] == (0.1, 0.0)
    assert "was -0.650" in text
    text = core.refresh_header(text, "QM charges")
    assert "charge penalty=   0.000" in text
    assert "param penalty=  60.000" in text and "(fitted: QM charges)" in text
    text = core.refresh_header(text, "QM torsions")
    assert "(fitted: QM charges, QM torsions)" in text
    assert core.refresh_header("no resi", "x") == "no resi"


def test_xyz_roundtrip(tmp_path):
    p = tmp_path / "a.xyz"
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, -0.25]])
    core.write_xyz(str(p), ["C", "O"], x, "test E -1.2345678")
    el, y, e = core.read_xyz(str(p))
    assert el == ["C", "O"] and np.allclose(x, y) and e == pytest.approx(-1.2345678)
    core.write_xyz(str(p), ["C", "O"], x, "no energy")
    assert core.read_xyz(str(p))[2] is None


def test_restraint():
    f = core.restraint([(0, 1, 2, 3)], [1.0], k=500.0)
    assert isinstance(f, openmm.CustomTorsionForce)
    assert f.getNumTorsions() == 1 and f.getGlobalParameterDefaultValue(0) == 500.0
