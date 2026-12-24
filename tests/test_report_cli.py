import json
import tarfile
import types

import numpy as np
import parmed
import pytest

from ligtop import __version__, cli, ffbuild, report


def _summary():
    lig = dict(resname="LIG", assign=dict(scheme="cgenff", max_penalty=60.0, max_charge_penalty=25.0,
                                          worst=[(60.0, "A B C D")]),
               charge_flags=["O1 (O) has charge +0.100"], geom_rmsd=0.12, charges=[0.1, -0.1],
               scans=[dict(rmse=0.5, atoms=[1, 2, 3, 4], angle=[-180, 0, 180], qm=[0.0, 3.0, 0.0],
                           mm=[0.0, 2.5, 0.1])])
    lig2 = dict(resname="LIG", assign=dict(scheme="parmchk2", max_penalty=5.0, n_guessed=2, missing=[]),
                charges=[0.15, -0.15], geom_rmsd=None)
    lig3 = dict(resname="LIG", assign=None, charges=[0.5, -0.5])
    return dict(name="c.pdb", recommended="cgenff", recommended_label="CHARMM", recommend_reason="best",
                geom_ref={"LIG": "input"}, notes=["a <note>"], built=["/x/cgenff"], validation={"k": "v"},
                atom_names={"LIG": ["C1", "O1"]},
                routes=[dict(kind="cgenff", ff_label="CHARMM", score=1.0, ligands=[lig]),
                        dict(kind="gaff2", ff_label="GAFF2", score=2.0, ligands=[lig2]),
                        dict(kind="openff", ff_label="OpenFF", score=3.0, ligands=[lig3])])


def test_report_write(tmp_path):
    h, j = tmp_path / "r.html", tmp_path / "r.json"
    report.write(str(h), str(j), _summary())
    text = h.read_text()
    assert "<svg" in text and "a &lt;note&gt;" in text and "class=' best'" in text
    assert "class='warn'" in text                       # charges differ by > 0.3 between routes
    assert "2 guessed terms" in text and "SMIRKS-based" in text
    assert json.loads(j.read_text())["recommended"] == "cgenff"
    assert report._svg_scan(dict(angle=[], qm=[], mm=[])) == ""


def test_parse_args():
    a = cli.parse_args(["build", "c.pdb", "--ligand", "l.sdf", "--qm-scan", "s.xyz:1,2,3,4"])
    assert a.cmd == "build" and a.ligand == ["l.sdf"] and a.routes == "openff,gaff2,cgenff"
    f = cli.parse_args(["fit", "rings", "--complex", "c", "--ligand", "l", "--charmm-gui", "g", "--str", "s",
                        "--conf", "A=a.xyz", "--relax", "C=c.xyz:A+E"])
    assert f.fitcmd == "rings" and f.relax == ["C=c.xyz:A+E"] and f.maxfev == 4000
    g = cli.parse_args(["fix-gaps", "x.tgz", "-o", "out"])
    assert g.caps == "neutral"
    b = cli.parse_args(["build", "c.pdb", "--ligand-smiles", "LIG:CCO", "--ligand-charge", "-1"])
    assert b.ligand is None and b.ligand_smiles == ["LIG:CCO"] and b.ligand_charge == ["-1"]
    with pytest.raises(SystemExit):
        cli.parse_args(["build"])  # the complex PDB is still required
    assert __version__.count(".") == 2


def test_qm_args():
    ligs = [types.SimpleNamespace(resname="LIG"), types.SimpleNamespace(resname="L02")]
    assert cli._qm_args(["a.xyz"], ligs, False) == [("LIG", "a.xyz", None)]
    assert cli._qm_args(["L02:s.xyz:1,2,3,4"], ligs, True) == [("L02", "s.xyz", [1, 2, 3, 4])]


def test_xyz_helpers_and_long_bonds(tmp_path):
    p = tmp_path / "a.xyz"
    p.write_text("2\nopt E -1.5\nC 0 0 0\nO 1.2 0 0\n")
    assert cli._has_energy(str(p))
    assert np.allclose(cli._read_xyz(str(p))[1], [1.2, 0, 0])
    st = parmed.Structure()
    for i, n in enumerate(("C", "N")):
        st.add_atom(parmed.Atom(name=n, atomic_number=6), "ALA", i + 1)
    st.bonds.append(parmed.Bond(st.atoms[0], st.atoms[1]))
    st.coordinates = np.array([[0.0, 0, 0], [1.3, 0, 0]])
    assert cli.long_bonds(st) == []
    st.coordinates = np.array([[0.0, 0, 0], [9.0, 0, 0]])
    assert "9.0 A" in cli.long_bonds(st)[0]


def test_cgenff_penalties(toy_str):
    p = ffbuild.cgenff_penalties(toy_str)
    assert p["max_penalty"] == 60.0 and p["max_charge_penalty"] == 25.0 and p["n_over_50"] == 1
    # atom types only: no RESI header line, no force constant in the angle's name
    assert p["worst"] == [(60.0, "CG331 CG321 OG311 HGP1"), (12.0, "CG331 CG321 OG311")] and p["n_10_50"] == 1
    p2 = ffbuild.cgenff_penalties("ATOM C1 CG331 -0.27 ! 12.0\n")
    assert p2["max_charge_penalty"] == 12.0 and p2["max_penalty"] == 0.0


def test_open_charmmgui(tmp_path, cgenff_case):
    cg = cgenff_case["cg"]
    assert ffbuild.open_charmmgui(cg, str(tmp_path)) == cg
    tgz = tmp_path / "cg.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(cg, arcname="charmm-gui-123")
    d = ffbuild.open_charmmgui(str(tgz), str(tmp_path / "w"))
    assert d.endswith("charmm-gui-123")
    assert [p.split("/")[-1] for p in ffbuild._toppar_files(d)] == ["lig.str"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="toppar.str"):
        ffbuild.open_charmmgui(str(empty), str(tmp_path))


def test_main_fit_dispatch(cgenff_case, tmp_path):
    out = tmp_path / "x.str"
    c = cgenff_case
    cli.main(["fit", "rings", "--complex", c["pdb"], "--ligand", c["sdf"], "--charmm-gui", c["cg"], "--str", c["str"],
              "-o", str(out), "--conf", f"A={_minimum_xyz(c, tmp_path)}",
              "--types", "CG331-CG321-OG311-HGP1", "--maxfev", "20"])
    assert out.exists() and "fitted to QM ring conformers" in out.read_text()


def _minimum_xyz(c, tmp_path):
    p = tmp_path / "A.xyz"
    m = c["lig"]
    x = m.GetConformer().GetPositions()
    p.write_text(f"{m.GetNumAtoms()}\nA E -154.0\n" + "".join(
        f"{a.GetSymbol()} {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for a, v in zip(m.GetAtoms(), x)))
    return str(p)


def test_pdb2sdf_subcommand(tmp_path, ethanol, capsys):
    """`ligtop pdb2sdf` writes the same ligand the SDF-free build would use."""
    import toydata
    from rdkit import Chem
    from ligtop import cli

    pdb, _, lig = toydata.write_complex(str(tmp_path), ethanol)
    out = tmp_path / "out.sdf"
    cli.main(["pdb2sdf", pdb, "-o", str(out)])
    written = Chem.SDMolSupplier(str(out), removeHs=False)[0]
    assert written is not None
    assert Chem.MolToInchiKey(written) == Chem.MolToInchiKey(lig)
    assert written.GetProp("_Name") == "LIG"
    text = capsys.readouterr().out
    assert "InChIKey" in text and "perceived from the PDB" in text

    cli.main(["pdb2sdf", pdb, "--list"])
    assert "LIG chain" in capsys.readouterr().out


def test_pdb2sdf_heavy_only(tmp_path, ethanol):
    from rdkit import Chem
    import toydata
    from ligtop import cli

    pdb, _, _ = toydata.write_complex(str(tmp_path), ethanol)
    out = tmp_path / "heavy.sdf"
    cli.main(["pdb2sdf", pdb, "-o", str(out), "--heavy-only"])
    m = Chem.SDMolSupplier(str(out), removeHs=False)[0]
    assert all(a.GetAtomicNum() != 1 for a in m.GetAtoms())
