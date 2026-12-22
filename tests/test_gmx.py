import types

import numpy as np
import parmed
import pytest
from parmed.topologyobjects import AtomType

from conftest import toy_system
from ligtop import gmx

TOP = """; test topology
[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
CT  6  12.011  0.0  A  3.4e-01  4.5e-01
HC  1   1.008  0.0  A  2.6e-01  6.5e-02

[ moleculetype ]
; name nrexcl
system1  3

[ atoms ]
1  CT  1  ALA  CA  1  0.0  12.011
2  CT  1  ALA  CB  2  0.0  12.011
3  HC  1  ALA  HA  3  0.0   1.008

[ moleculetype ]
system2  3

[ atoms ]
1  CT  1  LIG  C1  1  0.0  12.011
2  HC  1  LIG  H1  2  0.0   1.008

[ moleculetype ]
system3  1

[ atoms ]
1  ZN  1  ZN  ZN  1  2.0  65.38

[ system ]
test

[ molecules ]
system1  1
system2  1
system3  1
"""


def test_sections_roundtrip():
    secs = gmx._sections(TOP)
    assert secs[0][0] is None and secs[1][0] == "defaults"
    assert gmx._join(secs).strip() == TOP.strip()


def test_finalize_topology_amber(tmp_path):
    p = tmp_path / "topol.top"
    p.write_text(TOP)
    wp = gmx.amber_water_ions()
    assert wp["names"]["O"] == "OW_tip3p" and len(wp["lj"]["NA"]) == 2
    gmx.finalize_topology(str(p), wp, ["LIG"])
    t = p.read_text()
    assert "Protein_chain_A" in t and "ION_ZN" in t and "\nLIG  1" in t.replace("LIG 1", "LIG  1")
    assert "1  1  POSRES_FC_BB" in t and "2  1  POSRES_FC_SC" in t
    assert "3  1  POSRES_FC" not in t                         # hydrogen not restrained
    assert "POSRES_FC_LIG" in t
    assert "OW_tip3p" in t and "[ settles ]" in t
    assert t.index("[ settles ]") < t.index("[ system ]")


def test_finalize_topology_nbfix(tmp_path):
    p = tmp_path / "topol.top"
    p.write_text(TOP)
    wp = dict(names=dict(O="OT", H="HT", NA="SOD", CL="CLA"),
              lj=dict(O=(0.31, 0.6), H=(0.04, 0.19), NA=(0.25, 0.2), CL=(0.4, 0.6)), qO=-0.834, qH=0.417,
              nbfix=[("SOD", "CT", 0.3, 0.1), ("SOD", "XX", 0.3, 0.1)])
    gmx.finalize_topology(str(p), wp, ["LIG"])
    t = p.read_text()
    assert "[ nonbond_params ]" in t and "SOD      CT" in t and "XX" not in t
    p.write_text(TOP.replace("[ moleculetype ]\n; name", "[ nonbond_params ]\nCT CT 1 0.3 0.1\n\n[ moleculetype ]\n; name", 1))
    gmx.finalize_topology(str(p), wp, ["LIG"])
    assert p.read_text().count("[ nonbond_params ]") == 1


def _params():
    ps = parmed.charmm.CharmmParameterSet()
    for name, eps, rmin, e14, r14 in (("OT", -0.1521, 1.7682, None, None), ("HT", -0.046, 0.2245, None, None),
                                      ("SOD", -0.0469, 1.41075, None, None), ("CLA", -0.15, 2.27, None, None),
                                      ("CT", 0.078, 2.05, 0.01, 1.9), ("HA", 0.024, 1.34, None, None)):
        at = AtomType(name, None, 12.0, 6)
        at.set_lj_params(abs(eps), rmin, e14, r14)
        ps.atom_types[name] = at
    ps.atom_types["SOD"].nbfix = {"OT": (3.2, 0.07, None, None)}
    return ps


def test_charmm_water_ions_and_pairtypes(tmp_path):
    ps = _params()
    wp = gmx.charmm_water_ions(ps)
    assert wp["names"]["NA"] == "SOD" and wp["nbfix"][0][:2] == ("SOD", "OT")
    assert wp["lj"]["O"][1] == pytest.approx(0.1521 * 4.184)
    p = tmp_path / "c.top"
    p.write_text("[ atomtypes ]\n\n[ moleculetype ]\nX 3\n")
    st = types.SimpleNamespace(atoms=[types.SimpleNamespace(type=t) for t in ("CT", "HA", "CT")])
    assert gmx.add_charmm_pairtypes(str(p), ps, st) == 2      # CT-CT and CT-HA (CT has 1-4 LJ)
    assert "[ pairtypes ]" in p.read_text()
    st2 = types.SimpleNamespace(atoms=[types.SimpleNamespace(type="HA")])
    assert gmx.add_charmm_pairtypes(str(p), ps, st2) == 0


def test_mdp_and_itp():
    for fam in ("charmm", "amber"):
        f = gmx.mdp_files(fam, temp=300, md_ns=1)
        assert set(f) == {"ions.mdp", "em.mdp", "nvt.mdp", "npt.mdp", "md.mdp"}
        assert "nsteps                  = 500000" in f["md.mdp"]
        assert ("Force-switch" in f["em.mdp"]) == (fam == "charmm")
    itp = gmx.solvent_itp(gmx.amber_water_ions())
    assert "[ settles ]" in itp and "Na_jc" in itp


def test_write_index(tmp_path):
    rows = [(1, "ALA", "CA"), (1, "ALA", "CB"), (2, "LIG", "C1"), (3, "ZN", "ZN"), (4, "SOL", "OW"),
            (5, "NA", "NA")]
    gro = ["test", str(len(rows))] + [f"{r:5d}{res:<5s}{name:>5s}{i + 1:5d}{0.1:8.3f}{0.2:8.3f}{0.3:8.3f}"
                                      for i, (r, res, name) in enumerate(rows)] + ["   3.0   3.0   3.0"]
    g = tmp_path / "s.gro"
    g.write_text("\n".join(gro) + "\n")
    counts = gmx.write_index(str(g), str(tmp_path / "i.ndx"), ["LIG"], {"ZN"})
    assert counts == dict(System=6, SOLU=4, SOLV=2, Protein=2, Ligands=1, LIG=1, Metals=1, Water_and_ions=2)
    assert "[ LIG ]" in (tmp_path / "i.ndx").read_text()


def test_omm_energies(ethanol):
    q = [-0.27, 0.05, -0.65, 0.09, 0.09, 0.09, 0.09, 0.09, 0.42]
    s = toy_system(ethanol, q)
    pos = ethanol.GetConformer().GetPositions() * 0.1
    eb = gmx.omm_bonded(s, pos)
    assert eb > 0                                     # torsions (n=3, k=1.5) at a minimum geometry: >= 0
    assert np.isfinite(gmx.omm_pair14(s, pos))


def test_sh(tmp_path, monkeypatch):
    monkeypatch.setattr(gmx, "GMX", "echo")
    p = gmx.sh(["hello"], str(tmp_path), log=True)
    assert "hello" in p.stdout and "hello" in (tmp_path / "gmx_commands.log").read_text()
    monkeypatch.setattr(gmx, "GMX", "false")
    with pytest.raises(RuntimeError):
        gmx.sh(["x"], str(tmp_path))


def test_gmx_bonded_parses_log(tmp_path, monkeypatch):
    names = ["Bond", "Angle", "Proper Dih.", "LJ-14", "Coulomb-14"]
    vals = [10.0, 20.0, 5.0, 3.0, -1.0]

    def fake_sh(args, cwd, stdin=None, log=None):
        if args[0] == "mdrun":
            head = "".join(f"{n:>15s}" for n in names)
            nums = "".join(f"{v:15.5e}" for v in vals)
            (tmp_path / "validate" / "rerun.log").write_text(f"x\n   Energies (kJ/mol)\n{head}\n{nums}\n\n")
    monkeypatch.setattr(gmx, "sh", fake_sh)
    total, terms = gmx.gmx_bonded(str(tmp_path), "t.top", "t.gro")
    assert total == pytest.approx(35.0) and terms["LJ-14"] == pytest.approx(3.0)
