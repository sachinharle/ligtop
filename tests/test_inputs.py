import numpy as np
import pytest
from rdkit import Chem

import toydata
from ligtop import inputs


def test_read_complex_basic(tmp_path, ethanol):
    water = "HETATM  999  O   HOH W   1      50.000  50.000  50.000  1.00  0.00           O"
    zn = "HETATM  998 ZN    ZN Z   1      40.000  40.000  40.000  1.00  0.00          ZN"
    pdb, sdf, _ = toydata.write_complex(str(tmp_path), ethanol, extra_het=[water, zn])
    cx = inputs.read_complex(pdb, sdf)
    lg = cx.ligands[0]
    assert lg.resname == "LIG" and lg.atom_names == toydata.NAMES and lg.formal_charge == 0
    assert lg.xyz.shape == (9, 3)
    assert [m.resname for m in cx.metals] == ["ZN"] and cx.metals[0].charge == 2
    assert any("Dropped other HETATM groups: HOH1" in n for n in cx.notes)
    assert cx.protein_lines and cx.protein_lines[0].startswith("ATOM")
    cx2 = inputs.read_complex(pdb, [sdf], keep_metals=False)
    assert not cx2.metals


def test_renumbered_sdf(tmp_path, ethanol):
    pdb, _, lig = toydata.write_complex(str(tmp_path), ethanol)
    order = [2, 0, 1, 8, 3, 4, 5, 6, 7]
    shuffled = Chem.RenumberAtoms(lig, order)
    sdf = tmp_path / "shuffled.sdf"
    w = Chem.SDWriter(str(sdf))
    w.write(shuffled)
    w.close()
    cx = inputs.read_complex(pdb, str(sdf))
    assert any("renumbered" in n for n in cx.notes)
    assert [a.GetSymbol() for a in cx.ligands[0].rdmol.GetAtoms()][:3] == ["C", "C", "O"]


def test_pdb_without_hydrogens(tmp_path, ethanol):
    pdb, sdf, _ = toydata.write_complex(str(tmp_path), ethanol, lig_kw=dict(heavy_only=True))
    cx = inputs.read_complex(pdb, sdf)
    assert any("lacks some hydrogens" in n for n in cx.notes)
    assert len(set(cx.ligands[0].atom_names)) == 9


def test_errors(tmp_path, ethanol):
    pdb, sdf, lig = toydata.write_complex(str(tmp_path), ethanol)
    far = toydata.place(lig, [500.0, 0.0, 0.0])
    other = tmp_path / "far.sdf"
    w = Chem.SDWriter(str(other))
    w.write(far)
    w.close()
    with pytest.raises(SystemExit, match="no HETATM group"):
        inputs.read_complex(pdb, str(other))
    noh = tmp_path / "noh.sdf"
    w = Chem.SDWriter(str(noh))
    w.write(Chem.RemoveHs(lig))
    w.close()
    with pytest.raises(SystemExit, match="implicit hydrogens"):
        inputs.read_complex(pdb, str(noh))
    empty = tmp_path / "empty.sdf"
    empty.write_text("not a molecule\n$$$$\n")
    with pytest.raises(SystemExit, match="could not read"):
        inputs.read_complex(pdb, str(empty))
    with pytest.raises(SystemExit, match="No ligand"):
        inputs.read_complex(pdb, [])


def test_covalent_ligand(tmp_path, ethanol):
    pep = toydata.peptide_pdb_lines()
    first = np.array([float(pep[0][30:38]), float(pep[0][38:46]), float(pep[0][46:54])])
    lig = toydata.place(ethanol, first + np.array([0.8, 0.8, 0.8]))
    pdb = tmp_path / "c.pdb"
    pdb.write_text("\n".join(pep + toydata.ligand_pdb_lines(lig) + ["END"]) + "\n")
    sdf = tmp_path / "l.sdf"
    w = Chem.SDWriter(str(sdf))
    w.write(lig)
    w.close()
    with pytest.raises(SystemExit, match="Covalent ligand"):
        inputs.read_complex(str(pdb), str(sdf))


def test_unique_names():
    assert inputs._unique_names(["C1", "C1", "", "O"], ["C", "C", "H", "O"]) == ["C1", "C2", "H1", "O"]


def test_chain_breaks_and_split(tmp_path):
    lines = toydata.peptide_pdb_lines("GAGAG")
    res3 = {l for l in lines if l[22:26].strip() == "3"}
    gapped = [l for l in lines if l not in res3]
    assert inputs.find_chain_breaks(lines) == []
    br = inputs.find_chain_breaks(gapped)
    assert len(br) == 1 and br[0][:3] == ("A", "2", "4")
    path, breaks, pairs = inputs.write_protein_pdb(gapped + ["TER"], str(tmp_path / "p.pdb"))
    assert pairs == [("A", "B")]
    text = open(path).read()
    assert " B   4" in text and text.rstrip().endswith("END")
    _, _, pairs2 = inputs.write_protein_pdb(gapped, str(tmp_path / "q.pdb"), split_breaks=False)
    assert pairs2 == []
