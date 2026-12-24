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


def test_ligand_perceived_from_pdb(tmp_path, ethanol):
    """With no SDF the ligand comes from the PDB itself, and must match the SDF route exactly."""
    pdb, sdf, _ = toydata.write_complex(str(tmp_path), ethanol)
    with_sdf = inputs.read_complex(pdb, sdf).ligands[0]
    from_pdb = inputs.read_complex(pdb).ligands[0]
    assert Chem.MolToInchiKey(from_pdb.rdmol) == Chem.MolToInchiKey(with_sdf.rdmol)
    assert from_pdb.atom_names == with_sdf.atom_names
    assert from_pdb.formal_charge == with_sdf.formal_charge
    np.testing.assert_allclose(from_pdb.xyz, with_sdf.xyz, atol=1e-3)  # PDB keeps 3 decimals
    # the toy PDB has no CONECT records, so this is the distance-based fallback, and it says so
    notes = " ".join(inputs.read_complex(pdb).notes)
    assert "perceived from the PDB" in notes and "distance-based bonding" in notes


def test_ligand_perceived_with_conect(tmp_path, ethanol):
    """CONECT records are used for connectivity when the file has them."""
    pdb, sdf, lig = toydata.write_complex(str(tmp_path), ethanol)
    lines = open(pdb).read().splitlines()
    het = [l for l in lines if l.startswith("HETATM")]
    serial = {l[12:16].strip(): int(l[6:11]) for l in het}
    conect = []
    for b in lig.GetBonds():
        a1 = toydata.NAMES[b.GetBeginAtomIdx()], toydata.NAMES[b.GetEndAtomIdx()]
        conect.append(f"CONECT{serial[a1[0]]:>5d}{serial[a1[1]]:>5d}")
    p2 = tmp_path / "conect.pdb"
    p2.write_text("\n".join(lines[:-1] + conect + ["END"]) + "\n")
    cx = inputs.read_complex(str(p2))
    assert Chem.MolToInchiKey(cx.ligands[0].rdmol) == Chem.MolToInchiKey(lig)
    assert any("CONECT records" in n for n in cx.notes)


def test_ligand_from_pdb_reference_smiles(tmp_path, ethanol):
    """A reference SMILES is used for the bond orders, and a wrong one is rejected."""
    pdb, _, lig = toydata.write_complex(str(tmp_path), ethanol)
    cx = inputs.read_complex(pdb, smiles={"LIG": "CCO"})
    assert Chem.MolToInchiKey(cx.ligands[0].rdmol) == Chem.MolToInchiKey(lig)
    assert any("reference SMILES" in n for n in cx.notes)
    with pytest.raises(SystemExit, match="does not match the ligand"):
        inputs.read_complex(pdb, smiles={"LIG": "c1ccccc1"})


def test_ligand_from_pdb_needs_a_choice(tmp_path, ethanol):
    """Two different HETATM groups and no SDF: ligtop asks instead of guessing."""
    other = ["HETATM  997  C1  XYZ X   1      60.000  60.000  60.000  1.00  0.00           C",
             "HETATM  996  C2  XYZ X   1      61.500  60.000  60.000  1.00  0.00           C"]
    pdb, sdf, lig = toydata.write_complex(str(tmp_path), ethanol, extra_het=other)
    with pytest.raises(SystemExit, match="could be the ligand"):
        inputs.read_complex(pdb)
    picked = inputs.read_complex(pdb, resnames=["LIG"])
    assert Chem.MolToInchiKey(picked.ligands[0].rdmol) == Chem.MolToInchiKey(lig)


def test_no_ligand_in_pdb(tmp_path):
    """A protein-only PDB with no SDF is an error that names the problem."""
    pdb = tmp_path / "apo.pdb"
    pdb.write_text("\n".join(toydata.peptide_pdb_lines() + ["END"]) + "\n")
    with pytest.raises(SystemExit, match="no ligand-like HETATM group"):
        inputs.read_complex(str(pdb))


def test_perceived_ligand_carries_no_pdb_residue_info(tmp_path, ethanol):
    """RDKit's PDB parser tags atoms with residue info; OpenFF turns it into an integer residue id
    that ParmEd cannot read, which broke the AMBER routes. The perceived ligand must be free of it."""
    pdb, _, _ = toydata.write_complex(str(tmp_path), ethanol)
    lg = inputs.read_complex(pdb).ligands[0]
    assert all(a.GetMonomerInfo() is None for a in lg.rdmol.GetAtoms())
