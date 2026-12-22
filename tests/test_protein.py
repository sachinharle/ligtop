import types

import pytest

import toydata
from ligtop import inputs, protein, protonation


def test_read_fasta(tmp_path):
    p = tmp_path / "s.fasta"
    p.write_text(">chainA desc\nGEH\nka\n\n>B\nMM\n")
    assert protein.read_fasta(str(p)) == {"chainA": "GEHKA", "B": "MM"}
    q = tmp_path / "t.fasta"
    q.write_text("ACDE\n")
    assert protein.read_fasta(str(q)) == {"0": "ACDE"}


def test_align():
    assert protein.align("GEKA", "GEHKA") == [0, 1, None, 2, 3]
    assert protein.align("EHK", "GEHKA") == [None, 0, 1, 2, None]


def _pdb(tmp_path, seq="GEHKA", drop=None):
    lines = toydata.peptide_pdb_lines(seq)
    if drop:
        lines = [l for l in lines if l[22:26].strip() != str(drop)]
    return inputs.write_protein_pdb(lines + ["TER"], str(tmp_path / "p.pdb"), split_breaks=drop is not None)


def test_prepare_protein_openmm(tmp_path):
    path, _, _ = _pdb(tmp_path)
    top, pos, notes, gaps = protein.prepare_protein(path, mode="openmm", workdir=str(tmp_path))
    names = [r.name for r in top.residues()]
    assert names[:5] == ["GLY", "GLU", "HIS", "LYS", "ALA"] or names[1:6] == ["GLY", "GLU", "HIS", "LYS", "ALA"]
    assert any(a.element.symbol == "H" for a in top.atoms())
    assert any("Protonation (OpenMM default" in n for n in notes) and gaps == 0


def test_prepare_protein_propka_metal(tmp_path):
    path, _, _ = _pdb(tmp_path)
    lines = open(path).read().splitlines()
    ne2 = [l for l in lines if l[17:20] == "HIS" and l[12:16].strip() == "NE2"][0]
    zn = [float(ne2[30:38]) + 2.0, float(ne2[38:46]), float(ne2[46:54])]
    top, pos, notes, _ = protein.prepare_protein(path, mode="propka", metal_xyz=[zn], workdir=str(tmp_path))
    assert any("Metal-coordinating residues" in n for n in notes)
    assert any("HIS" in n and "->HID" in n for n in notes)
    assert (tmp_path / "propka_in.pdb").exists()


def test_prepare_protein_caps_and_sequence(tmp_path):
    path, breaks, pairs = _pdb(tmp_path, "GAGAGA", drop=3)
    assert pairs == [("A", "B")]
    top, _, notes, _ = protein.prepare_protein(path, gap_pairs=pairs, mode="openmm", workdir=str(tmp_path))
    names = [r.name for r in top.residues()]
    assert "NME" in names and "ACE" in names
    _, _, notes2, _ = protein.prepare_protein(path, gap_pairs=pairs, caps="none", mode="openmm",
                                              workdir=str(tmp_path))
    assert any("charged termini" in n for n in notes2)
    lines = [l for l in toydata.peptide_pdb_lines("GAGAGA") if l[22:26].strip() != "3"]
    one = inputs.write_protein_pdb(lines + ["TER"], str(tmp_path / "one.pdb"), split_breaks=False)[0]
    fasta = tmp_path / "s.fasta"
    fasta.write_text(">A\nGAGAGA\n")
    top3, _, notes3, _ = protein.prepare_protein(one, sequence=str(fasta), mode="openmm", workdir=str(tmp_path))
    assert [r.name for r in top3.residues()] == ["GLY", "ALA", "GLY", "ALA", "GLY", "ALA"]
    assert any("Modelled 1 missing residues" in n for n in notes3)
    bad = tmp_path / "bad.fasta"
    bad.write_text(">A\nWWWWWWWW\n")
    _, _, notes4, _ = protein.prepare_protein(one, sequence=str(bad), mode="openmm", workdir=str(tmp_path))
    assert any("loops not modelled" in n for n in notes4)


def _top(residues):
    chain = types.SimpleNamespace(id="A")
    return types.SimpleNamespace(residues=lambda: [types.SimpleNamespace(name=n, id=str(i), chain=chain)
                                                   for i, n in residues])


def test_variants():
    t = _top([(1, "ASP"), (2, "GLU"), (3, "LYS"), (4, "CYS"), (5, "HIS"), (6, "ALA")])
    pka = {("A", 1, "ASP"): 8.0, ("A", 2, "GLU"): 4.0, ("A", 3, "LYS"): 6.0, ("A", 4, "CYS"): 6.0,
           ("A", 5, "HIS"): 8.0}
    v, changed = protonation.variants(t, 7.4, "propka", pka)
    assert v == ["ASH", None, "LYN", "CYM", "HIP", None] and len(changed) == 4
    cs = {1: ("ASPP", "ASP"), 5: ("HSE", "HIS")}
    v2, _ = protonation.variants(t, 7.4, "charmm-gui", charmm_states=cs)
    assert v2[0] == "ASH" and v2[4] == "HIE"
    v3, _ = protonation.variants(t, 7.4, "openmm", metal_sites={("A", "4"): {"SG"}, ("A", "5"): {"ND1"}})
    assert v3[3] == "CYM" and v3[4] == "HIE"
    v4, _ = protonation.variants(t, 7.4, "openmm", metal_sites={("A", "5"): {"NE2"}})
    assert v4[4] == "HID"


def test_heavy_pdb(tmp_path):
    src = tmp_path / "in.pdb"
    src.write_text("ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N\n"
                   "ATOM      2  H   GLY A   1       1.000   0.000   0.000  1.00  0.00           H\n"
                   "ATOM      3 HA2  GLY A   1       1.000   1.000   0.000  1.00  0.00\nEND\n")
    lig = ["HETATM    4  C1  LIG B   1       5.000   5.000   5.000  1.00  0.00           C",
           "HETATM    5  H1  LIG B   1       6.000   5.000   5.000  1.00  0.00           H"]
    out = protonation.heavy_pdb(str(src), lig, str(tmp_path / "out.pdb"))
    text = open(out).read()
    assert " N   GLY" in text and " H   GLY" not in text and "HA2" not in text
    assert "C1  LIG" in text and "H1  LIG" not in text and text.count("END") == 1
    with pytest.raises(AssertionError):
        protonation.heavy_pdb(str(src), [], str(src))
