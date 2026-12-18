"""Residue protonation states: PROPKA pKa, CHARMM-GUI states, metal coordination.

Modes (--protonation)
  propka     : PROPKA 3 pKa values at --ph (ligand included in the environment); default
  openmm     : OpenMM's fixed-pKa rules (old behaviour)
  charmm-gui : copy the states CHARMM-GUI used (HSD/HSE/HSP, ASPP, GLUP, LSN, CYM), so every route
               compares like with like
Metal-coordinating CYS become CYM (thiolate) and coordinating HIS keep the proton on the non-binding N,
whatever the mode.
"""
from __future__ import annotations

import contextlib
import io
import os

import numpy as np

ACIDS = {"ASP": "ASH", "GLU": "GLH"}
CHARMM_TO_AMBER = {"HSD": "HID", "HSE": "HIE", "HSP": "HIP", "ASPP": "ASH", "GLUP": "GLH", "LSN": "LYN",
                   "CYM": "CYM"}


def heavy_pdb(protein_pdb, extra_lines, out_path):
    assert os.path.abspath(protein_pdb) != os.path.abspath(out_path)
    src = open(protein_pdb).read().splitlines(True)
    with open(out_path, "w") as f:
        for l in src:
            if l.startswith("END"):
                continue
            if l.startswith(("ATOM", "HETATM")):
                el = l[76:78].strip() or l[12:16].strip()[0]
                if el.upper() == "H" or l[12:16].strip().startswith("H") and not l[76:78].strip():
                    continue
            f.write(l if l.endswith("\n") else l + "\n")
        for l in extra_lines:
            if l[76:78].strip().upper() != "H":
                f.write(l if l.endswith("\n") else l + "\n")
        f.write("END\n")
    return out_path


def propka_pka(pdb_path):
    """{(chain, resnum, restype): pKa} for titratable side chains."""
    import propka.run
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mol = propka.run.single(pdb_path, optargs=["--quiet"], write_pka=False)
    out = {}
    for g in mol.conformations["AVR"].groups:
        if g.residue_type in ("ASP", "GLU", "HIS", "LYS", "CYS"):
            out[(g.atom.chain_id, int(g.atom.res_num), g.residue_type)] = float(g.pka_value)
    return out


def variants(topology, ph, mode, pka=None, charmm_states=None, metal_sites=None, log=print):
    """List (one per residue) for Modeller.addHydrogens(variants=...): None = let OpenMM decide."""
    metal_sites = metal_sites or {}
    out, changed = [], []
    for res in topology.residues():
        v = None
        key = (res.chain.id, int("".join(c for c in res.id if c.isdigit() or c == "-") or 0))
        if mode == "propka" and pka:
            if res.name in ACIDS and (key[0], key[1], res.name) in pka and pka[(key[0], key[1], res.name)] > ph:
                v = ACIDS[res.name]
            elif res.name == "LYS" and pka.get((key[0], key[1], "LYS"), 99) < ph:
                v = "LYN"
            elif res.name == "CYS" and pka.get((key[0], key[1], "CYS"), 99) < ph:
                v = "CYM"
            elif res.name == "HIS" and pka.get((key[0], key[1], "HIS"), 0) > ph:
                v = "HIP"
        elif mode == "charmm-gui" and charmm_states:
            st = charmm_states.get(key[1])
            if st and st[1] == res.name or (st and res.name == "HIS" and st[0].startswith("HS")):
                v = CHARMM_TO_AMBER.get(st[0])
        site = metal_sites.get((res.chain.id, res.id))
        if site:
            if res.name == "CYS" and "SG" in site:
                v = "CYM"
            elif res.name == "HIS":
                # proton on the nitrogen that does NOT bind the metal
                v = "HIE" if "ND1" in site and "NE2" not in site else "HID" if "NE2" in site else v
        if v:
            changed.append(f"{res.name}{res.id}({res.chain.id})->{v}")
        out.append(v)
    return out, changed


def charmm_gui_states(psf_path):
    """{resid: (charmm_resname, generic_name)} for titratable residues in a CHARMM-GUI PSF."""
    import parmed
    psf = parmed.charmm.CharmmPsfFile(psf_path)
    out = {}
    segs = {}
    for r in psf.residues:
        if r.name in ("HSD", "HSE", "HSP", "ASP", "GLU", "LYS", "CYS"):
            segs.setdefault(int(r.number), set()).add(r.segid)
    clash = sorted(n for n, s in segs.items() if len(s) > 1)
    if clash:
        raise SystemExit(f"--protonation charmm-gui: residue numbers {clash[:5]} occur in several CHARMM-GUI segments, "
                         "so states cannot be matched by number; use --protonation propka instead.")
    for r in psf.residues:
        names = {a.name for a in r.atoms}
        # HSD/HSE/HSP are residue names; ASPP/GLUP/LSN/CYM are patches, so look at the atoms
        if r.name in ("HSD", "HSE", "HSP"):
            out[int(r.number)] = (r.name, "HIS")
        elif r.name == "ASP" and "HD2" in names:
            out[int(r.number)] = ("ASPP", "ASP")
        elif r.name == "GLU" and "HE2" in names:
            out[int(r.number)] = ("GLUP", "GLU")
        elif r.name == "LYS" and "HZ3" not in names:
            out[int(r.number)] = ("LSN", "LYS")
        elif r.name == "CYS" and "HG1" not in names and not any(
                b.name == "SG" for a in r.atoms if a.name == "SG" for b in a.bond_partners):
            out[int(r.number)] = ("CYM", "CYS")
    return out
