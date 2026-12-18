"""Repair a CHARMM-GUI PSF that joins residues across a chain gap.

CHARMM-GUI's PDB Reader renumbers a chain with missing residues and, unless the gap is modelled, can put a
peptide bond between the residues on either side (seen as a C-N bond of 10+ A). This module removes that bond
and every bonded term spanning the gap, then applies CHARMM's own terminal patches from the archive's
top_all36_prot.rtf: CTER to the residue before the gap, NTER (GLYP for Gly, PROP for Pro) to the residue after.
Angles and dihedrals around the patched residues are regenerated from the bond graph (CHARMM autogenerate),
CMAP terms that crossed the gap are dropped (termini carry no CMAP), and new atoms get standard geometry.
"""
from __future__ import annotations

import glob
import os
import re
import shutil

import numpy as np
import parmed
from parmed.topologyobjects import Angle, Atom, Bond, Dihedral, Improper

PROTEIN_RES = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HSD", "HSE", "HSP", "HIS", "ILE", "LEU",
               "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.9994, "S": 32.06}
ZNUM = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16}


def read_patch(rtf_path, name):
    text = open(rtf_path).read()
    m = re.search(rf"^PRES\s+{name}\b.*?(?=^\s*$|^PRES|^RESI)", text, re.M | re.S)
    if not m:
        raise SystemExit(f"Patch {name} not found in {rtf_path}")
    p = dict(atoms={}, delete=[], bonds=[], impr=[], cmap=[])
    for line in m.group(0).splitlines():
        t = line.split("!")[0].split()
        if not t:
            continue
        k = t[0].upper()
        if k == "ATOM":
            p["atoms"][t[1]] = (t[2], float(t[3]))
        elif k == "DELETE" and len(t) >= 3 and t[1].upper() == "ATOM":
            p["delete"].append(t[2])
        elif k in ("BOND", "DOUBLE"):
            p["bonds"] += [(t[i], t[i + 1]) for i in range(1, len(t) - 1, 2)]
        elif k in ("IMPR", "IMPH"):
            p["impr"] += [tuple(t[i:i + 4]) for i in range(1, len(t) - 3, 4)]
        elif k == "CMAP" and len(t) == 9:
            p["cmap"].append(tuple(t[1:9]))
    return p


def find_gaps(psf, cutoff=2.5):
    x = np.array(psf.coordinates)
    gaps = []
    for b in psf.bonds:
        a1, a2 = b.atom1, b.atom2
        if {a1.name, a2.name} == {"C", "N"} and a1.residue is not a2.residue:
            d = float(np.linalg.norm(x[a1.idx] - x[a2.idx]))
            if d > cutoff:
                c, n = (a1, a2) if a1.name == "C" else (a2, a1)
                gaps.append((c.residue, n.residue, d))
    return gaps


def _unit(v):
    return v / np.linalg.norm(v)


def _nerf(a, b, c, bond, angle, torsion):
    """Place D so that |CD| = bond, angle BCD = angle, dihedral ABCD = torsion (degrees)."""
    ang, tor = np.radians(angle), np.radians(torsion)
    bc = _unit(c - b)
    n = _unit(np.cross(b - a, bc))
    m = np.cross(n, bc)
    d2 = np.array([-bond * np.cos(ang), bond * np.sin(ang) * np.cos(tor), bond * np.sin(ang) * np.sin(tor)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def _resolve(psf, res, name):
    """Atom by CHARMM patch name; '+X'/'-X' refer to the next/previous residue of the same segment."""
    if name[0] in "+-":
        k = psf.residues.index(res) + (1 if name[0] == "+" else -1)
        if not 0 <= k < len(psf.residues) or psf.residues[k].segid != res.segid:
            return None
        return _atom(psf.residues[k], name[1:])
    return _atom(res, name)


def _place_trigonal(center, n1, n2, length):
    """Third substituent in the plane of center, n1, n2 (sp2), opposite their bisector."""
    return center + length * _unit(-(_unit(n1 - center) + _unit(n2 - center)))


def _place_tetrahedral(center, n1, n2, length):
    """The two remaining sp3 positions around center given two substituents."""
    u1, u2 = _unit(n1 - center), _unit(n2 - center)
    bis = _unit(-(u1 + u2))
    perp = _unit(np.cross(u1, u2))
    ang = np.radians(54.75)
    return (center + length * (np.cos(ang) * bis + np.sin(ang) * perp),
            center + length * (np.cos(ang) * bis - np.sin(ang) * perp))


def _atom(res, name):
    for a in res.atoms:
        if a.name == name:
            return a
    raise KeyError(f"{res.name}{res.number} has no atom {name}")


def _neighbors(atom):
    return list(atom.bond_partners)


def _regenerate(psf, residues):
    """Remove and rebuild angles/dihedrals touching the given residues (CHARMM autogenerate)."""
    rs = set(id(r) for r in residues)
    touch = lambda atoms: any(id(a.residue) in rs for a in atoms)  # noqa: E731
    for lst, keys in ((psf.angles, ("atom1", "atom2", "atom3")),
                      (psf.dihedrals, ("atom1", "atom2", "atom3", "atom4"))):
        for t in [t for t in lst if touch([getattr(t, k) for k in keys])]:
            t.delete()
            lst.remove(t)
    atoms = [a for r in residues for a in r.atoms]
    seen_ang, seen_dih = set(), set()
    centers = set(atoms) | {n for a in atoms for n in _neighbors(a)}
    for b in centers:
        nb = _neighbors(b)
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                a, c = nb[i], nb[j]
                if not touch([a, b, c]):
                    continue
                key = tuple(sorted((a.idx, c.idx))) + (b.idx,)
                if key not in seen_ang:
                    seen_ang.add(key)
                    psf.angles.append(Angle(a, b, c))
    for b in centers:
        for c in _neighbors(b):        # both orientations: only one end of the central bond may be nearby
            for a in _neighbors(b):
                if a is c:
                    continue
                for d in _neighbors(c):
                    if d is b or d is a:
                        continue
                    if not touch([a, b, c, d]):
                        continue
                    key = (a.idx, b.idx, c.idx, d.idx)
                    rkey = key[::-1]
                    if key in seen_dih or rkey in seen_dih:
                        continue
                    seen_dih.add(key)
                    psf.dihedrals.append(Dihedral(a, b, c, d))


def _drop_spanning(psf, left, right):
    """Delete every bonded term with atoms on both sides of the gap."""
    L = set(id(r) for r in left)
    R = set(id(r) for r in right)

    def spans(atoms):
        ids = [id(a.residue) for a in atoms]
        return any(i in L for i in ids) and any(i in R for i in ids)
    n = 0
    for lst, keys in ((psf.bonds, ("atom1", "atom2")), (psf.urey_bradleys, ("atom1", "atom2")),
                      (psf.angles, ("atom1", "atom2", "atom3")),
                      (psf.dihedrals, ("atom1", "atom2", "atom3", "atom4")),
                      (psf.impropers, ("atom1", "atom2", "atom3", "atom4")),
                      (psf.cmaps, ("atom1", "atom2", "atom3", "atom4", "atom5"))):
        for t in [t for t in lst if spans([getattr(t, k) for k in keys])]:
            t.delete()
            lst.remove(t)
            n += 1
    return n


def _apply_patch(psf, res, patch, x):
    """Apply a terminal patch to residue res; x is an (N,3) coordinate dict keyed by atom id."""
    # delete atoms (rename the first deleted atom to the first new atom of the same element where possible)
    new_names = [n for n in patch["atoms"] if not any(a.name == n for a in res.atoms)]
    for dname in patch["delete"]:
        d = _atom(res, dname)
        repl = next((n for n in new_names if n[0] == dname[0]), None)
        if repl:
            d.name = repl
            new_names.remove(repl)
        else:
            for t in list(d.bonds):
                t.delete()
                psf.bonds.remove(t)
            psf.atoms.remove(d)
            res.atoms.remove(d)
    added = []
    for n in new_names:
        el = n[0]
        a = Atom(name=n, type=patch["atoms"][n][0], charge=patch["atoms"][n][1], mass=MASS[el],
                 atomic_number=ZNUM[el])
        psf.add_atom_to_residue(a, res)
        added.append(a)
    for n, (typ, q) in patch["atoms"].items():
        a = _atom(res, n)
        a.type, a.charge = typ, q
    for n1, n2 in patch["bonds"]:
        a1, a2 = _atom(res, n1), _atom(res, n2)
        if a2 not in a1.bond_partners:
            psf.bonds.append(Bond(a1, a2))
    for names in patch["impr"]:
        psf.impropers.append(Improper(*[_atom(res, n) for n in names]))
    from parmed.topologyobjects import Cmap
    for names in patch.get("cmap", []):
        at = [_resolve(psf, res, n) for n in names]
        if None in at:
            continue                       # e.g. a one-residue segment: no neighbour to complete the map
        # CHARMM lists two dihedrals sharing three atoms; ParmEd stores the 5 consecutive atoms
        psf.cmaps.append(Cmap(at[0], at[1], at[2], at[3], at[7]))
    return added


def _set_new_coordinates(res, added, x):
    names = {a.name for a in added}
    P = lambda n: x[id(_atom(res, n))]  # noqa: E731
    if "CY" in names:                                   # ACE cap on the N-terminal residue (keeps HN)
        x[id(_atom(res, "CY"))] = _place_trigonal(P("N"), P("CA"), P("HN"), 1.345)
        x[id(_atom(res, "OY"))] = _nerf(P("CA"), P("N"), P("CY"), 1.229, 122.5, 0.0)
        x[id(_atom(res, "CAY"))] = _nerf(P("CA"), P("N"), P("CY"), 1.520, 116.5, 180.0)
        for h, t in (("HY1", 180.0), ("HY2", 60.0), ("HY3", -60.0)):
            x[id(_atom(res, h))] = _nerf(P("OY"), P("CY"), P("CAY"), 1.090, 109.5, t)
        return
    if "NT" in names:                                   # CT3 (N-methylamide) cap on the C-terminal residue
        x[id(_atom(res, "NT"))] = _place_trigonal(P("C"), P("CA"), P("O"), 1.345)
        x[id(_atom(res, "CAT"))] = _nerf(P("CA"), P("C"), P("NT"), 1.460, 121.9, 180.0)
        x[id(_atom(res, "HNT"))] = _nerf(P("CA"), P("C"), P("NT"), 1.010, 119.0, 0.0)
        for h, t in (("HT1", 60.0), ("HT2", 180.0), ("HT3", -60.0)):
            x[id(_atom(res, h))] = _nerf(P("C"), P("NT"), P("CAT"), 1.090, 109.5, t)
        return
    if "OT2" in names:
        c, ca, ot1 = (x[id(_atom(res, n))] for n in ("C", "CA", "OT1"))
        x[id(_atom(res, "OT2"))] = _place_trigonal(c, ca, ot1, 1.26)
    hs = [n for n in ("HT1", "HT2", "HT3", "HN1", "HN2") if n in names]
    if hs:
        n_at = _atom(res, "N")
        nb = [a for a in n_at.bond_partners if a.name not in names]
        if len(nb) >= 2:
            p1, p2 = _place_tetrahedral(x[id(n_at)], x[id(nb[0])], x[id(nb[1])], 1.04)
            for h, p in zip(hs, (p1, p2)):
                x[id(_atom(res, h))] = p


def fix_gaps(cg_dir, out_dir, log=print, caps="charged"):
    cands = [p for p in glob.glob(os.path.join(cg_dir, "step*.psf")) if ".orig." not in p]
    psf_path = sorted(cands, key=lambda p: (not os.path.basename(p).startswith("step1"), p))[0]
    crd_path = psf_path[:-4] + ".crd"
    rtf = os.path.join(cg_dir, "toppar", "top_all36_prot.rtf")
    psf = parmed.charmm.CharmmPsfFile(psf_path)
    psf.coordinates = parmed.charmm.CharmmCrdFile(crd_path).coordinates
    gaps = find_gaps(psf)
    if not gaps:
        log("  no chain gaps bonded across; nothing to fix")
        return None, []
    q0 = sum(a.charge for a in psf.atoms)
    n_ang0, n_dih0 = len(psf.angles), len(psf.dihedrals)
    x = {id(a): np.array(psf.coordinates[a.idx]) for a in psf.atoms}
    report = []
    for cres, nres, dist in gaps:
        prot = [r for r in psf.residues if r.segid == cres.segid and r.name in PROTEIN_RES]
        k = prot.index(cres)
        left, right = prot[:k + 1], prot[k + 1:]
        n_del = _drop_spanning(psf, left, right)
        if caps == "neutral":
            cter, nter = "CT3", "ACE"
        else:
            cter, nter = "CTER", ("GLYP" if nres.name == "GLY" else "PROP" if nres.name == "PRO" else "NTER")
        added = _apply_patch(psf, cres, read_patch(rtf, cter), x)
        added += _apply_patch(psf, nres, read_patch(rtf, nter), x)
        psf.atoms.index_members()
        for a in added:
            x[id(a)] = np.zeros(3)
        _set_new_coordinates(cres, [a for a in added if a.residue is cres], x)
        _set_new_coordinates(nres, [a for a in added if a.residue is nres], x)
        _regenerate(psf, [cres, nres])
        msg = (f"{cres.segid} {cres.name}{cres.number} | {nres.name}{nres.number}: removed the {dist:.1f} A "
               f"C-N bond and {n_del - 1} spanning terms; applied {cter} + {nter}")
        log("  " + msg)
        report.append(msg)
    psf.atoms.index_members()
    psf.coordinates = np.array([x[id(a)] for a in psf.atoms])
    q1 = sum(a.charge for a in psf.atoms)
    report.append(f"Total charge {q0:+.3f} -> {q1:+.3f}; angles {n_ang0} -> {len(psf.angles)}, "
                  f"dihedrals {n_dih0} -> {len(psf.dihedrals)}")

    # write a CHARMM-GUI-like folder that ligtop --charmm-gui (and CHARMM itself) can read
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    shutil.copytree(cg_dir, out_dir)
    base = os.path.join(out_dir, os.path.basename(psf_path)[:-4])
    for ext in (".psf", ".crd", ".pdb"):
        if os.path.exists(base + ext):
            os.rename(base + ext, base + ".orig" + ext)
    psf.save(base + ".psf", overwrite=True)
    psf.save(base + ".crd", format="charmmcrd", overwrite=True)
    psf.save(base + ".pdb", overwrite=True)
    with open(os.path.join(out_dir, "GAP_FIX.txt"), "w") as f:
        f.write("Chain gaps repaired by ligtop fix-gaps (originals kept as *.orig.*):\n")
        f.write("\n".join(report) + "\n")
    return out_dir, report
