"""GROMACS export: topology post-processing, solvation, ions, restraints, index, mdp files, checks."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import openmm
import parmed
from openmm import app, unit

GMX = shutil.which("gmx") or "gmx"
WATER_RES = ("SOL", "NA", "CL")
BACKBONE = {"N", "CA", "C", "O"}


def sh(args, cwd, stdin=None, log=None):
    p = subprocess.run([GMX] + args, cwd=cwd, input=stdin, capture_output=True, text=True)
    if log:
        with open(os.path.join(cwd, "gmx_commands.log"), "a") as f:
            f.write(f"\n$ gmx {' '.join(args)}\n{p.stdout}\n{p.stderr}\n")
    if p.returncode != 0:
        tail = "\n".join((p.stderr or p.stdout).splitlines()[-25:])
        raise RuntimeError(f"gmx {args[0]} failed:\n{tail}")
    return p


# ----------------------------------------------------------------------------- water / ion parameters
def amber_water_ions():
    path = os.path.join(os.path.dirname(app.__file__), "data", "amber14", "tip3p.xml")
    root = ET.parse(path).getroot()
    # charges come from the residue templates (UseAttributeFromResidue); TIP3P: O -0.834, H +0.417
    nb = {a.get("type"): (float(a.get("sigma")), float(a.get("epsilon")), None)
          for a in root.find("NonbondedForce").findall("Atom")}

    def pick(pattern):
        k = [t for t in nb if re.search(pattern, t)][0]
        return nb[k]
    O, H = pick(r"tip3p-O"), pick(r"tip3p-H")
    Na, Cl = pick(r"(^|-)Na\+"), pick(r"(^|-)Cl-")
    return dict(names=dict(O="OW_tip3p", H="HW_tip3p", NA="Na_jc", CL="Cl_jc"),
                lj=dict(O=O[:2], H=H[:2], NA=Na[:2], CL=Cl[:2]), qO=-0.834, qH=0.417, nbfix=[])


def charmm_water_ions(params):
    def lj(t):
        at = params.atom_types[t]
        sigma = at.rmin * 2 / 2 ** (1 / 6) / 10.0          # rmin/2 (A) -> sigma (nm)
        return sigma, abs(at.epsilon) * 4.184
    nbfix = []
    for t in ("SOD", "CLA"):
        at = params.atom_types.get(t)
        for other, val in (getattr(at, "nbfix", None) or {}).items():
            rmin, eps = val[0], val[1]
            nbfix.append((t, other, rmin / 2 ** (1 / 6) / 10.0, abs(eps) * 4.184))
    return dict(names=dict(O="OT", H="HT", NA="SOD", CL="CLA"),
                lj=dict(O=lj("OT"), H=lj("HT"), NA=lj("SOD"), CL=lj("CLA")), qO=-0.834, qH=0.417,
                nbfix=nbfix)


def solvent_itp(wp):
    n = wp["names"]
    return f"""
[ moleculetype ]
; TIP3P water
SOL   2
[ atoms ]
    1  {n['O']:10s} 1  SOL   OW    1  {wp['qO']:.4f}  15.9994
    2  {n['H']:10s} 1  SOL   HW1   1  {wp['qH']:.4f}   1.0080
    3  {n['H']:10s} 1  SOL   HW2   1  {wp['qH']:.4f}   1.0080
#ifndef FLEXIBLE
[ settles ]
1  1  0.09572  0.15139
[ exclusions ]
1  2  3
2  1  3
3  1  2
#else
[ bonds ]
1  2  1  0.09572  502416.0
1  3  1  0.09572  502416.0
[ angles ]
2  1  3  1  104.52  628.02
#endif

[ moleculetype ]
NA    1
[ atoms ]
    1  {n['NA']:10s} 1  NA    NA    1   1.0000  22.98977

[ moleculetype ]
CL    1
[ atoms ]
    1  {n['CL']:10s} 1  CL    CL    1  -1.0000  35.45300
"""


# ----------------------------------------------------------------------------- topology text surgery
def _sections(text):
    """Split a .top into [(header, body_lines)] keeping order; header None for preamble."""
    out, cur, body = [], None, []
    for line in text.splitlines():
        m = re.match(r"\s*\[\s*(\w+)\s*\]", line)
        if m:
            out.append((cur, body))
            cur, body = m.group(1), []
        else:
            body.append(line)
    out.append((cur, body))
    return out


def _join(secs):
    lines = []
    for h, b in secs:
        if h is not None:
            lines.append(f"[ {h} ]")
        lines.extend(b)
    return "\n".join(lines) + "\n"


def finalize_topology(top_path, wp, lig_resnames):
    secs = _sections(open(top_path).read())
    have_types = set()
    for h, b in secs:
        if h == "atomtypes":
            for l in b:
                if l.strip() and not l.strip().startswith(";"):
                    have_types.add(l.split()[0])
    new_types = []
    n = wp["names"]
    for key, mass, el in (("O", 15.9994, 8), ("H", 1.008, 1), ("NA", 22.98977, 11), ("CL", 35.453, 17)):
        if n[key] not in have_types:
            sig, eps = wp["lj"][key]
            new_types.append(f"{n[key]:<12s} {el:3d} {mass:10.5f}  0.0000  A  {sig:.8e}  {eps:.8e}")
    out, mol_names, i = [], [], 0
    nbfix_done = False
    moltype_idx = 0
    for h, b in secs:
        if h == "atomtypes":
            b = [l for l in b if l.strip()] + new_types + [""]
        if h == "nonbond_params" and wp["nbfix"]:
            b = [l for l in b if l.strip()] + _nbfix_lines(wp, have_types) + [""]
            nbfix_done = True
        if h == "moleculetype":
            moltype_idx += 1
        if h == "system":
            if wp["nbfix"] and not nbfix_done:
                lines = _nbfix_lines(wp, have_types)
                if lines:
                    out.append(("nonbond_params", lines + [""]))
            out.append((None, solvent_itp(wp).splitlines()))
        out.append((h, b))
    text = _join(out)
    text = _rename_and_posres(text, lig_resnames)
    open(top_path, "w").write(text)


def add_charmm_pairtypes(top_path, params, struct):
    """Write CHARMM 1-4 LJ (eps14/rmin14) as [ pairtypes ]; ParmEd 4.3 omits them, so GROMACS would use the
    normal LJ parameters for every 1-4 pair. Same scheme as the official GROMACS CHARMM36 port."""
    types = sorted({a.type for a in struct.atoms})
    lj = {}
    for t in types:
        at = params.atom_types[t]
        e14 = abs(at.epsilon_14 if at.epsilon_14 is not None else at.epsilon)
        r14 = at.rmin_14 if at.rmin_14 is not None else at.rmin
        lj[t] = (abs(at.epsilon), at.rmin, e14, r14)
    special = {t for t, v in lj.items() if abs(v[2] - v[0]) > 1e-9 or abs(v[3] - v[1]) > 1e-9}
    lines = []
    for i, a in enumerate(types):
        for b in types[i:]:
            if a in special or b in special:
                sig = (lj[a][3] + lj[b][3]) / 2 ** (1 / 6) / 10.0
                eps = (lj[a][2] * lj[b][2]) ** 0.5 * 4.184
                lines.append(f"{a:<8s} {b:<8s} 1  {sig:.8e}  {eps:.8e}")
    if not lines:
        return 0
    text = open(top_path).read()
    k = text.index("[ moleculetype ]")
    block = "[ pairtypes ]\n; CHARMM 1-4 Lennard-Jones (eps14, rmin14)\n" + "\n".join(lines) + "\n\n"
    open(top_path, "w").write(text[:k] + block + text[k:])
    return len(lines)


def _nbfix_lines(wp, have_types):
    lines = []
    for a, b, sig, eps in wp["nbfix"]:
        if b in have_types or b in wp["names"].values():
            lines.append(f"{a:<8s} {b:<8s} 1  {sig:.8e}  {eps:.8e}  ; CHARMM NBFIX")
    return lines


def _rename_and_posres(text, lig_resnames):
    """Name molecule types Protein_chain_X / <ligand> / ION_<metal> and add #ifdef POSRES blocks."""
    lig_resnames = set(lig_resnames)
    secs = _sections(text)
    out, i = [], 0
    renames = {}
    chain_no = 0
    while i < len(secs):
        h, b = secs[i]
        if h == "moleculetype":
            # gather this molecule's sections until next moleculetype/system
            j = i + 1
            block = [(h, b)]
            while j < len(secs) and secs[j][0] not in ("moleculetype", "system"):
                block.append(secs[j])
                j += 1
            atoms = []
            for hh, bb in block:
                if hh == "atoms":
                    for l in bb:
                        p = l.split(";")[0].split()
                        if len(p) >= 8:
                            atoms.append((int(p[0]), p[3], p[4], float(p[7])))
            old = [l for l in b if l.strip() and not l.strip().startswith(";")][0].split()[0]
            resnames = {a[1] for a in atoms}
            if resnames <= set(WATER_RES) or not atoms:
                out.extend(block)
                i = j
                continue
            is_lig = resnames <= lig_resnames
            is_ion = len(atoms) == 1 and not is_lig
            if is_lig:
                new = "_".join(sorted(resnames))
            elif is_ion:
                new = f"ION_{atoms[0][1]}"
            else:
                chain_no += 1
                new = f"Protein_chain_{chr(64 + chain_no)}"
            renames[old] = new
            b = [l.replace(old, new, 1) if (l.strip() and not l.strip().startswith(";")
                                              and l.split()[0] == old) else l for l in b]
            block[0] = (h, b)
            pr = ["#ifdef POSRES", "[ position_restraints ]"]
            for idx, res, name, mass in atoms:
                if mass < 1.2:          # hydrogens (and virtual sites) are not restrained
                    continue
                if is_lig:
                    k = "POSRES_FC_LIG"
                elif is_ion:
                    k = "POSRES_FC_SC"
                else:
                    k = "POSRES_FC_BB" if name in BACKBONE else "POSRES_FC_SC"
                pr.append(f"{idx:6d}  1  {k}  {k}  {k}")
            pr += ["#endif", ""]
            last_h, last_b = block[-1]
            block[-1] = (last_h, last_b + pr)
            out.extend(block)
            i = j
            continue
        if h == "molecules":
            b = [(" ".join([renames.get(l.split()[0], l.split()[0])] + l.split()[1:])
                  if l.strip() and not l.strip().startswith(";") else l) for l in b]
        out.append((h, b))
        i += 1
    return _join(out)


# ----------------------------------------------------------------------------- mdp files
def mdp_files(family, temp=310.15, nvt_ps=125, npt_ps=1000, md_ns=100):
    if family == "charmm":
        nb = ("cutoff-scheme           = Verlet\nnstlist                 = 20\nrlist                   = 1.2\n"
              "coulombtype             = PME\nrcoulomb                = 1.2\nvdwtype                 = Cut-off\n"
              "vdw-modifier            = Force-switch\nrvdw-switch             = 1.0\nrvdw                    = 1.2\n"
              "DispCorr                = no\n")
    else:
        nb = ("cutoff-scheme           = Verlet\nnstlist                 = 20\ncoulombtype             = PME\n"
              "rcoulomb                = 1.0\nvdwtype                 = Cut-off\nvdw-modifier            = Potential-shift\n"
              "rvdw                    = 1.0\nDispCorr                = EnerPres\n")
    posres = "define                  = -DPOSRES -DPOSRES_FC_BB={bb} -DPOSRES_FC_SC={sc} -DPOSRES_FC_LIG={lg}\n"
    tc = (f"tcoupl                  = V-rescale\ntc-grps                 = SOLU SOLV\ntau-t                   = 1.0 1.0\n"
          f"ref-t                   = {temp} {temp}\n")
    common = ("constraints             = h-bonds\nconstraint-algorithm    = LINCS\ncomm-mode               = Linear\n"
              "comm-grps               = SOLU SOLV\n")
    n_nvt = int(nvt_ps / 0.001)
    n_npt = int(npt_ps / 0.002)
    n_md = int(md_ns * 1000 / 0.002)
    files = {
        "ions.mdp": "integrator = steep\nnsteps = 0\n" + nb.replace("Force-switch", "Force-switch"),
        "em.mdp": posres.format(bb=1000, sc=1000, lg=1000) +
        "integrator              = steep\nemtol                   = 1000.0\nemstep                  = 0.01\n"
        "nsteps                  = 50000\nnstenergy               = 100\n" + nb,
        "nvt.mdp": posres.format(bb=400, sc=40, lg=40) +
        f"integrator              = md\ndt                      = 0.001\nnsteps                  = {n_nvt}\n"
        "nstxout-compressed      = 5000\nnstenergy               = 1000\nnstlog                  = 1000\n" + nb + tc +
        "pcoupl                  = no\ngen-vel                 = yes\n"
        f"gen-temp                = {temp}\ngen-seed                = -1\n" + common,
        "npt.mdp": posres.format(bb=400, sc=40, lg=40) +
        f"integrator              = md\ndt                      = 0.002\nnsteps                  = {n_npt}\n"
        "nstxout-compressed      = 5000\nnstenergy               = 1000\nnstlog                  = 1000\n" + nb + tc +
        "pcoupl                  = C-rescale\npcoupltype              = isotropic\ntau-p                   = 5.0\n"
        "ref-p                   = 1.0\ncompressibility         = 4.5e-5\nrefcoord-scaling        = com\n"
        "continuation            = yes\ngen-vel                 = no\n" + common,
        "md.mdp": f"integrator              = md\ndt                      = 0.002\nnsteps                  = {n_md}\n"
        "nstxout-compressed      = 50000\nnstenergy               = 5000\nnstlog                  = 5000\n" + nb + tc +
        "pcoupl                  = C-rescale\npcoupltype              = isotropic\ntau-p                   = 5.0\n"
        "ref-p                   = 1.0\ncompressibility         = 4.5e-5\ncontinuation            = yes\n"
        "gen-vel                 = no\n" + common,
    }
    return files


RUN_SH = """#!/bin/bash
# Equilibration + production, CHARMM-GUI style. Run inside this folder with GROMACS on PATH.
set -e
gmx grompp -f em.mdp  -c system.gro -r system.gro -p topol.top -n index.ndx -o em.tpr  -maxwarn 1
gmx mdrun  -deffnm em
gmx grompp -f nvt.mdp -c em.gro  -r em.gro  -p topol.top -n index.ndx -o nvt.tpr
gmx mdrun  -deffnm nvt
gmx grompp -f npt.mdp -c nvt.gro -r nvt.gro -t nvt.cpt -p topol.top -n index.ndx -o npt.tpr
gmx mdrun  -deffnm npt
gmx grompp -f md.mdp  -c npt.gro -t npt.cpt -p topol.top -n index.ndx -o md.tpr
gmx mdrun  -deffnm md
"""


# ----------------------------------------------------------------------------- index
def write_index(gro_path, ndx_path, lig_resnames, metal_resnames=()):
    lines = open(gro_path).read().splitlines()
    n = int(lines[1])
    lig_resnames, metal_resnames = list(lig_resnames), set(metal_resnames)
    groups = {"System": [], "SOLU": [], "SOLV": [], "Protein": [], "Ligands": []}
    groups.update({r: [] for r in lig_resnames})
    groups.update({"Metals": [], "Water_and_ions": []})
    for k, l in enumerate(lines[2:2 + n], start=1):
        res = l[5:10].strip()
        groups["System"].append(k)
        if res in WATER_RES:
            groups["SOLV"].append(k)
            groups["Water_and_ions"].append(k)
            continue
        groups["SOLU"].append(k)
        if res in lig_resnames:
            groups[res].append(k)
            groups["Ligands"].append(k)
        elif res in metal_resnames:
            groups["Metals"].append(k)
        else:
            groups["Protein"].append(k)
    groups = {g: v for g, v in groups.items() if v or g in ("SOLU", "SOLV")}
    with open(ndx_path, "w") as f:
        for g, idx in groups.items():
            f.write(f"[ {g} ]\n")
            for s in range(0, len(idx), 15):
                f.write(" ".join(f"{v:6d}" for v in idx[s:s + 15]) + "\n")
    return {g: len(v) for g, v in groups.items()}


# ----------------------------------------------------------------------------- energy validation
GMX_BONDED = ("Bond", "Angle", "U-B", "Proper Dih.", "Improper Dih.", "Per. Imp. Dih.", "CMAP Dih.",
              "Ryckaert-Bell.")


def omm_bonded(system, positions):
    sys2 = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
    groups = {}
    for i, f in enumerate(sys2.getForces()):
        cls = type(f).__name__
        if cls in ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce", "CustomTorsionForce",
                   "CMAPTorsionForce", "RBTorsionForce"):
            f.setForceGroup(1)
        else:
            f.setForceGroup(2)
    ctx = openmm.Context(sys2, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    return ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def omm_pair14(system, positions):
    """Energy of the 1-4 (exception) terms only: zero all per-particle charges/LJ, keep the exceptions."""
    sys2 = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
    for i in reversed(range(sys2.getNumForces())):
        f = sys2.getForce(i)
        if isinstance(f, openmm.NonbondedForce):
            f.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
            for k in range(f.getNumParticles()):
                f.setParticleParameters(k, 0.0, 0.1, 0.0)
        else:
            sys2.removeForce(i)
    ctx = openmm.Context(sys2, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def gmx_bonded(workdir, top, gro):
    vdir = os.path.join(workdir, "validate")
    os.makedirs(vdir, exist_ok=True)
    open(os.path.join(vdir, "rerun.mdp"), "w").write(
        "integrator=md\nnsteps=0\ncutoff-scheme=Verlet\ncoulombtype=cut-off\nrcoulomb=1.2\nrvdw=1.2\npbc=xyz\n")
    sh(["editconf", "-f", os.path.abspath(gro), "-o", "box.gro", "-d", "2.0", "-bt", "cubic"], vdir)
    sh(["grompp", "-f", "rerun.mdp", "-c", "box.gro", "-p", os.path.abspath(top), "-o", "rerun.tpr",
        "-maxwarn", "5"], vdir)
    sh(["mdrun", "-s", "rerun.tpr", "-rerun", "box.gro", "-deffnm", "rerun", "-nt", "4"], vdir)
    log = open(os.path.join(vdir, "rerun.log")).read()
    blk = log.split("Energies (kJ/mol)")[1].split("\n\n")[0].splitlines()[1:]
    vals = {}
    for k in range(0, len(blk) - 1, 2):
        names = [blk[k][c:c + 15].strip() for c in range(0, len(blk[k]), 15)]
        nums = [float(blk[k + 1][c:c + 15]) for c in range(0, len(blk[k + 1]), 15) if blk[k + 1][c:c + 15].strip()]
        vals.update(dict(zip(names, nums)))
    return sum(v for k, v in vals.items() if k in GMX_BONDED), vals
