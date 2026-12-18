"""Build parametrized protein+ligand structures for each force-field route.

Routes
  openff : AMBER ff14SB protein + OpenFF Sage ligand (AM1-BCC charges)
  gaff2  : AMBER ff14SB protein + GAFF2 ligand (AM1-BCC charges)
  cgenff : CHARMM36m protein + CGenFF ligand, from a CHARMM-GUI archive (PSF + toppar),
           optionally with a corrected ligand .str that overrides charges/parameters
Every route returns a ParmEd Structure (dry complex) and an OpenMM System of the ligand alone.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import tarfile
import tempfile

import numpy as np
import parmed
from openmm import app, unit
import openmm

AMBER_PROTEIN = "amber14/protein.ff14SB.xml"
SAGE = "openff-2.3.0"
GAFF = "gaff-2.11"


# ----------------------------------------------------------------------------- ligand (OpenFF Molecule)
def offmol_from_rdkit(rdmol, names, resname="LIG"):
    from openff.toolkit import Molecule
    mol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True, hydrogens_are_explicit=True)
    for atom, n in zip(mol.atoms, names):
        atom.name = n
        atom.metadata["residue_name"] = resname
    mol.name = resname
    return mol


def assign_am1bcc(mol, log):
    """AM1-BCC charges with AmberTools sqm (shared by the OpenFF and GAFF2 routes)."""
    from openff.toolkit.utils.toolkits import AmberToolsToolkitWrapper
    log("  computing AM1-BCC charges with sqm (can take a few minutes)...")
    mol.assign_partial_charges("am1bcc", toolkit_registry=AmberToolsToolkitWrapper())
    return mol


def _ligand_omm(mol):
    top = mol.to_topology().to_openmm()
    for res in top.residues():
        res.name = mol.name
    pos = mol.conformers[0].m_as("angstrom") * unit.angstrom
    return top, pos


def _amber_like(kind, prot_top, prot_pos, mol, log):
    from openmmforcefields.generators import GAFFTemplateGenerator, SMIRNOFFTemplateGenerator
    ff = app.ForceField(AMBER_PROTEIN)
    if kind == "openff":
        gen = SMIRNOFFTemplateGenerator(molecules=[mol], forcefield=SAGE)
    else:
        gen = GAFFTemplateGenerator(molecules=[mol], forcefield=GAFF)
    ff.registerTemplateGenerator(gen.generator)

    lig_top, lig_pos = _ligand_omm(mol)
    modeller = app.Modeller(prot_top, prot_pos)
    modeller.add(lig_top, lig_pos)
    kw = dict(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False, removeCMMotion=False)
    log(f"  parametrizing complex ({kind})...")
    system = ff.createSystem(modeller.topology, **kw)
    struct = parmed.openmm.load_topology(modeller.topology, system, xyz=modeller.positions)
    lig_system = ff.createSystem(lig_top, **kw)
    lig_struct = parmed.openmm.load_topology(lig_top, lig_system, xyz=lig_pos)
    return dict(kind=kind, structure=struct, omm_system=system, omm_topology=modeller.topology,
                lig_system=lig_system, lig_structure=lig_struct, ff_label={
                    "openff": f"AMBER ff14SB + OpenFF {SAGE.split('-')[1]} (Sage), AM1-BCC",
                    "gaff2": f"AMBER ff14SB + {GAFF.upper()}, AM1-BCC"}[kind],
                water="amber", assign=None)


def build_openff(prot_top, prot_pos, mol, log):
    return _amber_like("openff", prot_top, prot_pos, mol, log)


def build_gaff2(prot_top, prot_pos, mol, log, workdir):
    out = _amber_like("gaff2", prot_top, prot_pos, mol, log)
    out["assign"] = gaff_penalties(mol, workdir)
    return out


def gaff_penalties(mol, workdir):
    """Run antechamber + parmchk2 to see which GAFF2 terms had to be guessed."""
    d = os.path.join(workdir, "gaff2_check")
    os.makedirs(d, exist_ok=True)
    mol.to_file(os.path.join(d, "lig.sdf"), "SDF")
    q = int(round(sum(mol.partial_charges.m) if mol.partial_charges is not None else 0))
    try:
        subprocess.run(["antechamber", "-i", "lig.sdf", "-fi", "sdf", "-o", "lig.mol2", "-fo", "mol2",
                        "-at", "gaff2", "-c", "dc", "-nc", str(q), "-dr", "no", "-pf", "y"],
                       cwd=d, check=True, capture_output=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        # -c dc (delete charges) is not in every antechamber; fall back to no charge method
        subprocess.run(["antechamber", "-i", "lig.sdf", "-fi", "sdf", "-o", "lig.mol2", "-fo", "mol2",
                        "-at", "gaff2", "-dr", "no", "-pf", "y"], cwd=d, check=True,
                       capture_output=True, text=True)
    subprocess.run(["parmchk2", "-i", "lig.mol2", "-f", "mol2", "-o", "lig.frcmod", "-s", "gaff2", "-a", "Y"],
                   cwd=d, check=True, capture_output=True, text=True)
    pens, attn = [], []
    for line in open(os.path.join(d, "lig.frcmod")):
        m = re.search(r"penalty score=\s*([\d.]+)", line)
        if m:
            p = float(m.group(1))
            if p > 0:
                pens.append((p, line.split("same as")[0].strip()))
        if "ATTN" in line:
            attn.append(line.strip())
    pens.sort(reverse=True)
    return dict(scheme="parmchk2", max_penalty=pens[0][0] if pens else 0.0, n_guessed=len(pens),
                worst=pens[:8], missing=attn)


# ----------------------------------------------------------------------------- CGenFF / CHARMM36m
def open_charmmgui(path, workdir):
    """Accept a CHARMM-GUI .tgz/.tar.gz or an extracted folder; return the folder with toppar.str."""
    if os.path.isdir(path):
        root = path
    else:
        root = os.path.join(workdir, "charmm-gui")
        if not os.path.isdir(root):
            os.makedirs(root)
            with tarfile.open(path) as tf:
                safe = [m for m in tf.getmembers() if not (m.name.startswith("/") or ".." in m.name)
                        and (m.isfile() or m.isdir())]
                tf.extractall(root, members=safe)
    hits = glob.glob(os.path.join(root, "**", "toppar.str"), recursive=True)
    if not hits:
        raise SystemExit(f"No toppar.str in {path}; is this a CHARMM-GUI archive?")
    return os.path.dirname(sorted(hits, key=len)[0])


ESSENTIAL = ("top_all36_prot.rtf", "par_all36m_prot.prm", "top_all36_cgenff.rtf", "par_all36_cgenff.prm",
             "toppar_water_ions.str", "toppar_all36_prot_modify_res.str")


def _toppar_files(cg_dir):
    files = []
    for line in open(os.path.join(cg_dir, "toppar.str")):
        line = line.split("!")[0].strip()
        m = re.match(r"(?i)open\s+read\s+card\s+unit\s+\d+\s+name\s+(\S+)", line) or \
            re.match(r"(?i)stream\s+(\S+)", line)
        if m:
            files.append(os.path.join(cg_dir, m.group(1)))
    return files


def charmm_params(cg_dir, override_str=None, log=print):
    files = _toppar_files(cg_dir)
    wanted = [f for f in files if os.path.basename(f) in ESSENTIAL or "/lig" in f.replace(cg_dir, "")
              or os.path.basename(os.path.dirname(f)) not in ("toppar",)]
    # rtf/prm must be read before streams that patch them; keep toppar.str order
    params = parmed.charmm.CharmmParameterSet()
    for f in wanted:
        if not os.path.exists(f):
            continue
        ext = os.path.splitext(f)[1].lower()
        try:
            if ext == ".rtf":
                params.read_topology_file(f)
            elif ext == ".prm":
                params.read_parameter_file(f)
            elif ext == ".str":
                params.read_stream_file(f)
        except Exception as e:  # noqa: BLE001
            log(f"  warning: ParmEd could not read {os.path.basename(f)}: {e}")
    if override_str:
        params.read_stream_file(override_str)
    # CHARMM files store LJ well depths as negative numbers; ParmEd 4.3 keeps that sign and its GROMACS writer
    # copies it, which gives NaN LJ energies (sqrt of a negative combined epsilon). Make them positive here.
    for at in params.atom_types.values():
        if at.epsilon is not None and at.epsilon < 0:
            at.epsilon = -at.epsilon
        if at.epsilon_14 is not None and at.epsilon_14 < 0:
            at.epsilon_14 = -at.epsilon_14
    return params


def cgenff_penalties(rtf_or_str_text):
    param = re.search(r"param penalty=\s*([\d.]+)\s*;\s*charge penalty=\s*([\d.]+)", rtf_or_str_text)
    terms = re.findall(r"^(\S+(?:\s+\S+){1,3})\s+[-\d.]+\s+.*penalty=\s*([\d.]+)", rtf_or_str_text, re.M)
    worst = sorted({(float(p), " ".join(t.split()[:4])) for t, p in terms}, reverse=True)
    atoms = re.findall(r"^ATOM\s+(\S+)\s+(\S+)\s+([-\d.]+)\s*!\s*([\d.]+)", rtf_or_str_text, re.M)
    return dict(scheme="cgenff",
                max_penalty=float(param.group(1)) if param else (worst[0][0] if worst else 0.0),
                max_charge_penalty=float(param.group(2)) if param else
                (max(float(a[3]) for a in atoms) if atoms else 0.0),
                n_over_50=sum(1 for p, _ in worst if p > 50), n_10_50=sum(1 for p, _ in worst if 10 < p <= 50),
                worst=worst[:8], missing=[])


def build_cgenff(cg_archive, lig_names, workdir, log, override_str=None):
    cg_dir = open_charmmgui(cg_archive, workdir)
    psfs = sorted(p for p in glob.glob(os.path.join(cg_dir, "step*.psf")) if ".orig." not in p)
    if not psfs:
        raise SystemExit("CHARMM-GUI archive has no step*.psf")
    psf_path = [p for p in psfs if "pdbreader" in p or "step1" in p][0] if any(
        "step1" in p for p in psfs) else psfs[0]
    crd_path = psf_path[:-4] + ".crd"
    log(f"  reading {os.path.basename(psf_path)} and CHARMM toppar...")
    params = charmm_params(cg_dir, override_str, log)
    psf = parmed.charmm.CharmmPsfFile(psf_path)
    crd = parmed.charmm.CharmmCrdFile(crd_path) if os.path.exists(crd_path) else \
        parmed.load_file(psf_path[:-4] + ".pdb")
    psf.coordinates = crd.coordinates
    psf.load_parameters(params)

    lig_res = [r for r in psf.residues if r.name.upper() in params.residues and
               len(r.atoms) == len(lig_names) and r.name.upper() == "LIG"] or \
              [r for r in psf.residues if len(r.atoms) == len(lig_names) and r.name not in
               ("TIP3", "SOD", "CLA", "POT")]
    if not lig_res:
        raise SystemExit("Could not find the ligand residue in the CHARMM-GUI PSF.")
    lres = lig_res[0]
    tmpl = params.residues.get(lres.name.upper())
    changed = []
    if tmpl is not None:
        tq = {a.name: a.charge for a in tmpl.atoms}
        for a in lres.atoms:
            if a.name in tq and abs(a.charge - tq[a.name]) > 1e-4:
                changed.append((a.name, a.charge, tq[a.name]))
                a.charge = tq[a.name]
        if changed:
            log(f"  applied {len(changed)} ligand charges from the override topology")

    # penalties: from override .str if given, else lig/*.rtf + lig/*.prm
    if override_str:
        text = open(override_str).read()
    else:
        text = "".join(open(f).read() for f in glob.glob(os.path.join(cg_dir, "lig*", "*.rtf"))
                       + glob.glob(os.path.join(cg_dir, "lig*", "*.prm")))
    assign = cgenff_penalties(text)

    # map CHARMM ligand atom order onto input order by name
    names = [a.name for a in lres.atoms]
    missing = [n for n in lig_names if n not in names]
    if missing:
        raise SystemExit(f"Ligand atom names in the CHARMM-GUI PSF differ from the input: {missing[:5]}")
    sel = f":{lres.idx + 1}"
    lig_struct = psf[sel]
    order = [names.index(n) for n in lig_names]          # input atom i -> CHARMM ligand atom order[i]
    lig_system = lig_struct.createSystem(nonbondedMethod=app.NoCutoff, constraints=None,
                                         removeCMMotion=False)
    return dict(kind="cgenff", structure=psf, omm_system=None, lig_system=lig_system,
                lig_structure=lig_struct, lig_order=order, params=params,
                ff_label="CHARMM36m + CGenFF" + (" (corrected .str)" if override_str else ""),
                water="charmm", assign=assign, charges_changed=changed, cg_dir=cg_dir,
                psf_path=psf_path)
