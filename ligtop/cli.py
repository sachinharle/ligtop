"""ligtop: build and compare protein+ligand GROMACS systems.

  ligtop build complex.pdb [--ligand lig.sdf ...] [--ligand-smiles [RES:]SMILES] [--charmm-gui archive.tgz]
               [--cgenff-str fixed.str] [--qm-opt [RES:]opt.xyz] [--qm-scan [RES:]scan.xyz:9,8,1,2 ...]
               [--sequence seq.fasta] [--caps gaps|none] [--protonation propka|openmm|charmm-gui]
               [--routes openff,gaff2,cgenff] [--build best|all|<route>] [-o outdir]
  ligtop pdb2sdf complex.pdb -o lig.sdf [--smiles [RES:]SMILES] [--compare-obabel] [--list]
  ligtop fix-gaps charmm-gui.tgz -o fixed_dir [--caps neutral|charged]
  ligtop fit torsions|rings|charges|confsearch ...   (CGenFF parameters from QM data; see ligtop fit -h)
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
import traceback

import numpy as np
import parmed
import warnings
from openmm import app, unit

from . import ffbuild, gmx, inputs, protein, quality, report


def log(msg):
    print(msg, flush=True)


def parse_args(argv):
    p = argparse.ArgumentParser(prog="ligtop", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="parametrize, compare and build GROMACS systems")
    b.add_argument("complex", help="complex PDB (protein ATOM + ligand HETATM)")
    b.add_argument("--ligand", action="append",
                   help="ligand SDF with all hydrogens, same pose as the PDB; repeat for several ligands "
                        "(an SDF may also hold several molecules). Omit it and the ligand is taken from the "
                        "complex PDB, its bond orders perceived from CONECT records and valences")
    b.add_argument("--ligand-resname", action="append", help="restrict ligand matching to these residue names")
    b.add_argument("--ligand-smiles", action="append", default=[],
                   help="[RES:]SMILES reference for a ligand read from the PDB: bond orders are copied from "
                        "it instead of being perceived (the reliable way; repeatable)")
    b.add_argument("--ligand-charge", action="append", default=[],
                   help="[RES:]N net formal charge of a ligand read from the PDB (default 0; repeatable)")
    b.add_argument("--charmm-gui", help="CHARMM-GUI archive or folder (enables the CGenFF route)")
    b.add_argument("--cgenff-str", help="corrected CGenFF .str overriding the archive's ligand files")
    b.add_argument("--qm-opt", action="append", default=[],
                   help="[RES:]OPT.xyz QM-optimized ligand (input atom order); repeatable, one per ligand")
    b.add_argument("--qm-scan", action="append", default=[],
                   help="[RES:]SCAN.xyz:a,b,c,d QM relaxed scan (1-based atoms); repeatable")
    b.add_argument("--routes", default="openff,gaff2,cgenff")
    b.add_argument("--build", default="best", help="best | all | comma list of routes to build")
    b.add_argument("--ph", type=float, default=7.4)
    b.add_argument("--pad", type=float, default=1.0, help="solvent padding, nm")
    b.add_argument("--box", default="dodecahedron", choices=["dodecahedron", "cubic", "triclinic"])
    b.add_argument("--conc", type=float, default=0.15, help="salt, mol/L")
    b.add_argument("--temp", type=float, default=310.15)
    b.add_argument("--md-ns", type=float, default=100)
    b.add_argument("--sequence", help="FASTA with the full protein sequence: missing residues are modelled")
    b.add_argument("--model-termini", action="store_true", help="with --sequence, also build missing terminal tails")
    b.add_argument("--caps", default="gaps", choices=["gaps", "none"],
                   help="gaps: neutral ACE/NME caps at chain gaps (default); none: charged termini")
    b.add_argument("--protonation", default="propka", choices=["propka", "openmm", "charmm-gui"],
                   help="propka (default), openmm rules, or copy the CHARMM-GUI states for like-for-like routes")
    b.add_argument("--no-metals", action="store_true", help="drop metal ions instead of keeping them")
    b.add_argument("--run-em", action="store_true", help="run energy minimization to check the system")
    b.add_argument("-o", "--out", default="ligtop_out")
    from .qmfit import cli as fitcli
    fitcli.add_parser(sub)
    from . import pdb2sdf as pdb2sdf_cmd
    pdb2sdf_cmd.add_parser(sub)
    f = sub.add_parser("fix-gaps", help="repair a CHARMM-GUI PSF that bonds across chain gaps (CTER/NTER patches)")
    f.add_argument("archive", help="CHARMM-GUI .tgz or extracted folder")
    f.add_argument("-o", "--out", required=True, help="output folder (a repaired copy of the CHARMM-GUI folder)")
    f.add_argument("--caps", default="neutral", choices=["neutral", "charged"],
                   help="neutral: ACE/CT3 caps at the gap (default); charged: NTER/CTER termini")
    return p.parse_args(argv)


def _keyed(items, cast):
    """'[RES:]value' -> {resname: value}, with the unprefixed one under None (the default for any ligand).

    A prefix is only read as a residue name when it looks like one, so a SMILES containing ':' is safe."""
    out = {}
    for it in items:
        res, _, rest = it.partition(":")
        if rest and re.fullmatch(r"[A-Z0-9]{1,3}", res):
            out[res] = cast(rest)
        else:
            out[None] = cast(it)
    return out


def _qm_args(items, ligs, with_atoms):
    """'[RES:]file[:a,b,c,d]' -> list of (resname, file, atoms)."""
    out = []
    names = {lg.resname for lg in ligs}
    for it in items:
        parts = it.split(":")
        res = parts.pop(0) if parts[0] in names and len(parts) > 1 else ligs[0].resname
        atoms = [int(v) for v in parts.pop().split(",")] if with_atoms else None
        out.append((res, ":".join(parts), atoms))
    return out


def build_cmd(a):
    t0 = time.time()
    out = os.path.abspath(a.out)
    work = os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)
    routes_wanted = [r.strip() for r in a.routes.split(",") if r.strip()]
    if "cgenff" in routes_wanted and not a.charmm_gui:
        log("CGenFF route skipped: give --charmm-gui (CGenFF parameters come from CHARMM-GUI or the CGenFF server).")
        routes_wanted.remove("cgenff")

    log("[1/6] reading inputs")
    cx = inputs.read_complex(a.complex, a.ligand, a.ligand_resname, keep_metals=not a.no_metals,
                             smiles=_keyed(a.ligand_smiles, str), charges=_keyed(a.ligand_charge, int))
    notes = list(cx.notes)
    for lg in cx.ligands:
        log(f"  ligand {lg.resname}: {lg.rdmol.GetNumAtoms()} atoms, formal charge {lg.formal_charge:+d}")
    lignames = list(dict.fromkeys(lg.resname for lg in cx.ligands))

    routes, prot_top, prot_pos, offmols = [], None, None, None
    if any(r in routes_wanted for r in ("openff", "gaff2")):
        log(f"[2/6] preparing protein (pH {a.ph}, protonation: {a.protonation}) and AM1-BCC charges")
        ppdb, breaks, pairs = inputs.write_protein_pdb(cx.protein_lines, os.path.join(work, "protein_in.pdb"),
                                                       split_breaks=not a.sequence)
        for c, i, j, dist in breaks:
            notes.append(f"Chain break in chain {c} between residues {i} and {j} (C-N {dist:.1f} A).")
        cstates = None
        if a.protonation == "charmm-gui":
            if not a.charmm_gui:
                raise SystemExit("--protonation charmm-gui needs --charmm-gui")
            from . import protonation
            cg_dir = ffbuild.open_charmmgui(a.charmm_gui, work)
            psf = sorted((p for p in __import__("glob").glob(os.path.join(cg_dir, "step*.psf")) if ".orig." not in p),
                         key=lambda p: (not os.path.basename(p).startswith("step1"), p))[0]
            cstates = protonation.charmm_gui_states(psf)
        prot_top, prot_pos, pn, _ = protein.prepare_protein(
            ppdb, a.ph, gap_pairs=pairs, sequence=a.sequence, caps=a.caps, model_termini=a.model_termini,
            mode=a.protonation, ligand_lines=[l for lg in cx.ligands for l in lg.lines],
            metal_xyz=np.array([m.xyz for m in cx.metals]) if cx.metals else None, charmm_states=cstates,
            workdir=work, log=log)
        notes += pn
        offmols = ffbuild.unique_ligands(cx.ligands, log)

    log("[3/6] building force-field routes")
    for r in routes_wanted:
        try:
            if r == "openff":
                routes.append(ffbuild.build_openff(prot_top, prot_pos, cx.ligands, offmols, cx.metals, log))
            elif r == "gaff2":
                routes.append(ffbuild.build_gaff2(prot_top, prot_pos, cx.ligands, offmols, cx.metals, log, work))
            elif r == "cgenff":
                routes.append(ffbuild.build_cgenff(a.charmm_gui, cx.ligands, work, log, a.cgenff_str))
            else:
                log(f"  unknown route {r}, skipped")
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            log(f"  route {r} FAILED: {e}")
            traceback.print_exc()
            notes.append(f"Route {r} failed: {e}")
    for r in list(routes):
        lb = long_bonds(r["structure"])
        r["buildable"] = not lb
        if lb:
            msg = (f"{r['ff_label']}: {len(lb)} bond(s) longer than 2.5 A, e.g. {lb[0]}. "
                   + ("The CHARMM-GUI PSF bonds across a chain gap; repair it with `ligtop fix-gaps` or rebuild it "
                      "in CHARMM-GUI with the gap modelled." if r["kind"] == "cgenff" else "Check the input structure."))
            log("  NOT BUILDABLE " + msg)
            notes.append("NOT BUILDABLE " + msg)
            r["ff_label"] += " [not buildable]"
    if not any(r["buildable"] for r in routes):
        raise SystemExit("No route can be built; see the messages above.")

    log("[4/6] scoring ligand parameters")
    by_name = {lg.resname: lg for lg in cx.ligands}
    qm_opt = {res: f for res, f, _ in _qm_args(a.qm_opt, cx.ligands, False)}
    qm_scans = _qm_args(a.qm_scan, cx.ligands, True)
    geom_ref = {}
    for res in lignames:
        if res in qm_opt:
            geom_ref[res] = f"QM-optimized structure ({os.path.basename(qm_opt[res])})"
        else:
            geom_ref[res] = "input (docked) pose; give --qm-opt for a meaningful test"
    for r in routes:
        for le in r["ligands"]:
            lg = by_name[le["resname"]]
            ref = _read_xyz(qm_opt[lg.resname]) if lg.resname in qm_opt else lg.xyz
            le["charges"] = quality.charges_input_order(le)
            le["charge_flags"] = quality.charge_checks(lg.rdmol, le["charges"])
            try:
                le["geom_rmsd"] = quality.geometry_check(le, lg.rdmol, ref)
            except Exception as e:  # noqa: BLE001
                le["geom_rmsd"] = None
                notes.append(f"{r['kind']} {lg.resname}: geometry check failed: {e}")
            le["scans"] = []
            for res, f, idx in qm_scans:
                if res == lg.resname:
                    log(f"  {r['kind']} {res}: MM relaxed scan on {os.path.basename(f)}")
                    le["scans"].append(quality.scan_check(le, lg.rdmol, f, idx))
        r["score"], r["score_parts"] = quality.score_route(r)
        log(f"  {r['ff_label']}: score {r['score']} {r['score_parts']}")
    best_any = min(routes, key=lambda r: r["score"])
    best = min((r for r in routes if r["buildable"]), key=lambda r: r["score"])
    reason = "Lowest combined score."
    if best_any is not best:
        reason = (f"{best_any['ff_label']} scored best ({best_any['score']}) but its system cannot be built as "
                  f"given; {best['ff_label']} is the best buildable route ({best['score']}).")
    if not qm_scans and not qm_opt:
        reason += (" No QM data was given, so this rests on assignment penalties and charge checks only;"
                   " add --qm-opt/--qm-scan for a stronger comparison.")

    log("[5/6] writing GROMACS systems")
    which = [best] if a.build == "best" else routes if a.build == "all" else \
        [r for r in routes if r["kind"] in a.build.split(",")]
    which = [r for r in which if r["buildable"]]
    built, validation = [], {}
    metal_names = {m.resname for m in cx.metals} | {"ZN2", "MG", "CAL", "MN", "FE2", "CO", "NI", "CU", "CD2"}
    for r in which:
        d = os.path.join(out, r["kind"])
        try:
            v = export_route(r, d, lignames, metal_names, a, log)
            built.append(d)
            validation.update({f"{r['kind']}: {k}": val for k, val in v.items()})
        except Exception as e:  # noqa: BLE001
            log(f"  export of {r['kind']} FAILED: {e}")
            traceback.print_exc()
            notes.append(f"GROMACS export of {r['kind']} failed: {e}")

    log("[6/6] report")
    keep = ("resname", "assign", "charge_flags", "geom_rmsd", "scans", "score", "score_parts", "charges")
    summary = dict(
        name=os.path.basename(a.complex), recommended=best["kind"], recommended_label=best["ff_label"],
        recommend_reason=reason, geom_ref=geom_ref, notes=notes, built=built, validation=validation,
        atom_names={res: by_name[res].atom_names for res in lignames},
        routes=[dict(kind=r["kind"], ff_label=r["ff_label"], score=r["score"], score_parts=r["score_parts"],
                     ligands=[{k: (list(map(float, v)) if k == "charges" else v) for k, v in le.items() if k in keep}
                              for le in r["ligands"]]) for r in routes])
    report.write(os.path.join(out, "report.html"), os.path.join(out, "report.json"), summary)
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {out}/report.html")


def long_bonds(struct, cutoff=2.5):
    x = np.array(struct.coordinates)
    out = []
    for b in struct.bonds:
        d = float(np.linalg.norm(x[b.atom1.idx] - x[b.atom2.idx]))
        if d > cutoff:
            out.append(f"{b.atom1.residue.name}{b.atom1.residue.number}:{b.atom1.name}-"
                       f"{b.atom2.residue.name}{b.atom2.residue.number}:{b.atom2.name} {d:.1f} A")
    return out


def _has_energy(path):
    return " E " in open(path).read().splitlines()[1] or "E(" in open(path).read().splitlines()[1]


def _read_xyz(path):
    """First frame of an XYZ file (atoms in input order)."""
    lines = open(path).read().splitlines()
    n = int(lines[0])
    return np.array([[float(v) for v in l.split()[1:4]] for l in lines[2:2 + n]])


def export_route(r, d, lignames, metal_names, a, log):
    os.makedirs(d, exist_ok=True)
    struct = r["structure"]
    log(f"  {r['kind']}: writing dry topology")
    struct.save(os.path.join(d, "complex.top"), format="gromacs", overwrite=True)
    struct.save(os.path.join(d, "complex.gro"), overwrite=True)
    if r["water"] == "charmm":
        n = gmx.add_charmm_pairtypes(os.path.join(d, "complex.top"), r["params"], struct)
        log(f"  {r['kind']}: added {n} CHARMM 1-4 pairtypes")

    v = {}
    # conversion check on the dry complex: bonded energy, source vs GROMACS
    pos = np.array(parmed.load_file(os.path.join(d, "complex.gro")).coordinates) * 0.1
    src_sys = r["omm_system"] if r["omm_system"] is not None else \
        struct.createSystem(nonbondedMethod=app.NoCutoff, constraints=None, removeCMMotion=False)
    e_src = gmx.omm_bonded(src_sys, pos)
    e_gmx, terms = gmx.gmx_bonded(d, os.path.join(d, "complex.top"), os.path.join(d, "complex.gro"))
    rel = abs(e_gmx - e_src) / max(abs(e_src), 1.0)
    v["bonded energy OpenMM vs GROMACS"] = f"{e_src:.1f} vs {e_gmx:.1f} kJ/mol ({100 * rel:.3f}% diff)"
    p_src = gmx.omm_pair14(src_sys, pos)
    p_gmx = terms.get("LJ-14", 0.0) + terms.get("Coulomb-14", 0.0)
    prel = abs(p_gmx - p_src) / max(abs(p_src), 1.0)
    v["1-4 nonbonded energy OpenMM vs GROMACS"] = f"{p_src:.1f} vs {p_gmx:.1f} kJ/mol ({100 * prel:.3f}% diff)"
    for what, r_ in (("bonded", rel), ("1-4 nonbonded", prel)):
        if r_ > 1e-3:
            log(f"  WARNING: {what} energies differ by {100 * r_:.3f}% between OpenMM and GROMACS")
    if not np.isfinite(e_gmx + p_gmx):
        raise RuntimeError("GROMACS energies of the dry complex are not finite; topology is broken")

    wp = gmx.charmm_water_ions(r["params"]) if r["water"] == "charmm" else gmx.amber_water_ions()
    shutil.copy(os.path.join(d, "complex.top"), os.path.join(d, "topol.top"))
    gmx.finalize_topology(os.path.join(d, "topol.top"), wp, lignames)
    for name, text in gmx.mdp_files(r["water"], a.temp, md_ns=a.md_ns).items():
        open(os.path.join(d, name), "w").write(text)
    open(os.path.join(d, "run.sh"), "w").write(gmx.RUN_SH)
    os.chmod(os.path.join(d, "run.sh"), 0o755)

    log(f"  {r['kind']}: box, water, ions")
    gmx.sh(["editconf", "-f", "complex.gro", "-o", "box.gro", "-bt", a.box, "-d", str(a.pad), "-c"], d, log=True)
    gmx.sh(["solvate", "-cp", "box.gro", "-cs", "spc216.gro", "-o", "solv.gro", "-p", "topol.top"], d, log=True)
    gmx.sh(["grompp", "-f", "ions.mdp", "-c", "solv.gro", "-p", "topol.top", "-o", "ions.tpr", "-maxwarn", "2"],
           d, log=True)
    gmx.sh(["genion", "-s", "ions.tpr", "-o", "system.gro", "-p", "topol.top", "-pname", "NA", "-nname", "CL",
            "-neutral", "-conc", str(a.conc)], d, stdin="SOL\n", log=True)
    counts = gmx.write_index(os.path.join(d, "system.gro"), os.path.join(d, "index.ndx"), lignames, metal_names)
    v["system atoms"] = str(counts["System"])
    gmx.sh(["grompp", "-f", "em.mdp", "-c", "system.gro", "-r", "system.gro", "-p", "topol.top", "-n", "index.ndx",
            "-o", "em.tpr"], d, log=True)
    v["grompp em.tpr"] = "ok"
    if a.run_em:
        log(f"  {r['kind']}: energy minimization")
        p = gmx.sh(["mdrun", "-deffnm", "em", "-nt", "4"], d, log=True)
        txt = open(os.path.join(d, "em.log")).read()
        last = [l for l in txt.splitlines() if "Potential Energy" in l or "Maximum force" in l]
        v["energy minimization"] = "; ".join(l.strip() for l in last[-2:])
    for f in ("box.gro", "solv.gro", "ions.tpr", "mdout.mdp"):
        if os.path.exists(os.path.join(d, f)):
            os.remove(os.path.join(d, f))
    return v


def main(argv=None):
    warnings.filterwarnings("ignore")
    a = parse_args(argv if argv is not None else sys.argv[1:])
    if a.cmd == "build":
        build_cmd(a)
    elif a.cmd == "fit":
        from .qmfit import cli as fitcli
        fitcli.run(a, log)
    elif a.cmd == "pdb2sdf":
        from . import pdb2sdf as pdb2sdf_cmd
        pdb2sdf_cmd.run(a, log)
    elif a.cmd == "fix-gaps":
        from . import charmm_gaps
        work = os.path.abspath(a.out) + "_extract"
        cg_dir = ffbuild.open_charmmgui(a.archive, work)
        out, rep = charmm_gaps.fix_gaps(cg_dir, os.path.abspath(a.out), log, caps=a.caps)
        if out:
            for r in rep:
                log(r)
            log(f"fixed CHARMM-GUI folder: {out}  (use it with: ligtop build ... --charmm-gui {out})")
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
