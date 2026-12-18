"""ligtop: build and compare protein+ligand GROMACS systems.

  python -m ligtop build complex.pdb --ligand lig.sdf [--charmm-gui archive.tgz] [--cgenff-str fixed.str]
                   [--qm-opt opt.xyz] [--qm-scan scan.xyz:9,8,1,2 ...] [--routes openff,gaff2,cgenff]
                   [--build best|all|<route>] [-o outdir]
"""
from __future__ import annotations

import argparse
import os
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
    b.add_argument("--ligand", required=True, help="ligand SDF with all hydrogens, same pose as the PDB")
    b.add_argument("--ligand-resname", help="ligand residue name in the PDB (default: largest HETATM group)")
    b.add_argument("--charmm-gui", help="CHARMM-GUI archive or folder (enables the CGenFF route)")
    b.add_argument("--cgenff-str", help="corrected CGenFF .str overriding the archive's ligand files")
    b.add_argument("--qm-opt", help="QM-optimized ligand XYZ (input atom order) for the geometry check")
    b.add_argument("--qm-scan", action="append", default=[],
                   help="QM relaxed scan as FILE.xyz:a,b,c,d (1-based atoms); repeatable")
    b.add_argument("--routes", default="openff,gaff2,cgenff")
    b.add_argument("--build", default="best", help="best | all | comma list of routes to build")
    b.add_argument("--ph", type=float, default=7.4)
    b.add_argument("--pad", type=float, default=1.0, help="solvent padding, nm")
    b.add_argument("--box", default="dodecahedron", choices=["dodecahedron", "cubic", "triclinic"])
    b.add_argument("--conc", type=float, default=0.15, help="salt, mol/L")
    b.add_argument("--temp", type=float, default=310.15)
    b.add_argument("--md-ns", type=float, default=100)
    b.add_argument("--add-missing-loops", action="store_true")
    b.add_argument("--run-em", action="store_true", help="run energy minimization to check the system")
    b.add_argument("-o", "--out", default="ligtop_out")
    f = sub.add_parser("fix-gaps", help="repair a CHARMM-GUI PSF that bonds across chain gaps (CTER/NTER patches)")
    f.add_argument("archive", help="CHARMM-GUI .tgz or extracted folder")
    f.add_argument("-o", "--out", required=True, help="output folder (a repaired copy of the CHARMM-GUI folder)")
    return p.parse_args(argv)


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
    cx = inputs.read_complex(a.complex, a.ligand, a.ligand_resname)
    notes = list(cx.notes)
    lig = cx.ligand_resname
    log(f"  ligand {lig}: {cx.rdmol.GetNumAtoms()} atoms, formal charge {cx.formal_charge:+d}")

    routes = []
    prot_top = prot_pos = None
    if any(r in routes_wanted for r in ("openff", "gaff2")):
        log("[2/6] preparing protein (PDBFixer, pH %.1f) and AM1-BCC charges" % a.ph)
        ppdb, breaks = inputs.write_protein_pdb(cx.protein_lines, os.path.join(work, "protein_in.pdb"))
        for c, i, j, dist in breaks:
            notes.append(f"Chain break in chain {c} between residues {i} and {j} (C-N {dist:.1f} A, missing "
                         f"residues). AMBER/OpenFF routes: split into separate chains with charged termini.")
        prot_top, prot_pos, pn = protein.prepare_protein(ppdb, a.ph, a.add_missing_loops)
        notes += pn
        mol = ffbuild.offmol_from_rdkit(cx.rdmol, cx.atom_names, lig)
        ffbuild.assign_am1bcc(mol, log)

    log("[3/6] building force-field routes")
    for r in routes_wanted:
        try:
            if r == "openff":
                routes.append(ffbuild.build_openff(prot_top, prot_pos, mol, log))
            elif r == "gaff2":
                routes.append(ffbuild.build_gaff2(prot_top, prot_pos, mol, log, work))
            elif r == "cgenff":
                routes.append(ffbuild.build_cgenff(a.charmm_gui, cx.atom_names, work, log, a.cgenff_str))
            else:
                log(f"  unknown route {r}, skipped")
        except Exception as e:  # noqa: BLE001
            log(f"  route {r} FAILED: {e}")
            traceback.print_exc()
            notes.append(f"Route {r} failed: {e}")
    for r in list(routes):
        lb = long_bonds(r["structure"])
        if lb:
            msg = (f"{r['ff_label']}: {len(lb)} bond(s) longer than 2.5 A, e.g. {lb[0]}. "
                   + ("The CHARMM-GUI PSF bonds across a chain gap; rebuild it in CHARMM-GUI with the gap "
                      "handled (model the missing residues, or terminate the chain with NTER/CTER patches)."
                      if r["kind"] == "cgenff" else "Check the input structure."))
            log("  NOT BUILDABLE " + msg)
            notes.append("NOT BUILDABLE " + msg)
            r["buildable"] = False
            r["ff_label"] += " [not buildable]"
        else:
            r["buildable"] = True
    if not any(r["buildable"] for r in routes):
        raise SystemExit("No route can be built; see the messages above.")

    log("[4/6] scoring ligand parameters")
    ref = None
    if a.qm_opt:
        ref = quality.read_scan(a.qm_opt)[0][0] if _has_energy(a.qm_opt) else _read_xyz(a.qm_opt)
        geom_ref = f"the QM-optimized structure ({os.path.basename(a.qm_opt)})"
    else:
        ref = cx.rdmol.GetConformer().GetPositions()
        geom_ref = "the input (docked) pose; give --qm-opt for a meaningful test"
    scans = []
    for s in a.qm_scan:
        f, idx = s.rsplit(":", 1)
        scans.append((f, [int(v) for v in idx.split(",")]))
    for r in routes:
        q = quality.charges_input_order(r)
        r["charges"] = q
        r["charge_flags"] = quality.charge_checks(cx.rdmol, q)
        try:
            r["geom_rmsd"] = quality.geometry_check(r, cx.rdmol, ref)
        except Exception as e:  # noqa: BLE001
            r["geom_rmsd"] = None
            notes.append(f"{r['kind']}: geometry check failed: {e}")
        r["scans"] = []
        for f, idx in scans:
            log(f"  {r['kind']}: MM relaxed scan on {os.path.basename(f)}")
            r["scans"].append(quality.scan_check(r, cx.rdmol, f, idx))
        r["score"], r["score_parts"] = quality.score_route(r)
        log(f"  {r['ff_label']}: score {r['score']} {r['score_parts']}")
    best_any = min(routes, key=lambda r: r["score"])
    best = min((r for r in routes if r["buildable"]), key=lambda r: r["score"])
    reason = "Lowest combined score."
    if best_any is not best:
        reason = (f"{best_any['ff_label']} scored best ({best_any['score']}) but its system cannot be built as "
                  f"given; {best['ff_label']} is the best buildable route ({best['score']}).")
    if not scans and not a.qm_opt:
        reason += (" No QM data was given, so this rests on assignment penalties and charge checks only;"
                   " add --qm-opt/--qm-scan for a stronger comparison.")

    log("[5/6] writing GROMACS systems")
    which = [best] if a.build == "best" else routes if a.build == "all" else \
        [r for r in routes if r["kind"] in a.build.split(",")]
    which = [r for r in which if r["buildable"]]
    built, validation = [], {}
    for r in which:
        d = os.path.join(out, r["kind"])
        try:
            v = export_route(r, d, lig, a, log)
            built.append(d)
            validation.update({f"{r['kind']}: {k}": val for k, val in v.items()})
        except Exception as e:  # noqa: BLE001
            log(f"  export of {r['kind']} FAILED: {e}")
            traceback.print_exc()
            notes.append(f"GROMACS export of {r['kind']} failed: {e}")

    log("[6/6] report")
    summary = dict(
        name=os.path.basename(a.complex), recommended=best["kind"], recommended_label=best["ff_label"],
        recommend_reason=reason, geom_ref=geom_ref, atom_names=cx.atom_names, notes=notes, built=built,
        validation=validation, charges={r["ff_label"]: list(map(float, r["charges"])) for r in routes},
        routes=[{k: v for k, v in r.items() if k in ("kind", "ff_label", "assign", "charge_flags", "geom_rmsd",
                                                     "scans", "score", "score_parts")} for r in routes])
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
    lines = open(path).read().splitlines()
    n = int(lines[0])
    return np.array([[float(v) for v in l.split()[1:4]] for l in lines[2:2 + n]])


def export_route(r, d, lig, a, log):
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
    gmx.finalize_topology(os.path.join(d, "topol.top"), wp, lig)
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
    counts = gmx.write_index(os.path.join(d, "system.gro"), os.path.join(d, "index.ndx"), lig)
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
    elif a.cmd == "fix-gaps":
        from . import charmm_gaps
        work = os.path.abspath(a.out) + "_extract"
        cg_dir = ffbuild.open_charmmgui(a.archive, work)
        out, rep = charmm_gaps.fix_gaps(cg_dir, os.path.abspath(a.out), log)
        if out:
            for r in rep:
                log(r)
            log(f"fixed CHARMM-GUI folder: {out}  (use it with: ligtop build ... --charmm-gui {out})")
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
