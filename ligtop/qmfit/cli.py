"""`ligtop fit ...`: fit CGenFF ligand parameters to QM data and write a new .str.

  ligtop fit torsions   --complex c.pdb --ligand l.sdf --charmm-gui DIR --str in.str -o out.str
                        --scan scan.xyz:9,8,1,2 [--scan ...] [--types T1-T2-T3-T4 ...] [--min-penalty P]
  ligtop fit rings      (same inputs) --conf A=A_mp2.xyz --conf B=B_mp2.xyz [--relax C=C_start.xyz:B]
                        [--angle CG3RC1-CG3RC1-CG3RC1[:K]] [--types ...] [--min-penalty 10]
  ligtop fit charges    --charmm-gui DIR --str in.str --geom opt.xyz --water water_qm.json -o out.str
                        [--group C1,O2 ...] [--drop SITE]
  ligtop fit confsearch (same inputs as torsions) --ref A=A_mp2.xyz [--ref ...] [--openff] [--write N DIR]

QM inputs come from qm/psi4_qm.py (opt, scan, water). Each fit writes the whole .str with the changed
lines marked, so the steps can be chained: torsions -> rings -> torsions ... -> charges.
"""
from __future__ import annotations

import os


from .. import ffbuild
from . import core


def add_parser(sub):
    f = sub.add_parser("fit", help="fit CGenFF ligand parameters (torsions, rings, charges) to QM data",
                       description=__doc__, formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    fs = f.add_subparsers(dest="fitcmd", required=True)

    def common(p, ligand=True):
        if ligand:
            p.add_argument("--complex", required=True, help="complex PDB used for the CHARMM-GUI system")
            p.add_argument("--ligand", required=True, help="ligand SDF (atom order of the QM xyz files)")
            p.add_argument("--resname", help="ligand residue name if the PDB has several")
        p.add_argument("--charmm-gui", required=True, help="CHARMM-GUI folder or archive (toppar)")
        p.add_argument("--str", required=True, help="CGenFF .str to start from")
        p.add_argument("-o", "--out", help="output .str")

    t = fs.add_parser("torsions", help="dihedral terms from relaxed QM scans")
    common(t)
    t.add_argument("--scan", action="append", required=True, help="SCAN.xyz:a,b,c,d (1-based atoms)")
    t.add_argument("--types", nargs="+", help="dihedral types to refit, T1-T2-T3-T4 (default: .str types across "
                                              "each scanned bond)")
    t.add_argument("--min-penalty", type=float, default=0.0)
    t.add_argument("--ns", default="1,2,3,4", help="multiplicities to fit")
    t.add_argument("--ridge", type=float, default=0.3)

    r = fs.add_parser("rings", help="ring dihedrals and angle equilibria from QM ring conformers")
    common(r)
    r.add_argument("--conf", action="append", required=True,
                   help="NAME=conf.xyz, a QM minimum with 'E <hartree>' in the comment; the first is the reference")
    r.add_argument("--relax", action="append", default=[],
                   help="NAME=start.xyz:TARGET, a start geometry that QM relaxes into conformer TARGET; "
                        "TARGET+E also fits its MM energy to TARGET's QM energy")
    r.add_argument("--angle", action="append", default=[], help="angle type to refit, T1-T2-T3[:K] (K default: current)")
    r.add_argument("--types", nargs="+", help="dihedral types (default: .str ring types with penalty >= --min-penalty)")
    r.add_argument("--min-penalty", type=float, default=10.0, help="CGenFF: >10 needs validation")
    r.add_argument("--ns", default="1,2,3,6")
    r.add_argument("--starts", default="110,100", help="theta0 start values for the angle(s)")
    r.add_argument("--angle-prior", default="111:4", help="theta0 restraint center:width (deg)")
    r.add_argument("--maxfev", type=int, default=4000)

    c = fs.add_parser("charges", help="partial charges from QM water interactions and the dipole")
    common(c, ligand=False)
    c.add_argument("--geom", required=True, help="QM geometry used for the water scans (xyz)")
    c.add_argument("--water", required=True, help="water_qm.json from qm/psi4_qm.py water")
    c.add_argument("--group", action="append", help="charge group to fit, e.g. C1,O2 (default: automatic)")
    c.add_argument("--drop", action="append", default=[], help="water site to leave out")

    s = fs.add_parser("confsearch", help="MM ring-conformer search: are the lowest minima the QM ones?")
    common(s)
    s.add_argument("--ref", action="append", default=[], help="NAME=qm.xyz shapes to label minima with")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--openff", action="store_true", help="also search with OpenFF Sage (AM1-BCC)")
    s.add_argument("--write", nargs=2, metavar=("N", "DIR"),
                   help="write the N lowest unlabelled shapes per force field as start xyz files")
    return f


def _types(spec):
    return [core.key(x.split("-")) for x in spec] if spec else None


def _ligand(a):
    return core.Ligand(a.complex, a.ligand, a.charmm_gui, a.str, a.resname)


def run(a, log=print):
    out = a.out or (os.path.splitext(a.str)[0] + f"_{a.fitcmd}.str") if a.fitcmd != "confsearch" else None
    if a.fitcmd == "torsions":
        from .torsions import fit_torsions
        lig = _ligand(a)
        scans = []
        for s in a.scan:
            path, atoms = s.rsplit(":", 1)
            scans.append((path, tuple(int(v) for v in atoms.split(","))))
        types = None
        if a.types:
            want = _types(a.types)
            inst = lig.dihedral_instances()
            types = [[k for k in want if any({q[1], q[2]} == {idx[1] - 1, idx[2] - 1} for q in inst.get(k, []))]
                     for _, idx in scans]
        coefs, _ = fit_torsions(lig, scans, types, ns=tuple(int(v) for v in a.ns.split(",")), ridge=a.ridge,
                                min_penalty=a.min_penalty, log=log)
        text = core.set_dihedrals(lig.text, coefs, "fitted to QM torsion scan")
        text = core.refresh_header(text, "QM torsions")
    elif a.fitcmd == "rings":
        from .rings import fit_rings, auto_ring_types, suspicious_angles
        lig = _ligand(a)
        confs = {}
        targets = []
        for c in a.conf:
            name, path = c.split("=", 1)
            _, x, e = core.read_xyz(path)
            if e is None:
                raise SystemExit(f"{path}: no 'E <hartree>' in the comment line")
            confs[name] = x
            targets.append(dict(name=name, start=x, target=x, energy=e))
        for r in a.relax:
            name, rest = r.split("=", 1)
            path, tgt = rest.rsplit(":", 1)
            use_e = tgt.endswith("+E")
            tgt = tgt[:-2] if use_e else tgt
            e = next(t["energy"] for t in targets if t["name"] == tgt) if use_e else None
            targets.append(dict(name=f"{name}->{tgt}", start=core.read_xyz(path)[1], target=confs[tgt], energy=e))
        sus = suspicious_angles(lig, next(iter(confs.values())))
        for k, v in sus.items():
            log(f"  note: angle {core.tname(k)} theta0 {v[0][1]:.1f} vs QM {v[0][2]:.1f} deg "
                f"({', '.join('-'.join(x[0]) for x in v)}); refit it with --angle {core.tname(k)}")
        keys = _types(a.types) or auto_ring_types(lig, a.min_penalty)
        log("  ring dihedral types: " + ", ".join(core.tname(k) for k in keys))
        angles = {}
        for s in a.angle:
            t, _, kval = s.partition(":")
            k = core.key(t.split("-"))
            angles[k] = float(kval) if kval else core.str_angle(lig.text, k, lig.params)[0]
        center, width = (float(v) for v in a.angle_prior.split(":"))
        coefs, ang, _ = fit_rings(lig, targets, keys, angles, ns=tuple(int(v) for v in a.ns.split(",")),
                                  starts=[float(v) for v in a.starts.split(",")], angle_prior=(center, width),
                                  maxfev=a.maxfev, log=log)
        text = core.set_dihedrals(lig.text, coefs, "fitted to QM ring conformers")
        for k, (kk, th) in ang.items():
            text = core.set_angle(text, k, kk, th, "fitted to QM ring conformers")
        text = core.refresh_header(text, "QM ring conformers")
    elif a.fitcmd == "charges":
        from .charges import fit_charges
        text = open(a.str).read()
        params = ffbuild.charmm_params(ffbuild.open_charmmgui(a.charmm_gui, os.path.splitext(a.str)[0] + "_cg"),
                                       a.str, lambda *x: None)
        _, xyz, _ = core.read_xyz(a.geom)
        groups = [tuple(g.split(",")) for g in a.group] if a.group else None
        new, _ = fit_charges(text, params, xyz, a.water, groups, drop=set(a.drop), log=log)
        text = core.set_charges(text, new, "fitted: QM water interactions + dipole")
        text = core.refresh_header(text, "QM charges")
    else:
        from .rings import conf_search, openff_system
        lig = _ligand(a)
        refs = {}
        for r in a.ref:
            name, path = r.split("=", 1)
            refs[name] = core.read_xyz(path)[1]
        ffs = [("cgenff", lig.system, lig.order)]
        if a.openff:
            ffs.append(("openff", openff_system(lig), list(range(len(lig.names)))))
        for label, system, order in ffs:
            cl = conf_search(system, order, lig.rdmol, refs or {"input pose": lig.pose}, n_conf=a.n)
            log(f"== {label}: {len(cl)} ring shapes from {a.n} starts (kcal/mol vs the minimum from "
                f"{next(iter(refs)) if refs else 'the input pose'})")
            for c in cl[:10]:
                log(f"   {c['e']:+7.2f}  {c['label'] or 'not in refs':12s} ring-dihedral RMS "
                    f"{c['dist'] if c['dist'] is not None else float('nan'):5.1f} deg, found {c['count']}x")
            if a.write:
                n, d = int(a.write[0]), a.write[1]
                os.makedirs(d, exist_ok=True)
                elems = [at.GetSymbol() for at in lig.rdmol.GetAtoms()]
                for i, c in enumerate([c for c in cl if c["label"] is None][:n], 1):
                    p = os.path.join(d, f"{label}_shape{i}.xyz")
                    core.write_xyz(p, elems, c["x"], f"{label} ring shape {i}, MM {c['e']:+.2f} kcal/mol")
                    log(f"   wrote {p}")
        return None
    open(out, "w").write(text)
    log(f"wrote {out}")
    return out


__all__ = ["add_parser", "run"]
