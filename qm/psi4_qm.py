"""QM target data for CGenFF fitting with Psi4 (run with a Psi4 environment, see environment-psi4.yml).

  python psi4_qm.py opt   start.xyz -o opt.xyz [--loose] [--maxiter 80]
      MP2/6-31G* optimisation with geomeTRIC (TRIC coordinates handle fused rings better than optking).
  python psi4_qm.py scan  opt.xyz --atoms 9,8,1,2 -o scan_name [--step 15]
      Relaxed dihedral scan over 360 deg from the optimised value, both directions, each point starting from
      the previous one. Points use loose convergence with a step cap (a capped point keeps its last geometry
      and is marked). Finished points are reused when the scan is restarted. Writes scan_name.xyz (frames
      with 'dihedral X E Y' comments, for ligtop fit torsions) and scan_name.dat.
  python psi4_qm.py water opt.xyz --str lig.str -o water_qm.json
      HF/6-31G* interaction energies with one TIP3P water at each H-bond site (acceptor lone pairs, C=O
      axis, O-H donors), distance scanned 1.5-2.8 A, plus the MP2/6-31G* and HF dipoles (ligtop fit charges).

Atom numbers are 1-based in the order of the xyz (= the SDF / .str order). The xyz must carry element
symbols. Common options: --method, --threads, --memory.
"""
import argparse
import json
import math
import os
import re
import time

import numpy as np
import psi4

COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "F": 0.57, "Cl": 1.02, "Br": 1.20, "P": 1.07}
R_OH, A_HOH = 0.9572, math.radians(104.52)
_ATOM = re.compile(r"^\s*([A-Z][a-z]?)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)")


# --------------------------------------------------------------------------------------------- basics
def read_xyz(path):
    lines = open(path).read().splitlines()
    n = int(lines[0])
    rows = [l.split() for l in lines[2:2 + n]]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows])


def write_xyz(path, elems, xyz, comment="", mode="w"):
    with open(path, mode) as f:
        f.write(f"{len(elems)}\n{comment}\n")
        for e, (x, y, z) in zip(elems, xyz):
            f.write(f"{e:2s} {x:14.8f} {y:14.8f} {z:14.8f}\n")


def make_mol(elems, xyz, charge=0, mult=1):
    body = "\n".join(f"{e} {x:.8f} {y:.8f} {z:.8f}" for e, (x, y, z) in zip(elems, xyz))
    return psi4.geometry(f"{charge} {mult}\n{body}\nunits angstrom\nno_reorient\nno_com\nsymmetry c1\n")


def setup(a, outfile):
    psi4.core.set_output_file(outfile, False)
    psi4.set_num_threads(a.threads)
    psi4.set_memory(a.memory)
    psi4.core.clean_options()
    psi4.set_options({"scf_type": "df", "mp2_type": "df", "g_convergence": "gau", "geom_maxiter": 200})


def dihedral(xyz, idx):
    p0, p1, p2, p3 = (xyz[i - 1] for i in idx)
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def last_point(outpath, n):
    """Energy and geometry of the last completed gradient in a Psi4 output (capped optimisations)."""
    t = open(outpath).read()
    g = t.rfind("-Total Gradient:")
    i = t.rfind("Geometry (in Angstrom)", 0, g)
    es = re.findall(r"\t Total Energy\s+=\s+(-?\d+\.\d+)", t[:g]) or \
        re.findall(r"@\S+ Final Energy:\s+(-?\d+\.\d+)", t[:g])
    rows = []
    for line in t[i:].splitlines()[1:]:
        m = _ATOM.match(line)
        if m:
            rows.append([float(v) for v in m.groups()[1:]])
        elif rows:
            break
    assert len(rows) == n
    return float(es[-1]), np.array(rows)


def optimize(a, elems, xyz, outfile, freeze=None, loose=False, maxiter=None):
    setup(a, outfile)
    okw = {}
    if freeze is not None:
        okw["constraints"] = {"freeze": [{"type": "dihedral", "indices": [i - 1 for i in freeze]}]}
    if loose:
        okw["convergence_set"] = "GAU_LOOSE"
        psi4.set_options({"g_convergence": "gau_loose"})
    if maxiter:
        okw["maxiter"] = maxiter
        psi4.set_options({"geom_maxiter": maxiter})
    mol = make_mol(elems, xyz, a.charge, a.mult)
    try:
        e = psi4.optimize(a.method, molecule=mol, engine="geometric", optimizer_keywords=okw)
        new, ok = mol.geometry().np * psi4.constants.bohr2angstroms, True
    except Exception as err:  # noqa: BLE001  step cap reached
        if not maxiter:
            raise
        print(f"  not converged in {maxiter} steps ({type(err).__name__}); keeping the last geometry", flush=True)
        e, new = last_point(outfile, len(elems))
        ok = False
    psi4.core.clean()
    return e, new, ok


# --------------------------------------------------------------------------------------------- opt
def cmd_opt(a):
    elems, xyz = read_xyz(a.xyz)
    t = time.time()
    e, new, ok = optimize(a, elems, xyz, os.path.splitext(a.out)[0] + ".out", loose=a.loose, maxiter=a.maxiter)
    write_xyz(a.out, elems, new, f"{a.method} optimised{'' if ok else ' (step cap reached)'}, E {e:.10f}")
    print(f"done: E = {e:.8f} Eh in {(time.time() - t) / 60:.1f} min -> {a.out}", flush=True)


# --------------------------------------------------------------------------------------------- scan
def moving_fragment(elems, xyz, idx):
    n = len(elems)
    nb = [[j for j in range(n) if j != i and np.linalg.norm(xyz[i] - xyz[j])
           < 1.2 * (COV.get(elems[i], 0.8) + COV.get(elems[j], 0.8))] for i in range(n)]
    b, c = idx[1] - 1, idx[2] - 1

    def side(start, block):
        seen, stack = {start}, [start]
        while stack:
            x = stack.pop()
            for k in nb[x]:
                if k not in seen and not (x == start and k == block):
                    seen.add(k)
                    stack.append(k)
        return seen
    sc, sb = side(c, b), side(b, c)
    if b in sc or c in sb:
        raise SystemExit("the central bond is in a ring; it cannot be scanned this way")
    return (sc, b, c) if len(sc) <= len(sb) else (sb, c, b)


def set_dihedral(elems, xyz, idx, value):
    frag, fixed_end, pivot = moving_fragment(elems, xyz, idx)
    delta = math.radians(value - dihedral(xyz, idx))
    axis = (xyz[pivot] - xyz[fixed_end]) / np.linalg.norm(xyz[pivot] - xyz[fixed_end])
    out = xyz.copy()
    for k in frag:
        v = xyz[k] - xyz[pivot]
        out[k] = xyz[pivot] + v * math.cos(delta) + np.cross(axis, v) * math.sin(delta) \
            + axis * np.dot(axis, v) * (1 - math.cos(delta))
    return out


def cmd_scan(a):
    idx = tuple(int(v) for v in a.atoms.split(","))
    elems, xyz0 = read_xyz(a.xyz)
    phi0 = dihedral(xyz0, idx)
    half = int(round(180 / a.step))
    branches = [[phi0 + a.step * k for k in range(0, half + 1)], [phi0 - a.step * k for k in range(1, half)]]
    name = a.out
    os.makedirs(name, exist_ok=True)
    results = []
    for branch in branches:
        xyz = xyz0.copy()
        for tgt in branch:
            val = (tgt + 180.0) % 360.0 - 180.0
            tag = f"{val:+07.1f}".replace("+", "p").replace("-", "m")
            done = os.path.join(name, f"pt_{tag}.xyz")
            if os.path.exists(done):
                _, xyz = read_xyz(done)
                e = float(re.search(r"E (-?\d+\.\d+)", open(done).read().splitlines()[1]).group(1))
                results.append((val, dihedral(xyz, idx), e))
                print(f"{name}: {val:7.1f} done earlier", flush=True)
                continue
            t = time.time()
            e, xyz, ok = optimize(a, elems, set_dihedral(elems, xyz, idx, val), os.path.join(name, f"pt_{tag}.out"),
                                  freeze=idx, loose=True, maxiter=a.maxiter)
            got = dihedral(xyz, idx)
            results.append((val, got, e))
            write_xyz(done, elems, xyz, f"target {val:.1f} actual {got:.2f} E {e:.10f}"
                      + ("" if ok else " (step cap reached)"))
            print(f"{name}: target {val:7.1f} actual {got:7.2f} E {e:.8f} ({(time.time() - t) / 60:.1f} min)"
                  f"{'' if ok else ' [cap]'}", flush=True)
            emin = min(r[2] for r in results)
            with open(name + ".dat", "w") as f:
                f.write("# target_deg actual_deg E_Eh relE_kcal\n")
                for v, g, en in sorted(results):
                    f.write(f"{v:8.1f} {g:9.3f} {en:18.10f} {(en - emin) * 627.5095:9.4f}\n")
    open(name + ".xyz", "w").close()
    for v, g, en in sorted(results):
        tag = f"{v:+07.1f}".replace("+", "p").replace("-", "m")
        e_, x_ = read_xyz(os.path.join(name, f"pt_{tag}.xyz"))
        write_xyz(name + ".xyz", e_, x_, f"dihedral {g:.2f} E {en:.10f}", mode="a")
    print(f"done -> {name}.xyz", flush=True)


# --------------------------------------------------------------------------------------------- water
def norm(v):
    return v / np.linalg.norm(v)


def perp(d):
    p = np.cross(d, [1.0, 0, 0])
    if np.linalg.norm(p) < 0.1:
        p = np.cross(d, [0, 1.0, 0])
    return norm(p)


def rotate(v, axis, ang):
    axis = norm(axis)
    return v * math.cos(ang) + np.cross(axis, v) * math.sin(ang) + axis * np.dot(axis, v) * (1 - math.cos(ang))


def water_acceptor(p, d, r, az):
    hd = p + r * d
    ow = hd + R_OH * d
    return np.array([ow, hd, ow + R_OH * rotate(-d, rotate(perp(d), d, az), A_HOH)])


def water_donor(p, d, r, az):
    ow = p + r * d
    ax = rotate(perp(d), d, az)
    return np.array([ow, ow + R_OH * rotate(d, ax, A_HOH / 2), ow + R_OH * rotate(d, ax, -A_HOH / 2)])


def str_topology(path):
    t = open(path).read()
    names = re.findall(r"^ATOM\s+(\S+)", t, re.M)
    nb = {n: [] for n in names}
    for line in t.splitlines():
        if re.match(r"^(BOND|DOUBLE|TRIPLE)\s", line, re.I):
            f = line.split()[1:]
            for x, y in zip(f[0::2], f[1::2]):
                if x in nb and y in nb:
                    nb[x].append(y)
                    nb[y].append(x)
    return names, nb


def water_sites(names, elems, nb, x):
    X = {n: x[i] for i, n in enumerate(names)}
    el = dict(zip(names, elems))
    out = []
    for o in [n for n in names if el[n] in ("O", "N")]:
        heavy = nb[o]
        if len(heavy) == 1:                    # C=O / C=N: two in-plane lone pairs (60 deg off axis) + axis
            c = heavy[0]
            u = norm(X[o] - X[c])
            other = [n for n in nb[c] if n != o][0]
            m = norm(np.cross(X[o] - X[c], X[other] - X[c]))
            v = norm(np.cross(m, u))
            for tag, s in (("a", 1), ("b", -1)):
                out.append((f"{o}{tag}", o, "acc", norm(0.5 * u + s * math.sin(math.radians(60)) * v)))
            out.append((f"{o}c", o, "acc", u))
        elif len(heavy) >= 2:                  # bisector of the neighbours
            out.append((o, o, "acc", -norm(sum(norm(X[k] - X[o]) for k in heavy))))
    for h in [n for n in names if el[n] == "H" and el[nb[n][0]] in ("O", "N")]:
        out.append((h, h, "don", norm(X[h] - X[nb[h][0]])))
    return out


def clearance(names, elems, nb, x, target, w):
    skip = {target} | set(nb[target])
    return min(np.linalg.norm(w - x[i], axis=1).min() / (1.0 if e == "H" else 1.3)
               for i, (n, e) in enumerate(zip(names, elems)) if n not in skip)


def cmd_water(a):
    names, nb = str_topology(a.str)
    elems, x = read_xyz(a.xyz)
    if len(names) != len(elems):
        raise SystemExit(f"{a.str} has {len(names)} atoms, {a.xyz} has {len(elems)}")
    setup(a, os.path.splitext(a.out)[0] + ".out")
    psi4.set_options({"basis": "6-31g*", "puream": False})
    rgrid = [round(1.5 + 0.1 * i, 2) for i in range(14)]

    def geom(pairs, charge=a.charge, mult=a.mult):
        s = f"{charge} {mult}\n" + "\n".join(f"{e} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for e, p in pairs)
        return psi4.geometry(s + "\nsymmetry c1\nno_com\nno_reorient\n")

    res = json.load(open(a.out)) if os.path.exists(a.out) else {"sites": {}}
    if "e_lig" not in res:
        mol = geom(list(zip(elems, x)))
        res["e_lig"] = psi4.energy("scf", molecule=mol)
        res["dipole_hf"] = list(np.array(psi4.variable("SCF DIPOLE")) * psi4.constants.dipmom_au2debye)
        try:
            psi4.properties("mp2", properties=["dipole"], molecule=mol)
            res["dipole_mp2"] = list(np.array(psi4.variable("MP2 DIPOLE")) * psi4.constants.dipmom_au2debye)
        except Exception as err:  # noqa: BLE001
            print("MP2 dipole failed, the HF dipole will be used:", err, flush=True)
        res["e_wat"] = psi4.energy("scf", molecule=geom(list(zip(["O", "H", "H"],
                                                                   water_donor(np.zeros(3), np.array([0, 0, 1.0]), 0, 0))), 0, 1))
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"monomers done; HF dipole {np.linalg.norm(res['dipole_hf']):.2f} D"
              + (f", MP2 dipole {np.linalg.norm(res['dipole_mp2']):.2f} D" if "dipole_mp2" in res else ""), flush=True)
    for tag, atom, kind, d in water_sites(names, elems, nb, x):
        if tag in res["sites"]:
            continue
        p = x[names.index(atom)]
        build = water_acceptor if kind == "acc" else water_donor
        az = max(np.linspace(0, 2 * math.pi, 24, endpoint=False),
                 key=lambda q: clearance(names, elems, nb, x, atom, build(p, d, 2.0, q)))
        cl = clearance(names, elems, nb, x, atom, build(p, d, 2.0, az))
        if cl < 1.6:
            print(f"{tag}: skipped, the water clashes with the ligand (clearance {cl:.2f})", flush=True)
            res["sites"][tag] = {"skipped": True, "clearance": cl}
        else:
            es = []
            for r in rgrid:
                e = psi4.energy("scf", molecule=geom(list(zip(elems, x)) + list(zip(["O", "H", "H"], build(p, d, r, az)))))
                es.append((e - res["e_lig"] - res["e_wat"]) * 627.5095)
            res["sites"][tag] = {"atom": atom, "kind": kind, "dir": list(d), "az": az, "r": rgrid, "e": es,
                                 "water_at_r": {str(r): build(p, d, r, az).tolist() for r in rgrid}}
            k = int(np.argmin(es))
            print(f"{tag}: E_min {es[k]:.2f} kcal/mol at {rgrid[k]:.1f} A (clearance {cl:.2f})", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print(f"done -> {a.out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("opt", "scan", "water"):
        s = sub.add_parser(name)
        s.add_argument("xyz")
        s.add_argument("-o", "--out", required=True)
        s.add_argument("--method", default="mp2/6-31g*", help="CGenFF target level (default mp2/6-31g*)")
        s.add_argument("--threads", type=int, default=8)
        s.add_argument("--memory", default="16 GB")
        s.add_argument("--charge", type=int, default=0)
        s.add_argument("--mult", type=int, default=1)
        if name == "opt":
            s.add_argument("--loose", action="store_true", help="GAU_LOOSE convergence")
            s.add_argument("--maxiter", type=int, default=None)
        if name == "scan":
            s.add_argument("--atoms", required=True, help="a,b,c,d (1-based)")
            s.add_argument("--step", type=float, default=15.0)
            s.add_argument("--maxiter", type=int, default=40, help="step cap per scan point")
        if name == "water":
            s.add_argument("--str", required=True, help=".str/.rtf with the RESI (atom names and bonds)")
    a = p.parse_args()
    {"opt": cmd_opt, "scan": cmd_scan, "water": cmd_water}[a.cmd](a)


if __name__ == "__main__":
    main()
