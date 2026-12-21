"""Fit CGenFF partial charges to QM water interactions and the QM dipole (CGenFF protocol).

Targets (Vanommeslaeghe et al. 2010): MM interaction energy = 1.16 x HF/6-31G*, MM distance = QM - 0.2 A
(neutral polar compounds), MM dipole 1.2-1.5 x the MP2/6-31G* dipole with a similar direction.
Only charge groups that have usable water data are fitted, each keeping its total charge; everything else
keeps its .str value. A restraint keeps charges near their starting values.
Input water data: the JSON written by qm/psi4_qm.py water.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.optimize import minimize

from .core import str_atoms, str_bonds

COUL = 332.0636
TIP3P = [(-0.834, 0.1521, 1.7682), (0.417, 0.046, 0.2245), (0.417, 0.046, 0.2245)]   # CHARMM TIP3P q, eps, Rmin/2


def parabola_min(xs, ys):
    xs, ys = np.asarray(xs), np.asarray(ys)
    k = min(max(int(np.argmin(ys)), 1), len(xs) - 2)
    a, b, c = np.polyfit(xs[k - 1:k + 2], ys[k - 1:k + 2], 2)
    if a <= 0:
        return xs[int(np.argmin(ys))], float(min(ys))
    x0 = -b / (2 * a)
    return float(x0), float(a * x0 * x0 + b * x0 + c)


def auto_groups(text, site_atoms):
    """Charge groups around the water sites: the polar atom, its heavy neighbours bonded only through it
    (e.g. the carbonyl C) and its hydrogens. Overlapping groups are merged."""
    nb = str_bonds(text)
    groups = []
    for a in site_atoms:
        if a.startswith("H"):
            a = nb[a][0]
        g = {a} | {h for h in nb[a] if h.startswith("H")}
        heavy = [x for x in nb[a] if not x.startswith("H")]
        if len(heavy) == 1:
            g.add(heavy[0])
        for G in groups:
            if G & g:
                G |= g
                break
        else:
            groups.append(g)
    return [tuple(sorted(G, key=lambda n: (n.startswith("H"), n))) for G in groups]


def fit_charges(text, params, xyz, water_json, groups=None, drop=(), e_scale=1.16, r_shift=0.2,
                w_e=0.3, w_r=0.1, w_q=0.10, dipole_band=(1.2, 1.5), dipole_angle=15.0, steric_cut=0.4,
                log=print):
    """Returns (new charges {name: q}, report lines)."""
    atoms = str_atoms(text)
    names = [a[0] for a in atoms]
    types = {a[0]: a[1] for a in atoms}
    q0 = np.array([a[2] for a in atoms])
    eps = np.array([abs(params.atom_types[types[n]].epsilon) for n in names])
    rmh = np.array([params.atom_types[types[n]].rmin for n in names])
    qm = json.load(open(water_json))
    rr = np.arange(1.3, 3.6, 0.01)

    def profile(qv, s):
        out = []
        for r in rr:
            w = s["w0"] + (r - s["r0"]) * s["d"]
            e = 0.0
            for (qw, ew, rw), p in zip(TIP3P, w):
                dist = np.linalg.norm(xyz - p, axis=1)
                rm = rmh + rw
                e += np.sum(COUL * qv * qw / dist) + np.sum(np.sqrt(eps * ew) * ((rm / dist) ** 12 - 2 * (rm / dist) ** 6))
            out.append(e)
        return parabola_min(rr, out)

    sites = []
    for tag, s in qm["sites"].items():
        if s.get("skipped"):
            log(f"  site {tag}: skipped in QM (water clashes with the ligand)")
            continue
        if int(np.argmin(s["e"])) in (0, len(s["e"]) - 1) or min(s["e"]) > -1.0:
            log(f"  site {tag}: no H-bond minimum in QM (E_min {min(s['e']):.2f} kcal/mol), not used")
            continue
        if tag in drop:
            log(f"  site {tag}: dropped (--drop)")
            continue
        rq, eq = parabola_min(s["r"], s["e"])
        r0 = 2.0 if "2.0" in s["water_at_r"] else float(next(iter(s["water_at_r"])))
        site = dict(tag=tag, atom=s["atom"], d=np.array(s["dir"]), w0=np.array(s["water_at_r"][str(r0)]), r0=r0,
                    rq=rq, eq=eq, et=e_scale * eq, rt=rq - r_shift)
        rm, _ = profile(q0, site)
        if abs(rm - site["rt"]) > steric_cut and rm > site["rt"]:
            log(f"  site {tag}: MM minimum {rm:.2f} A vs target {site['rt']:.2f} A with the starting charges; "
                f"set by steric contact, not used")
            continue
        sites.append(site)
    if not sites:
        raise SystemExit("no usable water sites")
    groups = groups or auto_groups(text, sorted({s["atom"] for s in sites}))
    log("  charge groups: " + "; ".join(",".join(g) for g in groups))
    free = [n for g in groups for n in g[:-1]]
    dip_qm = np.array(qm.get("dipole_mp2") or qm["dipole_hf"])
    lab = "MP2" if qm.get("dipole_mp2") else "HF"

    def qvec(f):
        v = q0.copy()
        fd = dict(zip(free, f))
        for g in groups:
            tot = sum(q0[names.index(n)] for n in g)
            for n in g[:-1]:
                v[names.index(n)] = fd[n]
            v[names.index(g[-1])] = tot - sum(fd[n] for n in g[:-1])
        return v

    def dipole(v):
        return (v[:, None] * (xyz - xyz.mean(0))).sum(0) * 4.80320

    def dip_stats(v):
        d = dipole(v)
        c = np.dot(d, dip_qm) / np.linalg.norm(d) / np.linalg.norm(dip_qm)
        return np.linalg.norm(d) / np.linalg.norm(dip_qm), math.degrees(math.acos(min(1.0, c))), np.linalg.norm(d)

    def cost(f):
        v = qvec(f)
        c = 0.0
        for s in sites:
            rm, em = profile(v, s)
            c += ((em - s["et"]) / w_e) ** 2 + ((rm - s["rt"]) / w_r) ** 2
        ratio, ang, _ = dip_stats(v)
        c += (max(0.0, dipole_band[0] - ratio, ratio - dipole_band[1]) / 0.05) ** 2
        c += (max(0.0, ang - dipole_angle) / 10.0) ** 2
        idx = [names.index(n) for g in groups for n in g]
        c += (((v[idx] - q0[idx]) / w_q) ** 2).sum()
        return c

    def show(v, tag):
        lines = [f"  --- {tag}"]
        for s in sites:
            rm, em = profile(v, s)
            lines.append(f"  {s['tag']:5s} QM {s['eq']:6.2f} kcal/mol at {s['rq']:.2f} A | target {s['et']:6.2f} at "
                         f"{s['rt']:.2f} | MM {em:6.2f} at {rm:.2f}")
        ratio, ang, mag = dip_stats(v)
        lines.append(f"  dipole MM {mag:.2f} D vs {lab} {np.linalg.norm(dip_qm):.2f} D: ratio {ratio:.2f}, "
                     f"angle {ang:.0f} deg")
        for l in lines:
            log(l)
        return lines

    rep = show(q0, "starting charges")
    f0 = np.array([q0[names.index(n)] for n in free])
    r = minimize(cost, f0, method="Powell", options={"maxfev": 20000, "xtol": 1e-4, "ftol": 1e-6})
    r = minimize(cost, r.x, method="BFGS", options={"eps": 1e-4, "gtol": 1e-3})
    v = np.round(qvec(r.x), 3)
    for g in groups:      # keep each group sum exact after rounding
        i = names.index(g[-1])
        v[i] = round(v[i] + sum(q0[names.index(n)] for n in g) - sum(v[names.index(n)] for n in g), 3)
    rep += show(v, "fitted")
    new = {}
    for g in groups:
        for n in g:
            i = names.index(n)
            log(f"  {n:5s} {types[n]:7s} {q0[i]:+.3f} -> {v[i]:+.3f}")
            new[n] = float(v[i])
    return new, rep
