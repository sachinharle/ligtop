"""Fit CGenFF ring terms to QM ring conformers, and search MM ring conformers.

Fitted: chosen angle equilibria (theta0, K kept) and the penalised dihedral types inside rings (signed
K_n, ridge toward the starting values). Targets, for every QM conformer:
  * the MM minimisation started from the QM geometry stays there (heavy-atom deviation, geo_scale);
  * MM energy differences between the QM minima match QM (e_scale);
  * a "relaxes into" target: a start geometry that QM relaxes into another conformer must also relax
    into it in MM (geometry; with TARGET+E also its energy, so a too-stable MM basin is penalised).
The objective is not smooth (a conformer can fall into another minimum), so Powell is used.
"""
from __future__ import annotations

import math

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize as sp_minimize

from .. import ffbuild, quality
from .core import HARTREE, key, str_fitted, str_penalties, tname


def auto_ring_types(lig, min_penalty=10.0):
    """Dihedral types whose central bond is inside a ring and that the .str defines with penalty >= min, plus
    types an earlier ring fit wrote (so the fit can be repeated)."""
    pen = str_penalties(lig.text)
    fitted = {k for k, note in str_fitted(lig.text).items() if "ring" in note}
    rings = [set(r) for r in lig.rdmol.GetRingInfo().AtomRings()]
    out = []
    for k, qs in lig.dihedral_instances().items():
        if (k in fitted or pen.get(k, 0.0) >= min_penalty) and any(any({q[1], q[2]} <= r for r in rings) for q in qs):
            out.append(k)
    return sorted(out)


def suspicious_angles(lig, ref_xyz, min_dev=15.0):
    """Angle types whose CGenFF theta0 differs from the QM angle by more than min_dev degrees (angles an earlier
    fit wrote are left out)."""
    done = set(str_fitted(lig.text, "ANGLES", 3))
    out = {}
    for a in lig.st.angles:
        q = [lig.inv[x.idx] for x in (a.atom1, a.atom2, a.atom3)]
        v1, v2 = ref_xyz[q[0]] - ref_xyz[q[1]], ref_xyz[q[2]] - ref_xyz[q[1]]
        th = math.degrees(math.acos(np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2)))
        if abs(th - a.type.theteq) > min_dev:
            k = key(x.type for x in (a.atom1, a.atom2, a.atom3))
            if k in done:
                continue
            out.setdefault(k, []).append((tuple(lig.names[i] for i in q), a.type.theteq, th))
    return out


def fit_rings(lig, targets, dihedral_keys, angles=None, ns=(1, 2, 3, 6), starts=(110.0, 100.0),
              angle_prior=(111.0, 4.0), geo_scale=0.2, e_scale=0.5, ridge_scale=1.0, maxfev=4000, log=print):
    """targets: [dict(name, start=xyz, target=xyz, energy=hartree or None)]; the first with an energy is the
    reference. angles: {angle key: K} to refit theta0 of. Returns (coefs, {angle key: (K, theta0)}, summary)."""
    angles = angles or {}
    akeys = list(angles)
    build = lig.builder(dihedral_keys, akeys)
    coefs0 = lig.current_coefs(dihedral_keys)
    keys = [(k, n) for k in dihedral_keys for n in sorted(set(ns) | set(coefs0[k]))]
    a0 = np.array([coefs0[k].get(n, 0.0) for k, n in keys])
    na = len(akeys)
    ie = [i for i, t in enumerate(targets) if t.get("energy") is not None]
    if not ie:
        raise SystemExit("at least one target needs a QM energy")
    ref = ie[0]
    de_qm = np.array([(targets[i]["energy"] - targets[ref]["energy"]) * HARTREE for i in ie[1:]])

    def unpack(u):
        th = {k: 110.0 + 10.0 * u[i] for i, k in enumerate(akeys)}
        cf = {}
        for (k, n), v in zip(keys, a0 + u[na:]):
            cf.setdefault(k, {})[n] = float(v)
        return th, cf

    def evaluate(u):
        th, cf = unpack(u)
        s = build(cf, {k: (angles[k], th[k]) for k in akeys})
        res, es, rms = [], [], []
        for t in targets:
            e, x = lig.minimize(s, t["start"])
            a_ = x[lig.heavy] - x[lig.heavy].mean(0)
            b_ = t["target"][lig.heavy] - t["target"][lig.heavy].mean(0)
            uu, _, vt = np.linalg.svd(a_.T @ b_)
            d = np.sign(np.linalg.det(uu @ vt))
            diff = a_ @ (uu @ np.diag([1, 1, d]) @ vt) - b_
            res.append(diff.ravel() / geo_scale)
            rms.append(float(np.sqrt((diff ** 2).sum(1).mean())))
            es.append(e)
        de_mm = np.array([es[i] for i in ie[1:]]) - es[ref]
        res.append((de_mm - de_qm) / e_scale)
        return res, rms, de_mm

    def fun(u):
        res, _, _ = evaluate(u)
        th, _ = unpack(u)
        extra = [(u[na:]) / ridge_scale] + [np.array([(th[k] - angle_prior[0]) / angle_prior[1] for k in akeys])]
        return np.concatenate(res + extra)

    def show(tag, u):
        _, rms, dm = evaluate(u)
        log(f"  {tag}: RMSD " + " ".join(f"{t['name']} {r:.2f}" for t, r in zip(targets, rms)) +
            " | dE MM " + " ".join(f"{v:+.2f}" for v in dm) + " QM " + " ".join(f"{v:+.2f}" for v in de_qm))
        return rms, dm

    th_start = {k: lig_angle(lig, k) for k in akeys}
    u_cur = np.concatenate([[(th_start[k] - 110) / 10 for k in akeys], np.zeros(len(keys))])
    before = show("start", u_cur)
    lo = np.concatenate([[(85.0 - 110) / 10] * na, -np.full(len(keys), 4.0)])
    hi = np.concatenate([[(125.0 - 110) / 10] * na, np.full(len(keys), 4.0)])
    best = None
    for st in (starts if na else [None]):
        u0 = np.concatenate([[(st - 110) / 10] * na if na else [], np.zeros(len(keys))])
        r = sp_minimize(lambda u: float((fun(u) ** 2).sum()), u0, method="Powell", bounds=list(zip(lo, hi)),
                        options={"maxfev": maxfev, "xtol": 1e-3, "ftol": 1e-4})
        th, _ = unpack(r.x)
        show(f"fit from theta0 {st}" if st else "fit", r.x)
        if best is None or r.fun < best.fun:
            best = r
    th, cf = unpack(best.x)
    # round as written to the .str, and report on the rounded values (rounding can move a marginal minimum)
    cf = {k: {n: round(v, 4) for n, v in c.items()} for k, c in cf.items()}
    th = {k: round(v, 2) for k, v in th.items()}
    u_round = np.concatenate([[(th[k] - 110) / 10 for k in akeys], [cf[k][n] - a for (k, n), a in zip(keys, a0)]])
    after = show("written (rounded)", u_round)
    for k in akeys:
        log(f"  angle {tname(k)}: theta0 {th_start[k]:.2f} -> {th[k]:.2f} (K {angles[k]})")
    for (k, n), v0 in zip(keys, a0):
        if abs(cf[k][n]) > 0.005 or abs(v0) > 0.005:
            log(f"  {tname(k):30s} n={n}  {v0:+.3f} -> {cf[k][n]:+.3f}")
    return cf, {k: (angles[k], th[k]) for k in akeys}, dict(before=before, after=after)


def lig_angle(lig, k):
    for a in lig.st.angles:
        if key(x.type for x in (a.atom1, a.atom2, a.atom3)) == key(k):
            return a.type.theteq
    raise SystemExit(f"angle type {tname(k)} not in the ligand")


# ------------------------------------------------------------------------------------- conformer search
def ring_signature(x, rdmol):
    out = []
    for r in rdmol.GetRingInfo().AtomRings():
        n = len(r)
        out += [math.degrees(quality.dihedral(x, [r[(t + u) % n] for u in range(4)])) for t in range(n)]
    return np.array(out)


def _sig_dist(a, b):
    return float(np.sqrt(np.mean(((a - b + 180) % 360 - 180) ** 2)))


def conf_search(system, order, rdmol, refs, ref_energy_from=None, n_conf=200, seed=7, same=10.0, known=12.0):
    """ETKDG conformers -> MM minima -> unique ring shapes (ring-dihedral RMS < same deg).
    refs: {name: xyz} QM shapes to label minima with (within `known` deg). Energies are relative to the MM
    minimum started from refs[ref_energy_from] (default: the first ref).
    Returns [dict(e, label, dist, x, sig, count)] sorted by energy."""
    mol = Chem.Mol(rdmol)
    cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, randomSeed=seed)
    rsig = {k: ring_signature(v, mol) for k, v in refs.items()}
    name0 = ref_energy_from or next(iter(refs))
    e0, _ = quality.minimize(system, refs[name0], order)
    found = []
    for c in cids:
        e, x = quality.minimize(system, mol.GetConformer(c).GetPositions(), order)
        found.append((e - e0, x, ring_signature(x, mol)))
    clusters = []
    for e, x, s in sorted(found, key=lambda t: t[0]):
        for c in clusters:
            if _sig_dist(s, c["sig"]) < same:
                c["count"] += 1
                break
        else:
            d = {k: _sig_dist(s, v) for k, v in rsig.items()}
            lab = min(d, key=d.get) if d and min(d.values()) < known else None
            clusters.append(dict(e=e, label=lab, dist=min(d.values()) if d else None, x=x, sig=s, count=1))
    return clusters


def openff_system(lig, ff="openff-2.3.0.offxml"):
    """OpenFF (AM1-BCC) system of the same ligand, input atom order, for comparison."""
    from openff.toolkit import ForceField
    mol = ffbuild.offmol_from_rdkit(lig.rdmol, lig.names)
    ffbuild.assign_am1bcc(mol, lambda *a: None)
    return ForceField(ff).create_openmm_system(mol.to_topology(), charge_from_molecules=[mol])
