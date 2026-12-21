"""Fit CGenFF dihedral terms to QM relaxed torsion scans.

For each scan, the dihedral types across its central bond that the .str defines (analogy parameters,
optionally only those with penalty >= min_penalty) are refit; main-file parameters are left alone unless
types are given explicitly. Each iteration:
  1. MM relaxed scan on the QM geometries (scanned dihedral restrained, all else free), current parameters;
  2. target = E_QM - (E_MM without the fitted torsions), as a function of the fitted dihedrals;
  3. linear least squares for signed K_n cos(n phi), ridge-regularised toward the starting values;
until the parameters stop changing.
"""
from __future__ import annotations

import copy
import math
import os

import numpy as np

from .. import quality
from .core import str_dihedrals, str_fitted, str_penalties, tname


def auto_types(lig, idx1, min_penalty=0.0):
    """Dihedral types across the central bond of idx1 (1-based input atoms) that the .str defines: analogy
    terms with penalty >= min_penalty, and terms an earlier fit wrote (so a fit can be repeated)."""
    pen, fitted, defined = str_penalties(lig.text), str_fitted(lig.text), str_dihedrals(lig.text)
    b, c = idx1[1] - 1, idx1[2] - 1
    inst = lig.dihedral_instances()
    ks = [k for k, qs in inst.items() if k in defined and any({q[1], q[2]} == {b, c} for q in qs)]
    return [k for k in ks if k in fitted or pen.get(k, 0.0) >= min_penalty]


def fit_torsions(lig, scans, types=None, ns=(1, 2, 3, 4), ridge=0.3, max_iter=12, tol=0.01,
                 min_penalty=0.0, log=print):
    """scans: [(xyz_path, (a,b,c,d) 1-based)]; types: optional [[key, ...] per scan].
    Returns (coefs {key: {n: signed K}}, report [(path, rmse_before, rmse_after, angles, qm, mm)])."""
    types = types or [auto_types(lig, idx, min_penalty) for _, idx in scans]
    for (path, idx), ts in zip(scans, types):
        if not ts:
            raise SystemExit(f"{os.path.basename(path)}: no .str dihedral types across the scanned bond")
        log(f"  {os.path.basename(path)}: refitting " + ", ".join(tname(k) for k in ts))
    all_keys = sorted({k for ts in types for k in ts})
    inst = lig.dihedral_instances()
    build = lig.builder(all_keys)
    coefs = lig.current_coefs(all_keys)
    for k in all_keys:
        for n in ns:
            coefs[k].setdefault(n, 0.0)
    orig = copy.deepcopy(coefs)
    frames = {p: quality.read_scan(p) for p, _ in scans}

    def tors_e(cf, x, keys):
        return sum(abs(a) + a * math.cos(n * quality.dihedral(x, q))
                   for k in keys for q in inst[k] for n, a in cf[k].items())

    def mm_scan(cf, path, idx1):
        s = build(cf)
        idx = [i - 1 for i in idx1]
        out = []
        for xyz, eq in frames[path]:
            e, x = lig.minimize(s, xyz, lig.restrain([idx], xyz))
            out.append((eq, e, x))
        return out

    def rmse(res):
        q = np.array([a for a, _, _ in res])
        m = np.array([b for _, b, _ in res])
        k = int(np.argmin(q))
        return float(np.sqrt(np.mean(((q - q[k]) - (m - m[k])) ** 2)))

    before = {}
    for it in range(max_iter):
        new = copy.deepcopy(coefs)
        msg = []
        for (path, idx1), keys in zip(scans, types):
            res = mm_scan(coefs, path, idx1)
            before.setdefault(path, rmse(res))
            msg.append(f"{os.path.basename(path)} RMSE {rmse(res):.2f}")
            q = np.array([a for a, _, _ in res])
            y = (q - q.min()) - np.array([e - tors_e(coefs, x, keys) for _, e, x in res])
            cols, cn = [np.ones(len(res))], [None]
            for k in keys:
                for n in sorted(coefs[k]):
                    cols.append(np.array([sum(math.cos(n * quality.dihedral(x, qd)) for qd in inst[k])
                                          for _, _, x in res]))
                    cn.append((k, n))
            A = np.array(cols).T
            prior = np.array([0.0] + [orig[k][n] for k, n in cn[1:]])
            R = np.diag([0.0] + [ridge] * (len(cn) - 1))
            sol = np.linalg.solve(A.T @ A + len(res) * R.T @ R / 10, A.T @ y + len(res) * R.T @ R @ prior / 10)
            for (k, n), v in zip(cn[1:], sol[1:]):
                new[k][n] = float(v)
        delta = max(abs(new[k][n] - coefs[k][n]) for k in coefs for n in coefs[k])
        log(f"  iter {it}: " + "; ".join(msg) + f"; max change {delta:.3f}")
        coefs = new
        if delta < tol:
            break

    report = []
    for path, idx1 in scans:
        res = mm_scan(coefs, path, idx1)
        q = np.array([a for a, _, _ in res])
        m = np.array([b for _, b, _ in res])
        k = int(np.argmin(q))
        ang = [math.degrees(quality.dihedral(x, [i - 1 for i in idx1])) for _, _, x in res]
        s = np.argsort(ang)
        report.append((path, before[path], rmse(res), list(np.array(ang)[s]), list((q - q[k])[s]),
                       list((m - m[k])[s])))
        log(f"  {os.path.basename(path)}: RMSE {before[path]:.2f} -> {rmse(res):.2f} kcal/mol")
    return coefs, report
