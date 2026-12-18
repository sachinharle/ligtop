"""Score the ligand parameters of each route so the best one can be picked.

Checks (all in vacuum, ligand alone)
  1. assignment : how much the force field had to guess (CGenFF penalties, parmchk2 penalties)
  2. charges    : physically wrong signs (positive O/N acceptors, negative polar H), net charge
  3. geometry   : heavy-atom RMSD after MM minimization from a QM-optimized structure (or the input pose)
  4. torsions   : RMSE of MM vs QM relaxed torsion scans (when scans are supplied)
"""
from __future__ import annotations

import copy
import math
import re

import numpy as np
import openmm
from openmm import unit

KCAL = 4.184


def charges_input_order(route):
    nb = [f for f in route["lig_system"].getForces() if isinstance(f, openmm.NonbondedForce)][0]
    q = [nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
         for i in range(nb.getNumParticles())]
    order = route.get("lig_order") or list(range(len(q)))
    return np.array([q[j] for j in order])


def charge_checks(rdmol, q):
    flags = []
    for a in rdmol.GetAtoms():
        i, el, fc = a.GetIdx(), a.GetSymbol(), a.GetFormalCharge()
        name = a.GetProp("_Name") if a.HasProp("_Name") else f"{el}{i + 1}"
        nbrs = [n.GetSymbol() for n in a.GetNeighbors()]
        if el == "O" and fc <= 0 and q[i] > 0:
            flags.append(f"{name} (O) has charge {q[i]:+.3f}: oxygen should be negative")
        elif el == "N" and fc <= 0 and q[i] > 0.15 and "O" not in nbrs:
            flags.append(f"{name} (N) has charge {q[i]:+.3f}: neutral nitrogen is normally negative")
        elif el == "H" and nbrs and nbrs[0] in ("O", "N", "S") and q[i] < 0:
            flags.append(f"{name} (polar H) has charge {q[i]:+.3f}: should be positive")
        elif abs(q[i]) > 1.5:
            flags.append(f"{name} has |charge| {abs(q[i]):.2f} > 1.5")
    net = float(q.sum())
    fc = sum(a.GetFormalCharge() for a in rdmol.GetAtoms())
    if abs(net - fc) > 1e-3:
        flags.append(f"net charge {net:+.4f} differs from formal charge {fc:+d}")
    return flags


def _context(system):
    integ = openmm.VerletIntegrator(1.0 * unit.femtosecond)
    plat = openmm.Platform.getPlatformByName("Reference")
    return openmm.Context(system, integ, plat)


def _to_sys(x, order):
    out = np.zeros_like(x)
    for i, j in enumerate(order):
        out[j] = x[i]
    return out


def _from_sys(x, order):
    return np.array([x[j] for j in order])


def kabsch_rmsd(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    return math.sqrt(max((a ** 2).sum() + (b ** 2).sum() - 2 * s.sum(), 0) / len(a))


def minimize(system, x_ang, order, extra_force=None):
    sys2 = copy.deepcopy(system)
    if extra_force is not None:
        extra_force.setForceGroup(31)
        sys2.addForce(extra_force)
    ctx = _context(sys2)
    ctx.setPositions(_to_sys(x_ang, order) * 0.1)
    openmm.LocalEnergyMinimizer.minimize(ctx, 0.1, 0)
    st = ctx.getState(getPositions=True, getEnergy=True, groups=set(range(31)))
    e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) / KCAL
    x = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    return e, _from_sys(x, order)


def geometry_check(route, rdmol, ref_xyz):
    order = route.get("lig_order") or list(range(rdmol.GetNumAtoms()))
    _, x = minimize(route["lig_system"], ref_xyz, order)
    heavy = [a.GetIdx() for a in rdmol.GetAtoms() if a.GetAtomicNum() > 1]
    return kabsch_rmsd(x[heavy], ref_xyz[heavy])


def read_scan(path):
    """Multi-frame XYZ; comment line must contain 'E <hartree>'. Returns list of (xyz, E_kcal)."""
    frames, lines = [], open(path).read().splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i])
        m = re.search(r"\bE\s*=?\s*(-?\d+\.\d+)", lines[i + 1])
        if not m:
            raise SystemExit(f"{path}: frame comment needs 'E <energy in hartree>'")
        xyz = np.array([[float(v) for v in l.split()[1:4]] for l in lines[i + 2:i + 2 + n]])
        frames.append((xyz, float(m.group(1)) * 627.5095))
        i += 2 + n
    return frames


def dihedral(x, idx):
    p0, p1, p2, p3 = (x[i] for i in idx)
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w))


def scan_check(route, rdmol, scan_path, idx1, emax=15.0):
    """Relaxed MM scan on the QM geometries (scanned dihedral restrained). Returns RMSE kcal/mol and profile."""
    order = route.get("lig_order") or list(range(rdmol.GetNumAtoms()))
    idx = [i - 1 for i in idx1]
    sys_idx = [order[i] for i in idx]
    frames = read_scan(scan_path)
    qm = np.array([e for _, e in frames])
    mm, ang = [], []
    for xyz, _ in frames:
        phi = dihedral(xyz, idx)
        f = openmm.CustomTorsionForce("0.5*k*d^2; d=min(dt, 2*pi-dt); dt=abs(theta-t0); pi=3.141592653589793")
        f.addGlobalParameter("k", 10000.0)
        f.addPerTorsionParameter("t0")
        f.addTorsion(*sys_idx, [phi])
        e, _ = minimize(route["lig_system"], xyz, order, extra_force=f)
        mm.append(e)
        ang.append(math.degrees(phi))
    mm = np.array(mm)
    k = int(np.argmin(qm))
    qrel, mrel = qm - qm[k], mm - mm[k]
    use = qrel < emax
    rmse = float(np.sqrt(np.mean((qrel[use] - mrel[use]) ** 2)))
    s = np.argsort(ang)
    return dict(file=scan_path, atoms=idx1, rmse=rmse, n=int(use.sum()),
                angle=list(np.array(ang)[s]), qm=list(qrel[s]), mm=list(mrel[s]))


def score_ligand(r):
    """Lower is better. Weights favour direct QM evidence when it exists."""
    parts = {}
    a = r.get("assign") or {}
    if a.get("scheme") == "cgenff":
        pp, cp = a["max_penalty"], a["max_charge_penalty"]
        parts["assignment"] = (6 if pp > 50 else 2 if pp > 10 else 0) + (6 if cp > 50 else 2 if cp > 10 else 0)
    elif a.get("scheme") == "parmchk2":
        parts["assignment"] = 3 * len(a.get("missing", [])) + (2 if a["max_penalty"] > 10 else 0)
    else:
        parts["assignment"] = 0
    parts["charges"] = 10 * len(r.get("charge_flags", []))
    if r.get("geom_rmsd") is not None:
        parts["geometry"] = round(10 * r["geom_rmsd"], 2)
    scans = r.get("scans") or []
    if scans:
        parts["torsions"] = round(5 * float(np.mean([x["rmse"] for x in scans])), 2)
    return round(sum(parts.values()), 2), parts


def score_route(route):
    """Sum of the ligand scores; parts are summed too."""
    total, parts = 0.0, {}
    for lg in route["ligands"]:
        s, p = score_ligand(lg)
        lg["score"], lg["score_parts"] = s, p
        total += s
        for k, v in p.items():
            parts[k] = round(parts.get(k, 0) + v, 2)
    return round(total, 2), parts
