"""Shared pieces for fitting CGenFF ligand parameters to QM data.

* .str/.rtf text helpers: read atoms, bonds, penalties and dihedral terms; write new dihedral, angle and
  charge lines (marked with a comment) and refresh the RESI header penalties.
* Ligand: the CGenFF ligand from a CHARMM-GUI folder (+ override .str) as an OpenMM system, in input
  (SDF) atom order, with a builder that swaps chosen dihedral types / angle types for new values.
"""
from __future__ import annotations

import copy
import math
import os
import re

import numpy as np
import openmm
from openmm import app

from .. import ffbuild, inputs, quality

KCAL = 4.184
HARTREE = 627.5095


def key(t):
    """Order-independent key for a dihedral/angle type tuple."""
    t = tuple(t)
    return min(t, t[::-1])


def tname(t):
    return "-".join(t)


# ----------------------------------------------------------------------------------------------- .str text
def str_atoms(text):
    """[(name, type, charge, penalty or None)] in RESI order."""
    out = []
    for m in re.finditer(r"^ATOM\s+(\S+)\s+(\S+)\s+([-\d.]+)(?:\s*!\s*([\d.]+))?", text, re.M):
        out.append((m.group(1), m.group(2), float(m.group(3)), float(m.group(4)) if m.group(4) else None))
    return out


def str_bonds(text):
    names = [a[0] for a in str_atoms(text)]
    nb = {n: [] for n in names}
    for line in text.splitlines():
        if re.match(r"^(BOND|DOUBLE|TRIPLE)\s", line, re.I):
            f = line.split()[1:]
            for a, b in zip(f[0::2], f[1::2]):
                if a in nb and b in nb:
                    nb[a].append(b)
                    nb[b].append(a)
    return nb


def _section(text, name):
    """Line range [i, j) of a parameter section (BONDS, ANGLES, DIHEDRALS, IMPROPERS...)."""
    lines = text.splitlines()
    heads = [i for i, l in enumerate(lines) if re.match(r"^(BONDS|ANGLES|DIHEDRALS|IMPROPERS|NONBONDED|CMAP|"
                                                         r"NBFIX|HBOND|END)\b", l.strip())]
    for i in heads:
        if lines[i].strip().startswith(name):
            j = min([h for h in heads if h > i] or [len(lines)])
            return lines, i, j
    return lines, None, None


def _param_fields(line, n):
    f = line.split("!")[0].split()
    if len(f) < n + 2 or not all(re.match(r"^[A-Z][A-Z0-9]*$", x) for x in f[:n]):
        return None
    try:
        vals = [float(v) for v in f[n:]]
    except ValueError:
        return None
    return tuple(f[:n]), vals


def str_dihedrals(text):
    """{key: {n: signed K}} for every dihedral term in the .str (signed: +K for delta 0, -K for delta 180)."""
    lines, i, j = _section(text, "DIHEDRALS")
    out = {}
    if i is None:
        return out
    for line in lines[i + 1:j]:
        p = _param_fields(line, 4)
        if p:
            t, (k, n, d) = p[0], p[1][:3]
            c = out.setdefault(key(t), {})
            c[int(n)] = c.get(int(n), 0.0) + (k if abs(d) < 1 else -k)
    return out


def str_penalties(text, section="DIHEDRALS", n=4):
    """{key: penalty} from the 'penalty=' comments of a parameter section."""
    lines, i, j = _section(text, section)
    out = {}
    if i is None:
        return out
    for line in lines[i + 1:j]:
        p = _param_fields(line, n)
        m = re.search(r"penalty=\s*([\d.]+)", line)
        if p and m:
            out[key(p[0])] = max(out.get(key(p[0]), 0.0), float(m.group(1)))
    return out


def str_fitted(text, section="DIHEDRALS", n=4, tag="fitted"):
    """Keys whose lines in a section carry a 'fitted ...' note (written by an earlier fit)."""
    lines, i, j = _section(text, section)
    out = {}
    if i is None:
        return out
    for line in lines[i + 1:j]:
        p = _param_fields(line, n)
        if p and "!" in line and tag in line.split("!", 1)[1]:
            out[key(p[0])] = line.split("!", 1)[1].strip()
    return out


def set_dihedrals(text, coefs, note, min_k=0.005):
    """Replace the dihedral lines of the types in coefs {key: {n: signed K}}; types not yet in the .str
    (main-file parameters) are added at the end of the DIHEDRALS section."""
    lines, i, j = _section(text, "DIHEDRALS")
    if i is None:
        raise SystemExit("the .str has no DIHEDRALS section")
    body, written = [], set()
    for line in lines[i + 1:j]:
        p = _param_fields(line, 4)
        if p and key(p[0]) in coefs:
            k = key(p[0])
            if k not in written:
                body += _dihe_lines(p[0], coefs[k], note, min_k)
                written.add(k)
            continue
        body.append(line)
    while body and not body[-1].strip():
        body.pop()
    for k, c in coefs.items():
        if k not in written:
            body += _dihe_lines(k, c, note, min_k)
    return "\n".join(lines[:i + 1] + body + [""] + lines[j:]) + "\n"


def _dihe_lines(t, c, note, min_k):
    out = []
    for n in sorted(c):
        a = c[n]
        if abs(a) >= min_k:
            out.append(f"{t[0]:<6s} {t[1]:<6s} {t[2]:<6s} {t[3]:<6s} {abs(a):10.4f}  {n}   "
                       f"{0.0 if a > 0 else 180.0:6.2f} ! {note}")
    return out


def set_angle(text, t, k, theta0, note):
    """Replace or add an ANGLES line for type t (3 types)."""
    lines, i, j = _section(text, "ANGLES")
    new = f"{t[0]:<6s} {t[1]:<6s} {t[2]:<6s} {k:8.2f} {theta0:9.2f} ! {note}"
    if i is None:
        lines, i, j = _section(text, "DIHEDRALS")
        return "\n".join(lines[:i] + ["ANGLES", new, ""] + lines[i:]) + "\n"
    body = [l for l in lines[i + 1:j] if not ((p := _param_fields(l, 3)) and key(p[0]) == key(t))]
    while body and not body[-1].strip():
        body.pop()
    return "\n".join(lines[:i + 1] + body + [new, ""] + lines[j:]) + "\n"


def str_angle(text, t, params=None):
    """(K, theta0) for angle type t from the .str, else from a ParmEd parameter set."""
    lines, i, j = _section(text, "ANGLES")
    if i is not None:
        for l in lines[i + 1:j]:
            p = _param_fields(l, 3)
            if p and key(p[0]) == key(t):
                return p[1][0], p[1][1]
    if params is not None:
        a = params.angle_types.get(tuple(t)) or params.angle_types.get(tuple(t[::-1]))
        if a is not None:
            return a.k, a.theteq
    raise SystemExit(f"no parameters for angle {tname(t)}")


def set_charges(text, charges, note):
    """New charges {atom name: q}; the penalty column becomes 0 for changed atoms."""
    out = []
    for line in text.splitlines():
        m = re.match(r"^ATOM\s+(\S+)\s+(\S+)\s+([-\d.]+)", line)
        if m and m.group(1) in charges:
            n, t, old = m.group(1), m.group(2), float(m.group(3))
            line = f"ATOM {n:<6s} {t:<6s} {charges[n]:7.3f} !    0.000  {note} (was {old:.3f})"
        out.append(line)
    return "\n".join(out) + "\n"


def refresh_header(text, note):
    """RESI header: param penalty = worst analogy term left, charge penalty = worst atom left, plus a note."""
    left = [float(p) for p in re.findall(r"from .*penalty=\s*([\d.]+)", text)]
    chg = [a[3] for a in str_atoms(text) if a[3] is not None]
    m = re.search(r"^(RESI\s+\S+\s+[-\d.]+).*$", text, re.M)
    if not m:
        return text
    head = (f"{m.group(1)} ! param penalty= {max(left) if left else 0.0:7.3f} ; "
            f"charge penalty= {max(chg) if chg else 0.0:7.3f}")
    old = re.search(r"\(fitted: ([^)]*)\)", m.group(0))
    parts = [p.strip() for p in old.group(1).split(",")] if old else []
    if note not in parts:
        parts.append(note)
    return text[:m.start()] + head + f" (fitted: {', '.join(parts)})" + text[m.end():]


# ----------------------------------------------------------------------------------------------- geometry
def read_xyz(path, energy=True):
    """Elements, coordinates and (if present) the energy in hartree from the comment ('E <value>' or
    'E(...) = <value>')."""
    lines = open(path).read().splitlines()
    n = int(lines[0])
    rows = [l.split() for l in lines[2:2 + n]]
    x = np.array([[float(v) for v in r[1:4]] for r in rows])
    m = re.search(r"\bE\b[^-\d]*(-?\d+\.\d+)", lines[1])
    return [r[0] for r in rows], x, (float(m.group(1)) if m else None)


def write_xyz(path, elems, x, comment=""):
    with open(path, "w") as f:
        f.write(f"{len(elems)}\n{comment}\n")
        for e, p in zip(elems, x):
            f.write(f"{e:2s} {p[0]:14.8f} {p[1]:14.8f} {p[2]:14.8f}\n")


def restraint(quads_sys, values, k=10000.0):
    """Harmonic dihedral restraints (kJ/mol/rad^2) on system-index quads."""
    f = openmm.CustomTorsionForce("0.5*k*d^2; d=min(dt, 2*pi-dt); dt=abs(theta-t0); pi=3.141592653589793")
    f.addGlobalParameter("k", k)
    f.addPerTorsionParameter("t0")
    for q, v in zip(quads_sys, values):
        f.addTorsion(*q, [v])
    return f


# ----------------------------------------------------------------------------------------------- ligand
class Ligand:
    """CGenFF ligand (from a CHARMM-GUI folder + optional override .str) in input atom order."""

    def __init__(self, complex_pdb, sdf, charmm_gui, str_path, resname=None, workdir=None, log=print):
        cx = inputs.read_complex(complex_pdb, [sdf], [resname] if resname else None)
        if len(cx.ligands) != 1:
            raise SystemExit(f"expected one ligand, found {len(cx.ligands)}; use --resname")
        self.lg = cx.ligands[0]
        workdir = workdir or os.path.join(os.path.dirname(os.path.abspath(str_path)), "ligtop_fit_work")
        quiet = (lambda *a: None)
        route = ffbuild.build_cgenff(charmm_gui, cx.ligands, workdir, quiet, str_path)
        lig = route["ligands"][0]
        self.params = route["params"]
        self.str_path = str_path
        self.text = open(str_path).read()
        self.names = self.lg.atom_names
        self.order = lig["lig_order"]                     # input index -> system index
        self.inv = {j: i for i, j in enumerate(self.order)}
        self.st = lig["lig_struct"]
        self.system = lig["lig_system"]
        self.rdmol = self.lg.rdmol
        self.pose = np.array(self.lg.xyz)
        self.heavy = [i for i, a in enumerate(self.rdmol.GetAtoms()) if a.GetAtomicNum() > 1]
        log(f"ligand {self.lg.resname}: {len(self.names)} atoms, CGenFF from {os.path.basename(str_path)}")

    # --- topology queries (input indices unless noted)
    def types(self, i):
        return self.st.atoms[self.order[i]].type

    def dihedral_instances(self):
        """{key: [input-index quads]} for all proper dihedrals."""
        out = {}
        for d in self.st.dihedrals:
            if d.improper:
                continue
            q = tuple(self.inv[a.idx] for a in (d.atom1, d.atom2, d.atom3, d.atom4))
            k = key(self.types(i) for i in q)
            lst = out.setdefault(k, [])
            if q not in lst and q[::-1] not in lst:
                lst.append(q)
        return out

    def angle_instances(self, t):
        out = []
        for a in self.st.angles:
            q = tuple(self.inv[x.idx] for x in (a.atom1, a.atom2, a.atom3))
            if key(self.types(i) for i in q) == key(t):
                out.append(q)
        return out

    def ring_atoms(self):
        return {i for r in self.rdmol.GetRingInfo().AtomRings() for i in r}

    def ring_dihedrals(self):
        out = []
        for r in self.rdmol.GetRingInfo().AtomRings():
            n = len(r)
            out += [[r[(t + u) % n] for u in range(4)] for t in range(n)]
        return out

    def current_coefs(self, keys):
        """Signed coefficients per type: from the .str if defined there, else from the PSF (main CGenFF file)."""
        sd = str_dihedrals(self.text)
        out = {}
        for k in keys:
            if k in sd:
                out[k] = dict(sd[k])
                continue
            c = {}
            for d in self.st.dihedrals:
                if not d.improper and key(a.type for a in (d.atom1, d.atom2, d.atom3, d.atom4)) == k:
                    for t in d.type:
                        c[t.per] = c.get(t.per, 0.0) + (t.phi_k if abs(t.phase) < 1 else -t.phi_k)
                    break
            out[k] = c
        return out

    # --- systems
    def builder(self, dihedral_keys=(), angle_types=()):
        """Return build(coefs, angles) -> OpenMM system, with the given dihedral types replaced by coefs
        {key: {n: signed K}} and the given angle types by angles {key: (K, theta0)}."""
        base = copy.deepcopy(self.system)
        inst = self.dihedral_instances()
        quads = {k: [tuple(self.order[i] for i in q) for q in inst.get(k, [])] for k in dihedral_keys}
        zero = {q for v in quads.values() for q in v}
        zero |= {q[::-1] for q in zero}
        ang = {key(t): {tuple(self.order[i] for i in q) for q in self.angle_instances(t)} for t in angle_types}
        ang_idx = {}
        for f in base.getForces():
            if isinstance(f, openmm.PeriodicTorsionForce):
                for i in range(f.getNumTorsions()):
                    a, b, c, d, n, ph, kk = f.getTorsionParameters(i)
                    if (a, b, c, d) in zero:
                        f.setTorsionParameters(i, a, b, c, d, n, ph, 0.0)
            if isinstance(f, openmm.HarmonicAngleForce):
                for i in range(f.getNumAngles()):
                    a, b, c, _, _ = f.getAngleParameters(i)
                    for k, s in ang.items():
                        if (a, b, c) in s or (c, b, a) in s:
                            ang_idx.setdefault(k, []).append(i)

        def build(coefs, angles=None):
            s = copy.deepcopy(base)
            if angles:
                for f in s.getForces():
                    if isinstance(f, openmm.HarmonicAngleForce):
                        for k, (kk, th0) in angles.items():
                            for i in ang_idx.get(key(k), []):
                                a, b, c, _, _ = f.getAngleParameters(i)
                                f.setAngleParameters(i, a, b, c, math.radians(th0), 2 * kk * KCAL)
            t = openmm.PeriodicTorsionForce()
            for k, c in coefs.items():
                for n, v in c.items():
                    if abs(v) > 1e-9:
                        for q in quads[k]:
                            t.addTorsion(*q, int(n), 0.0 if v > 0 else math.pi, abs(v) * KCAL)
            s.addForce(t)
            return s
        return build

    def minimize(self, system, x, extra=None):
        return quality.minimize(system, x, self.order, extra_force=extra)

    def rmsd(self, x, y):
        return quality.kabsch_rmsd(x[self.heavy], y[self.heavy])

    def restrain(self, quads_in, xyz, k=10000.0):
        return restraint([tuple(self.order[i] for i in q) for q in quads_in],
                         [quality.dihedral(xyz, list(q)) for q in quads_in], k)
