"""Protein preparation for the AMBER/OpenFF routes (PDBFixer + OpenMM hydrogen placement).

Gaps (missing residues inside a chain) are handled one of three ways:
  --sequence FASTA : the missing residues are built (PDBFixer, then relaxed), so the chain is continuous
  --caps gaps      : default; chain ends at a gap get neutral ACE / NME caps
  --caps none      : chain ends at a gap are charged termini
"""
from __future__ import annotations

import numpy as np
from openmm import app, unit
from pdbfixer import PDBFixer

from . import protonation

ONE2THREE = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY",
             "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER",
             "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL"}
THREE2ONE = {v: k for k, v in ONE2THREE.items()}
THREE2ONE.update({"HID": "H", "HIE": "H", "HIP": "H", "HSD": "H", "HSE": "H", "HSP": "H", "CYX": "C",
                  "CYM": "C", "ASH": "D", "GLH": "E", "LYN": "K", "MSE": "M"})


def read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            name = line[1:].split()[0] if len(line) > 1 else str(len(seqs))
            seqs[name] = ""
        else:
            seqs[name if name is not None else "0"] = seqs.get(name if name is not None else "0", "") + \
                "".join(c for c in line.upper() if c.isalpha())
    return seqs


def align(observed, full):
    """Global alignment (identity +2, mismatch -1, gap -2, free end gaps on the full sequence).
    Returns, for each position in full, the index in observed or None."""
    n, m = len(observed), len(full)
    S = np.zeros((n + 1, m + 1))
    S[1:, 0] = -2 * np.arange(1, n + 1)
    T = np.zeros((n + 1, m + 1), dtype=int)       # 0 diag, 1 up (gap in full), 2 left (gap in observed)
    T[0, 1:] = 2
    T[1:, 0] = 1
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = S[i - 1, j - 1] + (2 if observed[i - 1] == full[j - 1] else -1)
            u = S[i - 1, j] - 2
            l_ = S[i, j - 1] - (0 if i == n else 2)
            S[i, j], T[i, j] = max((d, 0), (u, 1), (l_, 2))
    i, j, mapping = n, m, [None] * m
    while i > 0 and j > 0:
        if T[i, j] == 0:
            mapping[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif T[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return mapping


def _loops_from_sequence(fixer, seqs, model_termini, notes):
    missing = {}
    seq_list = list(seqs.values())
    for chain in fixer.topology.chains():
        res = [r for r in chain.residues() if r.name in THREE2ONE]
        if not res:
            continue
        obs = "".join(THREE2ONE[r.name] for r in res)
        # pick the sequence that matches this chain best
        best = max(seq_list, key=lambda s: sum(1 for k in align(obs, s) if k is not None))
        mp = align(obs, best)
        ident = sum(1 for j, k in enumerate(mp) if k is not None and obs[k] == best[j])
        if ident < 0.9 * len(obs):
            notes.append(f"Chain {chain.id}: sequence matches only {ident}/{len(obs)} residues; loops not modelled.")
            continue
        first = next(j for j, k in enumerate(mp) if k is not None)
        last = max(j for j, k in enumerate(mp) if k is not None)
        pending, insert_at = [], None
        for j, k in enumerate(mp):
            if k is None:
                if (j < first or j > last) and not model_termini:
                    continue
                pending.append(ONE2THREE.get(best[j], "ALA"))
                insert_at = len([x for x in mp[:j] if x is not None])
            elif pending:
                missing[(chain.index, insert_at)] = pending
                pending = []
        if pending:
            missing[(chain.index, insert_at)] = pending
    n = sum(len(v) for v in missing.values())
    if n:
        notes.append(f"Modelled {n} missing residues from the sequence in {len(missing)} segment(s); "
                     "new loops were relaxed with the rest of the protein held fixed.")
    return missing


def _relax_new_atoms(topology, positions, new_atom_idx, ff_files):
    """Short minimization of built loop atoms with everything else fixed (vacuum, ff14SB)."""
    import openmm
    ff = app.ForceField(*ff_files)
    system = ff.createSystem(topology, nonbondedMethod=app.CutoffNonPeriodic, nonbondedCutoff=1.0 * unit.nanometer,
                             constraints=None)
    new = set(new_atom_idx)
    for i in range(system.getNumParticles()):
        if i not in new:
            system.setParticleMass(i, 0.0)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    openmm.LocalEnergyMinimizer.minimize(ctx, 10.0, 2000)
    return ctx.getState(getPositions=True).getPositions()


def prepare_protein(pdb_path, ph=7.4, gap_pairs=(), sequence=None, caps="gaps", model_termini=False,
                    mode="propka", ligand_lines=(), metal_xyz=None, charmm_states=None, workdir=".",
                    ff_files=("amber14/protein.ff14SB.xml",), log=print):
    """Return (topology, positions, notes). Existing hydrogens are replaced so names match the force field.

    gap_pairs: [(chain_before_gap, chain_after_gap)] from inputs.write_protein_pdb, used for caps.
    """
    notes = []
    fixer = PDBFixer(filename=pdb_path)
    fixer.findMissingResidues()
    numbering_gaps = sum(len(v) for v in fixer.missingResidues.values())
    if sequence:
        fixer.missingResidues = _loops_from_sequence(fixer, read_fasta(sequence), model_termini, notes)
    else:
        fixer.missingResidues = {}
        if caps == "gaps" and gap_pairs:
            chains = {c.id: c for c in fixer.topology.chains()}
            for left, right in gap_pairs:
                if left in chains:
                    fixer.missingResidues[(chains[left].index, len(list(chains[left].residues())))] = ["NME"]
                if right in chains:
                    fixer.missingResidues[(chains[right].index, 0)] = ["ACE"]
            notes.append(f"Capped {len(gap_pairs)} chain gap(s) with neutral ACE/NME groups "
                         "(use --sequence to model the missing residues instead, or --caps none).")
        elif gap_pairs:
            notes.append(f"{len(gap_pairs)} chain gap(s) left as charged termini (--caps none).")
    fixer.findNonstandardResidues()
    if fixer.nonstandardResidues:
        notes.append("Replaced nonstandard residues: " +
                     ", ".join(f"{r.name}{r.id}->{s}" for r, s in fixer.nonstandardResidues))
        fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    # no OXT on a residue that is followed by an NME cap or a modelled loop
    ends = {(ci, k) for (ci, k) in fixer.missingResidues}
    for res in list(fixer.missingTerminals):
        chain_res = list(res.chain.residues())
        if (res.chain.index, len(chain_res)) in ends:
            del fixer.missingTerminals[res]
    n_heavy = sum(len(v) for v in fixer.missingAtoms.values())
    n_term = sum(len(v) for v in fixer.missingTerminals.values())
    if n_heavy or n_term:
        notes.append(f"Added {n_heavy} missing heavy atoms and {n_term} terminal atoms.")
    before = {(a.residue.chain.id, a.residue.id, a.residue.name, a.name) for a in fixer.topology.atoms()}
    fixer.addMissingAtoms()

    modeller = app.Modeller(fixer.topology, fixer.positions)
    hs = [a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"]
    if hs:
        modeller.delete(hs)
        notes.append(f"Removed {len(hs)} input hydrogens and re-added all hydrogens at pH {ph}.")

    # protonation states
    pka, metal_sites = None, {}
    pos_A = np.array(modeller.positions.value_in_unit(unit.angstrom))
    if metal_xyz is not None and len(metal_xyz):
        metal_sites = {}
        for res in modeller.topology.residues():
            for a in res.atoms():
                if res.name in ("CYS", "HIS") and a.name in ("SG", "ND1", "NE2"):
                    if np.min(np.linalg.norm(np.asarray(metal_xyz) - pos_A[a.index], axis=1)) < 2.8:
                        metal_sites.setdefault((res.chain.id, res.id), set()).add(a.name)
        if metal_sites:
            notes.append("Metal-coordinating residues: " + ", ".join(
                f"{k[0]}:{k[1]}({'/'.join(sorted(v))})" for k, v in metal_sites.items()))
    if mode == "propka":
        import os
        tmp = os.path.join(workdir, "propka_full.pdb")
        with open(tmp, "w") as fh:
            app.PDBFile.writeFile(modeller.topology, modeller.positions, fh, keepIds=True)
        heavy = protonation.heavy_pdb(tmp, list(ligand_lines), os.path.join(workdir, "propka_in.pdb"))
        pka = protonation.propka_pka(heavy)
        if not pka:
            raise SystemExit("PROPKA returned no pKa values; use --protonation openmm to skip it.")
    var, changed = protonation.variants(modeller.topology, ph, mode, pka, charmm_states, metal_sites)
    ff = app.ForceField(*ff_files)
    variants = modeller.addHydrogens(ff, pH=ph, variants=var)
    label = {"propka": f"PROPKA pKa at pH {ph}", "openmm": "OpenMM default pKa rules",
             "charmm-gui": "copied from CHARMM-GUI"}[mode]
    notes.append(f"Protonation ({label}): " + (", ".join(changed) if changed else "all residues in default states"))
    his = {}
    for res, v in zip(modeller.topology.residues(), variants):
        if res.name in ("HIS", "HID", "HIE", "HIP") and v:
            his[v] = his.get(v, 0) + 1
    if his:
        notes.append("Histidine states: " + ", ".join(f"{k} x{v}" for k, v in sorted(his.items())))

    # relax built loops / caps with the rest of the protein fixed
    new_idx = [a.index for a in modeller.topology.atoms()
               if (a.residue.chain.id, a.residue.id, a.residue.name, a.name) not in before]
    if sequence and new_idx:
        modeller.positions = _relax_new_atoms(modeller.topology, modeller.positions, new_idx, ff_files)
    return modeller.topology, modeller.positions, notes, numbering_gaps
