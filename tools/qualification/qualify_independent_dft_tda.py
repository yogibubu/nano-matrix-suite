#!/usr/bin/env python3
"""Frozen independent DFT/Ohno/std2 benchmark; backend ERIs are oracle-only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time
import traceback

from qualify_imported_ohno_tda import (
    EV, ImportedTDAReference, ImportedTDASelection, OhnoTDAParameters,
    imported_ohno_tda, expanded, state_character, write_json,
)
import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.tools import molden
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import eigsh
from matrix_gfn2 import TDAVirtualConvergencePolicy, converge_imported_ohno_tda


def assignment(left, right, le, re):
    """Reject ambiguous pairs using both row and column competitors."""
    scores = np.abs(left @ right.T)
    rows, cols = linear_sum_assignment(-scores)
    out = []
    for i, j in zip(rows, cols):
        margin = float(scores[i, j] - max(
            np.max(np.delete(scores[i], j), initial=0),
            np.max(np.delete(scores[:, j], i), initial=0)))
        out.append(dict(root=int(i + 1), reference_root=int(j + 1),
            overlap=float(scores[i, j]), two_sided_margin=margin,
            reliable=bool(scores[i, j] >= .7 and margin >= .1),
            difference_ev=float(le[i] - re[j])))
    return out


def parse_std2(path, dimension):
    text = path.read_text()
    reported = int(re.search(r"\$tensor space dimension\s+(\d+)", text)[1])
    count = int(re.search(r"\$current subspace dimension\s+(\d+)", text)[1])
    if reported != dimension:
        raise ValueError(f"std2 tensor dimension {reported} != {dimension}")
    number = r"[+-]?(?:\d+\.\d*|\.\d+)[DdEe][+-]?\d{2}"
    headers = list(re.finditer(r"(?m)^\s*(\d+)\s+eigenvalue\s*=\s*(" + number + r")", text))
    energies, vectors = [], []
    for k, header in enumerate(headers):
        if int(header[1]) != k + 1:
            raise ValueError("Nonsequential std2 native root IDs")
        stop = headers[k + 1].start() if k + 1 < len(headers) else len(text)
        coeff = [float(v.replace("D", "E").replace("d", "e"))
                 for v in re.findall(number, text[header.end():stop])]
        if len(coeff) != dimension:
            raise ValueError(f"std2 root {k+1}: {len(coeff)} coefficients != {dimension}")
        vectors.append(coeff)
        energies.append(float(header[2].replace("D", "E")))
    x = np.array(vectors)
    if len(x) != count or not len(x):
        raise ValueError("std2 eigenvector count mismatch/empty")
    norms = np.linalg.norm(x, axis=1)
    gram_error = float(np.max(np.abs(x @ x.T - np.eye(len(x)))))
    if np.max(np.abs(norms - 1)) > 3e-5 or gram_error > 3e-5:
        raise ValueError(f"Invalid std2 eigenvector norms/orthogonality: {gram_error}")
    return np.array(energies), x / norms[:, None], gram_error


def std2_run(mf, folder, executable, ax, cutoff, backend_x, backend_e):
    folder.mkdir(exist_ok=True)
    path = folder / "reference.molden"
    molden.from_scf(mf, str(path))
    path.write_text(path.read_text().replace("[Atoms] (AU)", "[Atoms] AU"))
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    check_cmd = [str(executable), "-f", path.name, "-chk"]
    with (folder / "input_check.out").open("w") as stream:
        checked = subprocess.run(check_cmd, cwd=folder, env=env, stdout=stream,
            stderr=subprocess.STDOUT, timeout=1800)
    text = (folder / "input_check.out").read_text(errors="replace")
    if checked.returncode or "Mulliken population correct" not in text or "S U C C E S S" not in text:
        raise RuntimeError("std2 Molden population check failed")
    command = [str(executable), "-f", path.name, "-sty", "1", "-ax", str(ax),
               "-e", str(cutoff), "-vectm", "48"]
    with (folder / "std2.out").open("w") as stream:
        completed = subprocess.run(command, cwd=folder, env=env, stdout=stream,
            stderr=subprocess.STDOUT, timeout=7200)
    if completed.returncode or "sTDA done." not in (folder / "std2.out").read_text(errors="replace"):
        raise RuntimeError("std2 response did not finish")
    energies, x, gram_error = parse_std2(folder / "ciss_a", backend_x.shape[1])
    # Map rounded, possibly suppressed printed lines only within this same run.
    # Cross-model assignments always use eigenvectors.
    strengths = [None] * len(energies)
    lines = (folder / "tda.dat").read_text().splitlines()
    begin = next(i for i, line in enumerate(lines) if line.strip() == "DATXY")
    for line in lines[begin + 1:]:
        fields = line.split()
        if len(fields) < 3 or not fields[0].isdigit():
            break
        energy, strength = float(fields[1]), float(fields[2])
        candidates = np.flatnonzero(np.abs(energies * EV - energy) <= 1e-4)
        if len(candidates) == 1:
            strengths[int(candidates[0])] = strength
    np.savez_compressed(folder / "vectors.npz", energies_hartree=energies, amplitudes=x)
    return dict(command=command, input_validated=True, cutoff_ev=cutoff,
        roots_ev=(energies * EV).tolist(), gram_max_error=gram_error,
        printed_oscillator_strengths=strengths,
        matched_to_backend=assignment(x, backend_x, energies * EV, backend_e * EV)), energies, x


def response_record(result):
    return dict(roots_ev=(result.excitation_energies_hartree * EV).tolist(),
        oscillator_strengths=result.oscillator_strengths.tolist(), converged=result.converged,
        residuals_hartree=result.residual_norms_hartree.tolist(),
        nvirtual=len(result.retained_virtual_orbitals), discarded_virtuals=result.discarded_virtual_count)


def descriptors(mol, ref, vectors):
    c = ref.coefficients
    no = mol.nelectron // 2
    nmo = c.shape[1]
    full = np.zeros((len(vectors), nmo, nmo))
    full[:, :no, no:] = vectors.reshape(-1, no, nmo - no)
    records = state_character(mol, ref, full.reshape(len(vectors), -1))
    r = np.einsum("mp,dmn,nq->dpq", c, mol.intor("int1e_r", comp=3), c, optimize=True)
    r2 = c.T @ mol.intor("int1e_r2") @ c
    for record, vector in zip(records, vectors):
        x = vector.reshape(no, -1)
        h, p = x @ x.T, x.T @ x
        hc = np.einsum("ij,dji->d", h, r[:, :no, :no])
        pc = np.einsum("ab,dba->d", p, r[:, no:, no:])
        record.update(centroid_distance_au=float(np.linalg.norm(pc - hc)),
            hole_variance_bohr2=float(np.einsum("ij,ji", h, r2[:no, :no]) - hc @ hc),
            particle_variance_bohr2=float(np.einsum("ab,ba", p, r2[no:, no:]) - pc @ pc),
            leading_configurations=[dict(occupied=int(i), virtual=int(a + no),
                weight=float(x[i, a] ** 2)) for i, a in
                (np.unravel_index(k, x.shape) for k in np.argsort(x.ravel() ** 2)[-5:][::-1])])
    return records


def calculate(args):
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    status = folder / "status.json"
    started = time.time()
    def stage(name):
        write_json(status, dict(stage=name, host=platform.node(), pid=os.getpid(),
            elapsed_seconds=time.time() - started))
        print(name, flush=True)
    lib.num_threads(args.threads)
    stage("SCF")
    geometry = args.geometry.read_text().splitlines()
    mol = gto.M(atom="\n".join(geometry[2:]), basis="aug-cc-pvdz", cart=True,
        unit="Angstrom", charge=0, spin=0, verbose=4, max_memory=100000,
        output=str(folder / "backend.log"))
    mf = dft.RKS(mol)
    mf.xc = args.method
    mf.grids.level = 3
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-11, 1e-7, 150
    mf.chkfile = str(folder / "backend.chk")
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF unconverged")
    ao_atom = np.empty(mol.nao_nr(), dtype=int)
    for atom, (_, _, start, stop) in enumerate(mol.aoslice_by_atom()):
        ao_atom[start:stop] = atom
    ax = float(mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=0)[2])
    data = dict(model_id=f"{args.geometry.stem}/{args.method}/aug-cc-pVDZ/cart/PySCF-{pyscf.__version__}",
        atomic_numbers=mol.atom_charges(), coordinates_bohr=mol.atom_coords(), ao_atom=ao_atom,
        overlap=mf.get_ovlp(), fock=mf.get_fock(), coefficients=mf.mo_coeff,
        orbital_energies_hartree=mf.mo_energy, occupations=mf.mo_occ,
        dipole_ao=-mol.intor("int1e_r", comp=3))
    np.savez_compressed(folder / "reference.npz", **data)
    ref = ImportedTDAReference.from_npz(folder / "reference.npz")
    params = OhnoTDAParameters(ax, extent_exchange_damping=0)
    record = dict(system=args.geometry.stem, method=args.method, basis="aug-cc-pVDZ Cartesian",
        pyscf=pyscf.__version__, host=platform.node(), exact_exchange=ax, nao=mol.nao_nr(),
        noccupied=mol.nelectron // 2, scf_energy_hartree=mf.e_tot, scf_converged=True,
        geometry_sha256=hashlib.sha256(args.geometry.read_bytes()).hexdigest())
    stage("Ohno full virtual space")
    all_window = float((mf.mo_energy.max() - mf.mo_energy[mf.mo_occ > 1].max()) * EV + 1)
    full = imported_ohno_tda(ref, parameters=params, selection=ImportedTDASelection(all_window),
        roots=32, tolerance_hartree=1e-9, maximum_iterations=2000, maximum_subspace=160)
    if not full.converged or full.discarded_virtual_count:
        raise RuntimeError("Ohno full-space response unconverged/incomplete")
    no = mol.nelectron // 2
    full_x = full.amplitudes.reshape(len(full.amplitudes), no * (mol.nao_nr() - no))
    record["ohno_full"] = response_record(full)
    np.savez_compressed(folder / "ohno_full.npz", amplitudes=full_x,
        energies_hartree=full.excitation_energies_hartree)
    write_json(folder / "partial.json", record)
    stage("Backend exact TDA matrix (comparison oracle)")
    td = mf.TDA()
    a, b = td.get_ab()
    del b
    a = a.reshape(full_x.shape[1], full_x.shape[1])
    energies, vectors = eigsh(a, k=32, which="SA", tol=1e-11,
        v0=np.random.default_rng(0).standard_normal(len(a)))
    order = np.argsort(energies)
    energies, vectors = energies[order], vectors[:, order]
    residuals = np.linalg.norm(a @ vectors - vectors * energies, axis=0)
    symmetry_error = float(np.max(np.abs(a - a.T)))
    del a
    if np.max(residuals) > 1e-8 or symmetry_error > 1e-9:
        raise RuntimeError("Backend TDA oracle failed residual/symmetry checks")
    backend_x = vectors.T
    td.e = energies
    td.xy = [(x.reshape(no, -1) / np.sqrt(2), 0) for x in backend_x]
    record["backend_tda"] = dict(roots_ev=(energies * EV).tolist(),
        residuals_hartree=residuals.tolist(), symmetry_max_error=symmetry_error,
        oscillator_strengths=td.oscillator_strength().tolist(),
        descriptors=descriptors(mol, ref, backend_x))
    record["ohno_to_backend"] = assignment(full_x, backend_x,
        full.excitation_energies_hartree * EV, energies * EV)
    np.savez_compressed(folder / "backend_tda.npz", amplitudes=backend_x, energies_hartree=energies)
    write_json(folder / "partial.json", record)
    stage("std2 15 and 20 eV screening controls")
    record["std2"] = []
    previous = None
    for cutoff in (15, 20):
        std, se, sx = std2_run(mf, folder / f"std2_{cutoff}", args.std2, ax, cutoff, backend_x, energies)
        std["matched_from_ohno"] = assignment(full_x, sx, full.excitation_energies_hartree * EV, se * EV)
        if previous is not None:
            std["previous_cutoff_to_current"] = assignment(previous[1], sx, previous[0] * EV, se * EV)
        previous = se, sx
        record["std2"].append(std)
        write_json(folder / "partial.json", record)
    stage("Adaptive virtual-space control")
    policy = TDAVirtualConvergencePolicy()
    adaptive = converge_imported_ohno_tda(ref, parameters=params, policy=policy, roots=6,
        maximum_iterations=2000, maximum_subspace=160)
    record["virtual_convergence"] = dict(converged=adaptive.converged, reason=adaptive.reason,
        policy=asdict(policy), target_roots=adaptive.target_roots,
        history=[asdict(item) for item in adaptive.history])
    if adaptive.candidate_result is not None and adaptive.target_roots:
        current = adaptive.candidate_result
        selected = np.array(adaptive.target_roots) - 1
        x = expanded(current, mol.nao_nr()).reshape(len(current.amplitudes), mol.nao_nr(), mol.nao_nr())
        x = x[:, :no, no:].reshape(len(current.amplitudes), -1)[selected]
        record["virtual_convergence"]["matched_to_full"] = assignment(x, full_x,
            current.excitation_energies_hartree[selected] * EV, full.excitation_energies_hartree * EV)
    record["seconds"] = time.time() - started
    # Controller history includes NumPy arrays; preserve all diagnostic values.
    payload = json.loads(json.dumps(record, default=lambda value: value.tolist()
        if isinstance(value, np.ndarray) else value.item(), allow_nan=False))
    write_json(folder / "result.json", payload)
    stage("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--method", choices=("B3LYP", "PBE0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--std2", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    arguments = parser.parse_args()
    try:
        calculate(arguments)
    except Exception as error:
        traceback.print_exc()
        arguments.output.mkdir(parents=True, exist_ok=True)
        write_json(arguments.output / "failure.json", dict(type=type(error).__name__, message=str(error)))
        raise SystemExit(1)
