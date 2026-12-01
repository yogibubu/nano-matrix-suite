#!/usr/bin/env python3
"""Numerical qualification with an existing PySCF installation, not a dependency.

Run on the requested calculation host. Backend TDA and std2 are comparison
oracles only; the production Ohno response never receives two-electron ERIs.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for package in ("matrix-numerics", "matrix-gfn2"):
    sys.path.insert(0, str(ROOT / "packages" / package / "src"))

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import eigsh
import pyscf
from pyscf import dft, gto, lib, scf
from pyscf.tools import molden

from matrix_gfn2 import (
    ImportedTDAOperator, ImportedTDAReference, ImportedTDASelection,
    OhnoTDAParameters, imported_ohno_tda,
)
from matrix_gfn2.sf_tda import HARTREE_TO_EV as EV


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def expanded(result, nmo):
    amplitudes = np.zeros((len(result.amplitudes), nmo, nmo))
    amplitudes[:, result.occupied_orbitals, result.virtual_orbitals] = result.amplitudes
    return amplitudes.reshape(len(amplitudes), -1)


def state_character(mol, reference, vectors):
    """Planar hole/particle parity and centroid separation, without energy fitting."""
    c, s = reference.coefficients, reference.overlap
    occupied = np.flatnonzero(reference.occupations > 1)
    virtual = np.flatnonzero(reference.occupations < 1)
    axis = int(np.argmin(np.ptp(reference.coordinates_bohr, axis=0)))
    planar = np.ptp(reference.coordinates_bohr[:, axis]) < 1e-6
    if planar:
        name = "xyz"[axis]
        signs = np.array([(-1.)**label[3].count(name) for label in mol.ao_labels(fmt=False)])
        reflection = c.T @ s @ (signs[:, None] * c)
    values, u = np.linalg.eigh(s)
    lowdin = (u * np.sqrt(np.maximum(values, 0))) @ u.T @ c
    records = []
    for vector in vectors.reshape(-1, c.shape[1], c.shape[1]):
        x = vector[np.ix_(occupied, virtual)]
        hole, particle = x @ x.T, x.T @ x
        h_ao = np.sum((lowdin[:, occupied] @ hole) * lowdin[:, occupied], axis=1)
        p_ao = np.sum((lowdin[:, virtual] @ particle) * lowdin[:, virtual], axis=1)
        h_atom = np.bincount(reference.ao_atom, h_ao, minlength=mol.natm)
        p_atom = np.bincount(reference.ao_atom, p_ao, minlength=mol.natm)
        record = {"hole_atom_populations": h_atom.tolist(), "particle_atom_populations": p_atom.tolist(),
                  "centroid_separation_angstrom": float(np.linalg.norm(
                      (h_atom - p_atom) @ reference.coordinates_bohr) * lib.param.BOHR)}
        if planar:
            hp = float(np.sum(hole * reflection[np.ix_(occupied, occupied)].T))
            pp = float(np.sum(particle * reflection[np.ix_(virtual, virtual)].T))
            record.update(hole_parity=hp, particle_parity=pp,
                          character=("pi_to_pi" if hp < -.8 and pp < -.8 else
                                     "nonpi_to_pi" if hp > .8 and pp < -.8 else "other_or_mixed"))
        records.append(record)
    return records


def match(left, right, left_ev, right_ev):
    overlaps = np.abs(left @ right.T)
    rows, cols = linear_sum_assignment(-overlaps)
    records = []
    for i, j in zip(rows, cols):
        competing = np.max(np.delete(overlaps[i], j), initial=0)
        records.append({"root": int(i + 1), "reference_root": int(j + 1),
                        "overlap": float(overlaps[i, j]),
                        "margin": float(overlaps[i, j] - competing),
                        "reliable": bool(overlaps[i, j] >= .7 and overlaps[i, j] - competing >= .1),
                        "difference_ev": float(left_ev[i] - right_ev[j])})
    return records


def explicit_matrix(reference, operator):
    """Independent dense tensor construction, restricted to a small test space."""
    s, u = np.linalg.eigh(reference.overlap)
    c = (u * np.sqrt(np.maximum(s, 0))) @ u.T @ reference.coefficients
    oi, va = operator.occupied, operator.virtual
    atoms = len(reference.atomic_numbers)
    qo = np.empty((atoms, len(oi), len(oi)))
    qv = np.empty((atoms, len(va), len(va)))
    qt = np.empty((atoms, len(oi), len(va)))
    for atom in range(atoms):
        co = c[reference.ao_atom == atom][:, oi]
        cv = c[reference.ao_atom == atom][:, va]
        qo[atom], qv[atom], qt[atom] = co.T @ co, cv.T @ cv, co.T @ cv
    # Read the same declared hardness data, but rebuild the interaction independently.
    from matrix_gfn2.sf_tda import grimme_stda_atomic_hardnesses
    eta = grimme_stda_atomic_hardnesses()[reference.atomic_numbers - 1]
    gamma = np.empty((atoms, atoms))
    for a in range(atoms):
        for b in range(atoms):
            distance = np.linalg.norm(reference.coordinates_bohr[a] - reference.coordinates_bohr[b])
            gamma[a, b] = 1 / np.sqrt(distance**2 + (2 / (eta[a] + eta[b]))**2)
    coulomb = np.einsum("Aia,AB,Bjb->iajb", qt, gamma, qt, optimize=True)
    exchange = np.einsum("Aij,AB,Bab->iajb", qo, gamma, qv, optimize=True)
    matrix = (2 * coulomb - operator.parameters.exact_exchange * exchange).reshape(
        operator.dimension, operator.dimension)
    gaps = (reference.orbital_energies_hartree[va][None, :]
            - reference.orbital_energies_hartree[oi][:, None]).ravel()
    matrix[np.diag_indices_from(matrix)] += gaps
    return matrix


def dense_checks(reference, params, window_ev=20):
    selection = ImportedTDASelection(window_ev)
    operator = ImportedTDAOperator(reference, parameters=params, selection=selection)
    matrix = explicit_matrix(reference, operator)
    applied = operator.apply_block(np.eye(operator.dimension))
    result = imported_ohno_tda(reference, parameters=params, selection=selection, roots=6,
                               tolerance_hartree=1e-10, maximum_iterations=300, maximum_subspace=80)
    eigs = np.linalg.eigvalsh(matrix)[:len(result.amplitudes)]
    signs = np.where(np.arange(reference.coefficients.shape[1]) % 2, -1., 1.)
    changed = replace(reference, coefficients=reference.coefficients * signs)
    phased = ImportedTDAOperator(changed, parameters=params, selection=selection)
    config_signs = (signs[operator.occupied, None] * signs[operator.virtual][None, :]).ravel()
    phase_expected = config_signs[:, None] * matrix * config_signs[None, :]
    checks = {
        "dimension": operator.dimension,
        "operator_max_error_hartree": float(np.max(np.abs(applied - matrix))),
        "diagonal_max_error_hartree": float(np.max(np.abs(operator.diagonal_hartree - np.diag(matrix)))),
        "symmetry_max_error_hartree": float(np.max(np.abs(applied - applied.T))),
        "eigenvalue_max_error_ev": float(np.max(np.abs(result.excitation_energies_hartree - eigs)) * EV),
        "phase_similarity_max_error_hartree": float(np.max(np.abs(
            phased.apply_block(np.eye(operator.dimension)) - phase_expected))),
        "iterative_converged": result.converged,
    }
    if result.transition_dipoles_au is not None:
        c = reference.coefficients
        direct_mu = []
        for root in result.amplitudes:
            density = c[:, result.occupied_orbitals] @ np.diag(root) @ c[:, result.virtual_orbitals].T
            direct_mu.append(np.sqrt(2) * np.einsum("mn,dmn->d", density, reference.dipole_ao))
        checks["transition_dipole_max_error_au"] = float(np.max(np.abs(
            result.transition_dipoles_au - direct_mu)))
    checks["passed"] = bool(
        checks["operator_max_error_hartree"] < 1e-11
        and checks["diagonal_max_error_hartree"] < 1e-11
        and checks["symmetry_max_error_hartree"] < 1e-11
        and checks["eigenvalue_max_error_ev"] < 1e-7
        and checks["phase_similarity_max_error_hartree"] < 1e-11
        and checks.get("transition_dipole_max_error_au", 0) < 1e-10
        and result.converged)
    return checks


def std2_comparison(mf, directory, executable, ax):
    folder = directory / "std2"
    folder.mkdir(exist_ok=True)
    molden.from_scf(mf, str(folder / "reference.molden"))
    molden_path = folder / "reference.molden"
    # std2's parser accepts AU, whereas PySCF emits (AU). Preserve coordinates.
    molden_path.write_text(molden_path.read_text().replace("[Atoms] (AU)", "[Atoms] AU"))
    command = [str(executable), "-f", "reference.molden", "-sty", "1",
               "-ax", str(ax), "-e", "10", "-vectm", "0"]
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
    started = time.perf_counter()
    with (folder / "input_check.out").open("w") as stream:
        subprocess.run([str(executable), "-f", "reference.molden", "-chk"], cwd=folder,
                       env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    checked = (folder / "input_check.out").read_text(errors="replace")
    input_validated = "Mulliken population correct" in checked and "S U C C E S S" in checked
    if not input_validated:
        return {"completed": False, "input_validated": False,
                "reason": "std2 Molden import failed electron population check; spectrum rejected"}
    with (folder / "std2.out").open("w") as stream:
        completed = subprocess.run(command, cwd=folder, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, timeout=600)
    text = (folder / "std2.out").read_text(errors="replace")
    record = {"command": command, "returncode": completed.returncode,
              "seconds": time.perf_counter() - started,
              "completed": "sTDA done." in text,
              "input_validated": input_validated,
              "comparison_kind": "different semiempirical kernel; spectrum only, no root assignment"}
    if (folder / "tda.dat").exists():
        lines = (folder / "tda.dat").read_text().splitlines()
        begin = next((i for i, line in enumerate(lines) if line.strip() == "DATXY"), None)
        if begin is not None:
            table = []
            for line in lines[begin + 1:]:
                fields = line.split()
                if len(fields) < 6 or not fields[0].isdigit():
                    break
                table.append([float(x.replace("D", "E")) for x in fields[:6]])
            record["printed_spectrum"] = table
    record["native_eigenvalues_ev"] = [float(x.replace("D", "E")) * EV for x in re.findall(
        r"eigenvalue\s*=\s*([-+0-9.DEde]+)",
        (folder / "ciss_a").read_text() if (folder / "ciss_a").exists() else "")]
    return record


def calculate(system, method, geometry, output, std2, reference_cache=None):
    folder = output / f"{system}_{method.lower()}"
    folder.mkdir(exist_ok=True)
    result_path = folder / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    lines = geometry.read_text().splitlines()
    mol = gto.M(atom="\n".join(lines[2:]), basis="6-31+g*", unit="Angstrom", cart=True,
                spin=0, charge=0, verbose=4, output=str(folder / "backend.log"))
    mf = scf.RHF(mol) if method == "HF" else dft.RKS(mol)
    if method != "HF":
        mf.xc = method
        mf.grids.level = 3
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 150
    mf.chkfile = str(folder / "backend.chk")
    started = time.perf_counter()
    cached = reference_cache / folder.name if reference_cache else None
    reuse = cached is not None and (cached / "reference.npz").exists() and (cached / "backend.chk").exists()
    if reuse:
        mf.__dict__.update(scf.chkfile.load(str(cached / "backend.chk"), "scf"))
        mf.converged = True
        shutil.copy2(cached / "backend.chk", folder / "backend.chk")
    else:
        mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF did not converge: {system}/{method}")
    ao_atom = np.empty(mol.nao_nr(), dtype=int)
    for atom, (_, _, start, stop) in enumerate(mol.aoslice_by_atom()):
        ao_atom[start:stop] = atom
    data = dict(model_id=f"PySCF-{pyscf.__version__}/{method}/6-31+G*/{system}",
                atomic_numbers=mol.atom_charges(), coordinates_bohr=mol.atom_coords(), ao_atom=ao_atom,
                overlap=mf.get_ovlp(), fock=mf.get_fock(), coefficients=mf.mo_coeff,
                orbital_energies_hartree=mf.mo_energy, occupations=mf.mo_occ,
                dipole_ao=-mol.intor("int1e_r", comp=3))
    if reuse:
        shutil.copy2(cached / "reference.npz", folder / "reference.npz")
    else:
        np.savez_compressed(folder / "reference.npz", **data)
    reference = ImportedTDAReference.from_npz(folder / "reference.npz")
    ax = 1. if method == "HF" else float(mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=0)[2])
    params = OhnoTDAParameters(ax, extent_exchange_damping=0)
    record = {"system": system, "method": method, "basis": "6-31+G*", "basis_representation": "Cartesian 6D",
              "exact_exchange": ax,
              "nao": mol.nao_nr(), "noccupied": mol.nelectron // 2,
              "scf_seconds": time.perf_counter() - started, "scf_converged": bool(mf.converged),
              "ground_energy_hartree": mf.e_tot,
              "reused_reference": str(cached) if reuse else None,
              "geometry_sha256": hashlib.sha256(geometry.read_bytes()).hexdigest()}
    full_started = time.perf_counter()
    full = imported_ohno_tda(reference, parameters=params, selection=ImportedTDASelection(2000),
                             roots=12, tolerance_hartree=1e-9, maximum_iterations=300, maximum_subspace=100)
    full_x = expanded(full, mol.nao_nr())
    record["full_space"] = {"roots_ev": (full.excitation_energies_hartree * EV).tolist(),
                             "state_character": state_character(mol, reference, full_x),
                             "converged": full.converged,
                             "max_residual_hartree": float(np.max(full.residual_norms_hartree)),
                             "nvirtual": len(full.retained_virtual_orbitals),
                             "discarded_virtual_count": full.discarded_virtual_count,
                             "seconds": time.perf_counter() - full_started}
    record["windows"] = []
    for window in (10, 15, 20, 30, 50, 75, 100):
        try:
            run = imported_ohno_tda(reference, parameters=params, selection=ImportedTDASelection(window),
                                    roots=6, tolerance_hartree=1e-9, maximum_iterations=300, maximum_subspace=80)
        except ValueError as exc:
            record["windows"].append({"window_ev": window, "error": str(exc)})
            continue
        record["windows"].append({"window_ev": window, "nvirtual": len(run.retained_virtual_orbitals),
            "roots_ev": (run.excitation_energies_hartree * EV).tolist(), "converged": run.converged,
            "max_residual_hartree": float(np.max(run.residual_norms_hartree)),
            "oscillator_strengths": run.oscillator_strengths.tolist(),
            "matched_to_full": match(expanded(run, mol.nao_nr()), full_x,
                                      run.excitation_energies_hartree * EV, full.excitation_energies_hartree * EV)})
    if system in {"formaldehyde", "ethylene"}:
        record["dense_checks"] = dense_checks(reference, params)
        record["dense_checks_full"] = dense_checks(reference, params, 2000)
    write_json(folder / "response.json", record)
    td = mf.TDA()
    td.nstates = 12
    td.conv_tol = 1e-9
    td.max_cycle = 150
    previous = json.loads((cached / "result.json").read_text()) if reuse and (cached / "result.json").exists() else None
    reuse_td = previous is not None and all(previous["backend_tda"]["converged"])
    backend_residuals = None
    if reuse_td:
        saved = scf.chkfile.load(str(cached / "backend.chk"), "tddft")
        td.e, td.xy = saved["e"], saved["xy"]
        td.converged = previous["backend_tda"]["converged"]
        backend_residuals = previous["backend_tda"].get("residual_norms_hartree")
    else:
        # Exact backend oracle only; neither this A matrix nor its ERIs enter
        # ImportedTDAReference or the production Ohno response operator.
        a, b = td.get_ab()
        nocc, nvir = a.shape[:2]
        matrix = a.reshape(nocc * nvir, nocc * nvir)
        del b
        values, vectors = eigsh(matrix, k=td.nstates, which="SA", tol=1e-11,
                                v0=np.random.default_rng(0).standard_normal(len(matrix)))
        order = np.argsort(values)
        td.e = values[order]
        vectors = vectors[:, order]
        residuals = np.linalg.norm(matrix @ vectors - vectors * td.e, axis=0)
        backend_residuals = residuals.tolist()
        td.xy = [(x.reshape(nocc, nvir) / np.sqrt(2), 0) for x in vectors.T]
        td.converged = residuals < 1e-8
        # Preserve the reference oracle for subsequent reproducible analysis.
        scf.chkfile.dump(mf.chkfile, "tddft/e", td.e)
        scf.chkfile.dump(mf.chkfile, "tddft/xy", td.xy)
    backend_x = np.array([x / np.linalg.norm(x) for x, _ in td.xy])
    occupied = np.flatnonzero(mf.mo_occ > 1)
    virtual = np.flatnonzero(mf.mo_occ < 1)
    backend_expanded = np.zeros((len(backend_x), mol.nao_nr(), mol.nao_nr()))
    for root, x in enumerate(backend_x):
        backend_expanded[root][np.ix_(occupied, virtual)] = x
    record["backend_tda"] = {"roots_ev": (td.e * EV).tolist(),
        "solver": "pyscf-exact-A/scipy-arpack",
        "residual_norms_hartree": backend_residuals,
        "residual_tolerance_hartree": 1e-8,
        "state_character": state_character(mol, reference, backend_expanded.reshape(len(backend_x), -1)),
        "reused": reuse_td,
        "converged": np.asarray(td.converged).tolist(),
        "oscillator_strengths": td.oscillator_strength().tolist(),
        "matched_from_ohno": match(full_x, backend_expanded.reshape(len(backend_x), -1),
                                   full.excitation_energies_hartree * EV, td.e * EV)}
    if std2:
        record["std2"] = std2_comparison(mf, folder, std2, ax)
    np.savez_compressed(folder / "full_response.npz", amplitudes=full.amplitudes,
                        energies_hartree=full.excitation_energies_hartree,
                        occupied_orbitals=full.occupied_orbitals, virtual_orbitals=full.virtual_orbitals)
    write_json(result_path, record)
    print(json.dumps({"completed": f"{system}/{method}", "first_roots_ev": record["full_space"]["roots_ev"][:3],
                      "converged": full.converged}), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--std2", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--reference-cache", type=Path)
    args = parser.parse_args()
    lib.num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    document = {"host": platform.node(), "python": sys.version, "pyscf": pyscf.__version__,
                "threads": args.threads, "cases": [], "errors": [],
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__), ROOT / "packages/matrix-gfn2/src/matrix_gfn2/imported_tda.py")},
                "note": "No fits or posterior shifts. Backend TDA is an oracle, not the Ohno production path."}
    for system in ("formaldehyde", "ethylene", "acrolein", "aminobenzonitrile"):
        methods = (("B3LYP",) if system == "aminobenzonitrile" else
                   ("HF", "B3LYP", "PBE") if system == "formaldehyde" else ("HF", "B3LYP"))
        for method in methods:
            try:
                document["cases"].append(calculate(system, method, args.geometries / system / "geometry.xyz",
                                                     args.output, args.std2, args.reference_cache))
            except Exception as exc:
                import traceback
                traceback.print_exc()
                document["errors"].append({"system": system, "method": method,
                                            "type": type(exc).__name__, "message": str(exc)})
            write_json(args.output / "qualification.json", document)
    return int(bool(document["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
