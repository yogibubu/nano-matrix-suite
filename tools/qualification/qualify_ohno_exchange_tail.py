#!/usr/bin/env python3
"""Qualification-only Ohno exchange-tail experiment on saved Oracle references.

No SCF, new backend ERIs, production parameter changes or orbital shifts.
The experimental operator shares the baseline Fock and Coulomb terms.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import qualify_independent_dft_tda as q
from matrix_gfn2 import ImportedTDAOperator
from matrix_gfn2.sf_tda import grimme_stda_atomic_hardnesses
from scipy.sparse.linalg import LinearOperator, eigsh

np = q.np
BASE = q.ROOT / "docs/reports/independent_dft_tda_20261022"
OUTPUT = q.ROOT / "docs/reports/ohno_exchange_tail_20261022"
TRIALS = (("c05_r4", .5, 4.), ("c1_r4", 1., 4.), ("c1_r6", 1., 6.))
GRID = tuple((c, r) for c in (.25, .5, 1., 2.) for r in (2., 4., 6., 8.))


def damping(distance, amplitude, radius):
    if not 0 <= amplitude <= np.e or radius <= 0:
        raise ValueError("Require 0 <= c <= e and R0 > 0")
    z = (distance / radius) ** 2
    return 1 - amplitude * z * np.exp(-z)


def source_path(case):
    folder = BASE / "results" / case
    if not (folder / "result.json").exists():
        folder = folder / "full_ao_retry_2"
    return folder


def variant(base, gamma_k, qvv):
    """An explicit isolated experiment; production objects are never modified."""
    op = copy.copy(base)
    op._screened_qvv = np.einsum("AB,Bab->Aab", gamma_k, qvv)
    diagonal_j = np.sum(op._qov * op._gamma_qov, axis=0)
    diagonal_k = np.einsum("Ai,Aa->ia", np.diagonal(op._qoo, axis1=1, axis2=2),
        np.diagonal(op._screened_qvv, axis1=1, axis2=2)).ravel()
    op.diagonal_hartree = op._gaps + 2 * diagonal_j - op.parameters.exact_exchange * diagonal_k
    return op


def solve(op, count=32):
    lin = LinearOperator((op.dimension, op.dimension), matvec=op.apply,
        matmat=op.apply_block, dtype=float)
    values, vectors = eigsh(lin, k=count, which="SA", tol=1e-11, maxiter=2000,
        ncv=160, v0=np.random.default_rng(0).standard_normal(op.dimension))
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    residuals = np.linalg.norm(op.apply_block(vectors) - vectors * values, axis=0)
    gram = float(np.max(np.abs(vectors.T @ vectors - np.eye(count))))
    if max(residuals) > 1e-8 or gram > 1e-8:
        raise RuntimeError("Tail response failed residual/orthogonality checks")
    return values, vectors.T, residuals, gram


def calculate(case):
    q.lib.num_threads(8)
    folder = OUTPUT / "results" / case
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    def stage(name):
        q.write_json(folder / "status.json", dict(stage=name, pid=os.getpid(),
            elapsed_seconds=time.time()-start))
    stage("atomic-pair decomposition")
    src = source_path(case)
    old = json.loads((src / "result.json").read_text())
    ref = q.ImportedTDAReference.from_npz(src / "reference.npz")
    backend = np.load(src / "backend_tda.npz")
    cached = np.load(src / "ohno_full.npz")
    ax = old["exact_exchange"]
    no = old["noccupied"]
    window = float((ref.orbital_energies_hartree.max() - ref.orbital_energies_hartree[no-1])*q.EV+1)
    base = ImportedTDAOperator(ref, parameters=q.OhnoTDAParameters(ax, extent_exchange_damping=0),
        selection=q.ImportedTDASelection(window))
    s, u = np.linalg.eigh(ref.overlap)
    lowdin = ((u * np.sqrt(s)) @ u.T) @ ref.coefficients
    lo, lv = lowdin[:, :no], lowdin[:, no:]
    nat = len(ref.atomic_numbers)
    atom_map = np.equal(np.arange(nat)[:, None], ref.ao_atom[None, :]).astype(float)
    qvv = np.array([lv[ref.ao_atom == a].T @ lv[ref.ao_atom == a] for a in range(nat)])
    eta = grimme_stda_atomic_hardnesses()[ref.atomic_numbers - 1]
    distance = np.linalg.norm(ref.coordinates_bohr[:, None] - ref.coordinates_bohr[None, :], axis=2)
    gamma = 1 / np.sqrt(distance**2 + (2/(eta[:, None] + eta[None, :]))**2)
    x = backend["amplitudes"]
    # W_AB = ||(S^1/2 Co X Cv^T S^1/2)_{A,B}||_F^2, hence W_AB >= 0.
    t = np.einsum("pi,ria,qa->rpq", lo, x.reshape(-1, *base.shape), lv, optimize=True)
    weights = np.array([atom_map @ (density*density) @ atom_map.T for density in t])
    total = np.einsum("AB,rAB->r", gamma, weights)
    onsite = np.einsum("A,rAA->r", np.diag(gamma), weights)
    gap = np.sum(x*x*base._gaps, axis=1)
    coulomb = 2*np.sum((base._qov@x.T)*(base._gamma_qov@x.T), axis=0)
    expectation = np.sum(x.T*base.apply_block(x.T), axis=0)
    decomp_error = float(np.max(np.abs(expectation - (gap + coulomb - ax*total))))
    weight_error = float(np.max(np.abs(weights.sum(axis=(1, 2))-1)))
    reconstructed = variant(base, gamma, qvv)
    rng = np.random.default_rng(719)
    probes = rng.standard_normal((base.dimension, 4))
    zero_error = float(np.max(np.abs(reconstructed.apply_block(probes)-base.apply_block(probes))))
    if max(decomp_error, weight_error, zero_error) > 1e-9:
        raise RuntimeError("Atomic decomposition or zero-amplitude contract failed")
    exact = {(d["system"], d["backend_root"]):d for d in
        json.loads((BASE/"kernel_decomposition.json").read_text())}
    states = []
    for root in range(len(x)):
        row = dict(backend_root=root+1,
            approximate_onsite_exchange_magnitude_ev=float(ax*onsite[root]*q.EV),
            approximate_intersite_exchange_magnitude_ev=float(ax*(total[root]-onsite[root])*q.EV),
            baseline_fixed_vector_error_ev=float((expectation[root]-backend["energies_hartree"][root])*q.EV),
            distance_pair_weights=weights[root].tolist())
        key = old["system"], root+1
        if old["method"] == "B3LYP" and key in exact:
            exact_magnitude = -exact[key]["exact_exchange_minus_axK_ev"]
            row.update(exact_total_exchange_magnitude_ev=exact_magnitude,
                onsite_alone_exceeds_exact_total=bool(ax*onsite[root]*q.EV > exact_magnitude))
        states.append(row)
    record = dict(case=case, host=platform.node(), exact_exchange=ax,
        source_sha256={name:hashlib.sha256((src/name).read_bytes()).hexdigest()
            for name in ("reference.npz", "backend_tda.npz", "ohno_full.npz")},
        contracts=dict(atomic_weight_normalization_error=weight_error,
            exchange_decomposition_error_hartree=decomp_error,
            zero_amplitude_operator_error_hartree=zero_error),
        distances_bohr=distance.tolist(), fixed_vector_states=states, perturbative_grid=[])
    for c, r in GRID:
        shift = ax*np.einsum("AB,rAB->r", gamma*(1-damping(distance,c,r)),weights)*q.EV
        record["perturbative_grid"].append(dict(amplitude=c, radius_bohr=r,
            energy_shifts_ev=shift.tolist(), note="Fixed-vector prediction, not rediagonalized energies"))
    q.write_json(folder/"decomposition.json", record)
    record["trials"] = []
    dipoles = np.einsum("mi,dmn,na->dia", ref.coefficients[:,:no], ref.dipole_ao,
        ref.coefficients[:,no:], optimize=True).reshape(3,-1)
    for label,c,r in TRIALS:
        stage(label)
        op = variant(base, gamma*damping(distance,c,r), qvv)
        # The deformation shares J and F, leaves all AA terms unchanged, and
        # decreases nonnegative AB exchange weights, so A_variant-A_base is PSD.
        block = op.apply_block(probes)
        symmetry = float(np.max(np.abs(probes.T@block-block.T@probes)))
        diag_indices = np.linspace(0,base.dimension-1,4,dtype=int)
        units = np.zeros((base.dimension,4)); units[diag_indices,np.arange(4)] = 1
        diag_error = float(np.max(np.abs(op.apply_block(units)[diag_indices,np.arange(4)]-op.diagonal_hartree[diag_indices])))
        if symmetry > 1e-8 or diag_error > 1e-10:
            raise RuntimeError("Tail operator symmetry/diagonal contract failed")
        values, vectors, residuals, gram = solve(op)
        if np.min(values-cached["energies_hartree"]) < -1e-8:
            raise RuntimeError("Positive-semidefinite tail correction lowered an ordered root")
        mu = np.sqrt(2)*vectors@dipoles.T
        strengths = 2/3*np.maximum(values,0)*np.sum(mu*mu,axis=1)
        np.savez_compressed(folder/(label+".npz"), energies_hartree=values, amplitudes=vectors,
            oscillator_strengths=strengths, residuals_hartree=residuals)
        record["trials"].append(dict(label=label,amplitude=c,radius_bohr=r,
            roots_ev=(values*q.EV).tolist(), oscillator_strengths=strengths.tolist(),
            max_residual_hartree=float(max(residuals)), gram_error=gram,
            symmetry_bilinear_error=symmetry, diagonal_error_hartree=diag_error,
            matched_to_backend=q.assignment(vectors,x,values*q.EV,backend["energies_hartree"]*q.EV),
            matched_to_baseline=q.assignment(vectors,cached["amplitudes"],values*q.EV,cached["energies_hartree"]*q.EV)))
        q.write_json(folder/"partial.json",record)
    record["seconds"] = time.time()-start
    q.write_json(folder/"result.json",record)
    stage("complete")


def run_all():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    cases = [c["case"] for c in json.loads((BASE/"summary.json").read_text())["cases"]]
    manifest = dict(host=platform.node(),formula="gamma_K=gamma_Ohno*[1-c*(R/R0)^2*exp(-(R/R0)^2)]",
        trials=TRIALS,first_order_grid=GRID,cases=cases,threads_per_case=8,workers=2,
        note="Exploratory fixed trials, not fitted or independently validated parameters. Production code unchanged.",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    q.write_json(OUTPUT/"manifest.json",manifest)
    def run(case):
        folder=OUTPUT/"results"/case;folder.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,OMP_NUM_THREADS="8",OPENBLAS_NUM_THREADS="8",MKL_NUM_THREADS="8")
        with (folder/"worker.log").open("w") as stream:
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--case",case],
                env=env,stdout=stream,stderr=subprocess.STDOUT)
        return dict(case=case,returncode=result.returncode)
    status=dict(pid=os.getpid(),cases=[])
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(run,case) for case in cases]
        for future in as_completed(futures):
            status["cases"].append(future.result());q.write_json(OUTPUT/"run_status.json",status)
    status["complete"]=all(c["returncode"]==0 for c in status["cases"])
    q.write_json(OUTPUT/"run_status.json",status)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    args=parser.parse_args()
    if not platform.node().startswith("oracle"):
        raise SystemExit("Run the numerical experiments on Oracle")
    try:
        calculate(args.case) if args.case else run_all()
    except Exception:
        traceback.print_exc();raise SystemExit(1)
