"""Certify a preserved spin-adapted checkpoint with an expanded subspace.

No SCF or parameter fit is repeated. This executor evaluates the same physical
Hessian with a larger, explicitly bounded eigensolver subspace.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from spin_adapted_references import restricted_orbital_stability
from pbe0_references import atomic_json


def certify(checkpoint, request_path, output, subspace=1024, metric="physical", nroots=3,
            maximum_iterations=100, positive_preconditioner_floor=None):
    from pyscf import scf, dft, lib

    if socket.getfqdn() != "oracle.sns.it":
        raise RuntimeError("electronic stability certification requires verified Oracle")
    lib.num_threads(4)
    checkpoint, request_path, output = map(Path, (checkpoint, request_path, output))
    owner = json.loads(request_path.read_text())
    request = dict(owner["request"])
    original_key = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    if owner["request_sha256"] != original_key:
        raise ValueError("corrupt checkpoint acquisition request")
    request["stability_subspace_dimension"] = subspace
    request["stability_metric"] = metric
    request["stability_roots"] = nroots
    request["maximum_stability_iterations"] = maximum_iterations
    if positive_preconditioner_floor is not None:
        request["positive_preconditioner_floor"] = positive_preconditioner_floor
    request["stability_initial_space"] = "inverse-kinetic-diagonal plus twelve lowest-gap directions"
    key = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    name = request["case"]["name"]+f"-m{request['multiplicity']}"
    output.mkdir(parents=True, exist_ok=True)
    record = output/(name+".json")
    if record.exists():
        cached = json.loads(record.read_text())
        if cached["request_sha256"] != key:
            raise ValueError("incompatible saved stability certificate")
        return cached
    atomic_json(output/(name+".process.json"), dict(pid=os.getpid(), state=name))
    fingerprint = sha256(checkpoint.read_bytes()).hexdigest()
    mol, saved = scf.chkfile.load_scf(str(checkpoint))
    if saved is None:
        raise ValueError("checkpoint has no saved orbitals")
    case = request["case"]
    if (
        request["method"] != "PBE0" or request["basis"] != "def2-tzvp"
        or str(mol.basis).casefold() != request["basis"]
        or request["temperature_kelvin"] != 0 or request["occupations"] != "integer"
        or mol.charge != case["charge"] or mol.spin != request["multiplicity"]-1
        or [mol.atom_symbol(i) for i in range(mol.natm)] != case["atoms"]
        or not np.allclose(mol.atom_coords(unit="Angstrom"), case["coordinates_angstrom"], atol=1e-10, rtol=0)
        or request["orbital_constraint"] != ("ROKS" if mol.spin else "RKS")
    ):
        raise ValueError("checkpoint does not match its frozen spin-adapted request")
    mf = (dft.ROKS(mol) if mol.spin else dft.RKS(mol)).density_fit(auxbasis=request["density_fitting"])
    mf.xc, mf.grids.level = request["method"], request["grid_level"]
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = saved["mo_coeff"], saved["mo_occ"], saved["mo_energy"]
    if np.asarray(mf.mo_coeff).ndim != 2:
        raise ValueError("common orbitals are required for this certificate")
    if np.max(abs(mf.mo_occ-np.rint(mf.mo_occ))) > 1e-12 or abs(mf.mo_occ.sum()-mol.nelectron) > 1e-8:
        raise ValueError("integer occupations must match the requested electron count")
    fock = mf.get_fock(dm=mf.make_rdm1(), level_shift_factor=0.)
    gradient = 2*np.asarray(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock))
    if np.max(abs(gradient), initial=0.) >= 1e-6:
        raise ValueError("checkpoint has not passed physical orbital stationarity")
    report, _ = restricted_orbital_stability(
        mf, subspace_dimension=subspace, metric=metric, nroots=nroots,
        maximum_iterations=maximum_iterations,
        positive_preconditioner_floor=positive_preconditioner_floor,
        krylov_checkpoint=output/(name+".krylov.npz"),
        progress_callback=lambda d: atomic_json(output/(name+".progress.json"), d),
    )
    if sha256(checkpoint.read_bytes()).hexdigest() != fingerprint:
        raise ValueError("checkpoint changed during stability certification")
    density = np.asarray(mf.make_rdm1())
    if density.ndim == 2:
        density = np.array([density, density])/2
    overlap = mf.get_ovlp()
    counts = np.einsum("sij,ij->s", density, overlap)
    s2 = float(((counts[0]-counts[1])/2)**2 + counts.sum()/2 - np.trace(density[0]@overlap@density[1]@overlap))
    expected = (request["multiplicity"]**2-1)/4
    selected = dict(
        attempt=0, converged=True, energy_hartree=float(mf.energy_tot(dm=mf.make_rdm1())),
        spin_square=s2, channel_electrons=counts.tolist(), stability=report,
        checkpoint_sha256=fingerprint,
    )
    passed = bool(report["status"] == "stable" and abs(s2-expected) < 1e-6
                  and np.max(abs(counts-np.asarray(mol.nelec))) < 1e-8)
    result = dict(
        request=request, request_sha256=key, reference_qualified=passed,
        selected=selected if passed else None, attempts=[selected],
        source_checkpoint=str(checkpoint), independent_stability_check=True,
    )
    atomic_json(record, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-iterations", type=int, default=100)
    parser.add_argument("--roots", type=int, default=3)
    parser.add_argument("--positive-preconditioner-floor", type=float)
    args = parser.parse_args()
    if args.maximum_iterations < 1:
        parser.error("--maximum-iterations must be positive")
    if args.roots < 1:
        parser.error("--roots must be positive")
    if args.positive_preconditioner_floor is not None and not (
        np.isfinite(args.positive_preconditioner_floor) and args.positive_preconditioner_floor > 0
    ):
        parser.error("--positive-preconditioner-floor must be finite and positive")
    result = certify(args.checkpoint, args.request, args.output,
                     nroots=args.roots, maximum_iterations=args.maximum_iterations,
                     positive_preconditioner_floor=args.positive_preconditioner_floor)
    print(json.dumps(result), flush=True)
