"""Resumable fixed-geometry PBE0 references with finite-temperature stability."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT / "packages").glob("*/src"))]
sys.path.insert(0, str(Path(__file__).parent))
from calibration_panel import iron_calibration_panel


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def one_reference(task):
    from pyscf import dft, gto, lib
    from pyscf.scf.smearing import smearing_
    from matrix_gfn2.spin_quality import fixed_count_spin_stability
    from matrix_gfn2.scc import BOLTZMANN_HARTREE_PER_KELVIN
    import pyscf

    case, multiplicity, settings, directory = task
    directory = Path(directory)
    name = case["name"] + f"-m{multiplicity}"
    request = dict(
        case=case,
        multiplicity=multiplicity,
        settings=settings,
        pyscf_version=pyscf.__version__,
        stability="fixed-count-Mermin-preconditioned-v2",
    )
    restricted = multiplicity == 1
    if restricted:
        request["state_space"] = "spin-restricted-singlet-Mermin-v1"
    key = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    path = directory / (name + ".json")
    checkpoint = directory / (name + ".chk")
    if path.exists():
        data = json.loads(path.read_text())
        if data["request_sha256"] != key:
            raise ValueError("incompatible PBE0 reference request")
        return data
    lib.num_threads(settings["threads"])
    mol = gto.M(
        atom=list(zip(case["atoms"], case["coordinates_angstrom"])),
        basis=settings["basis"],
        charge=case["charge"],
        spin=multiplicity - 1,
        unit="Angstrom",
        verbose=0,
        max_memory=settings["memory_mb"],
    )
    mf = (dft.RKS(mol) if restricted else dft.UKS(mol)).density_fit(
        auxbasis="def2-universal-jkfit"
    )
    mf.xc = "PBE0"
    mf.grids.level = settings["grid_level"]
    smearing_(
        mf,
        sigma=settings["temperature_kelvin"] * BOLTZMANN_HARTREE_PER_KELVIN,
        method="fermi",
        fix_spin=not restricted,
    )
    mf.conv_tol = 2.0e-9
    mf.conv_tol_grad = 1.0e-6
    mf.max_cycle = 160
    mf.chkfile = str(checkpoint)
    mf.callback = lambda env: atomic_json(
        directory / (name + ".scf-progress.json"),
        dict(cycle=int(env["cycle"]), energy_hartree=float(env["e_tot"])),
    )
    dm = None
    seed_source = None
    if checkpoint.exists():
        dm = mf.from_chk(str(checkpoint))
        seed_source = str(checkpoint)
    elif case["name"] == "feII_aqua6":
        old = (
            Path("/home/enzo/Documents/nano-matrix-oracle-scf-workflows-20261126/chemical-panel")
            / f"iron_hexaaqua_m{multiplicity}.chk"
        )
        if old.exists():
            dm = mf.init_guess_by_chkfile(str(old), project=True)
            seed_source = str(old)
    if dm is not None:
        # PySCF's UHF-to-RHF checkpoint converter leaves UHF mo_occ tags on
        # the summed density; RKS numerical integration interprets those tags
        # as restricted occupations. Keep the density, discard incompatible tags.
        dm = np.asarray(dm)
    seeds = []
    resumed_stationary = False

    def canonical_density(coefficients, occupations):
        if restricted:
            return (coefficients * occupations) @ coefficients.T
        return np.array([(c * f) @ c.T for c, f in zip(coefficients, occupations)])

    if checkpoint.exists():
        physical = mf.get_fock(dm=dm, level_shift_factor=0.0)
        e, c = mf.eig(physical, mf.get_ovlp())
        f = np.asarray(mf.get_occ(e, c))
        check = canonical_density(c, f)
        resumed_stationary = float(np.max(abs(check - dm))) < 2.0e-6
        if resumed_stationary:
            mf.mo_coeff, mf.mo_energy, mf.mo_occ = c, e, f
            mf.converged = True
            mf.energy_tot(dm=dm)
    for attempt in range(3):
        if attempt:
            mf.damp = 0.4
            mf.level_shift = 0.0
            mf.diis_start_cycle = 8
        if not (attempt == 0 and resumed_stationary):
            mf.kernel(dm0=dm)
        if not mf.converged:
            seeds.append(dict(attempt=attempt, converged=False))
            dm = mf.make_rdm1()
            continue
        density = mf.make_rdm1()
        overlap = mf.get_ovlp()
        fock = mf.get_fock(dm=density, level_shift_factor=0.0)
        # Certify the actual physical unshifted Fock, not a damped iteration.
        energies, coefficients = mf.eig(fock, overlap)
        occupations = np.asarray(mf.get_occ(energies, coefficients))
        canonical = canonical_density(coefficients, occupations)
        residual = float(np.max(abs(canonical - density)))
        if restricted:
            spin_coefficients = np.array([coefficients, coefficients])
            spin_energies = np.array([energies, energies])
            spin_occupations = np.array([occupations, occupations]) / 2.0
            spin_density = np.array([density, density]) / 2.0
        else:
            spin_coefficients, spin_energies = coefficients, energies
            spin_occupations, spin_density = occupations, density
        state = SimpleNamespace(
            coefficients_alpha=spin_coefficients[0],
            coefficients_beta=spin_coefficients[1],
            orbital_energies_alpha=spin_energies[0],
            orbital_energies_beta=spin_energies[1],
            alpha_occupations=spin_occupations[0],
            beta_occupations=spin_occupations[1],
        )
        response = mf.gen_response(mo_coeff=coefficients, mo_occ=occupations, hermi=1)

        def kernel(changes):
            if restricted:
                fock_change = response(changes[0] + changes[1])
                return np.array([fock_change, fock_change])
            return response(changes)
        checkpoint_sha = sha256(checkpoint.read_bytes()).hexdigest()
        proof_path = directory / (name + ".stability-" + checkpoint_sha[:16] + ".json")
        seed_path = proof_path.with_suffix(".npz")
        if proof_path.exists():
            proof = json.loads(proof_path.read_text())
            if proof["checkpoint_sha256"] != checkpoint_sha or proof["request_sha256"] != key:
                raise ValueError("incompatible PBE0 stability proof")
            stability = proof["stability"]
            seed_density = None
            if seed_path.exists():
                with np.load(seed_path, allow_pickle=False) as archive:
                    seed_density = np.array([archive["alpha"], archive["beta"]])
        else:
            diagnosis = fixed_count_spin_stability(
                state,
                kernel,
                settings["temperature_kelvin"],
                tolerance=1.0e-7,
                kinetic_preconditioner=True,
                return_mode=True,
                eigen_tolerance=1.0e-6,
                maximum_eigen_iterations=80,
                restricted_singlet=restricted,
            )
            stability, seed = diagnosis if isinstance(diagnosis, tuple) else (diagnosis, None)
            seed_density = (
                np.array(seed(0.2))
                if seed is not None and stability["status"] == "unstable"
                else None
            )
            if seed_density is not None:
                np.savez_compressed(seed_path, alpha=seed_density[0], beta=seed_density[1])
            atomic_json(
                proof_path,
                dict(
                    checkpoint_sha256=checkpoint_sha,
                    request_sha256=key,
                    stability=stability,
                    proof_source="analytic-fixed-count-Mermin",
                ),
            )
        counts = np.einsum("sij,ij->s", spin_density, overlap)
        variance = float(np.sum(spin_occupations * (1 - spin_occupations)))
        sz = 0.5 * (counts[0] - counts[1])
        wick_s2 = float(
            sz**2
            + 0.25 * variance
            + 0.5 * counts.sum()
            - np.trace(spin_density[0] @ overlap @ spin_density[1] @ overlap)
        )
        seeds.append(
            dict(
                attempt=attempt,
                converged=True,
                energy_hartree=float(mf.e_free),
                density_residual=residual,
                checkpoint_sha256=checkpoint_sha,
                stability=stability,
                spin_square_wick_estimate=wick_s2,
                thermal_occupation_variance=variance,
                channel_electrons=counts.tolist(),
            )
        )
        atomic_json(
            directory / (name + ".progress.json"),
            dict(
                request=request, attempts=seeds, resumed_stationary_without_scf=resumed_stationary
            ),
        )
        if stability["status"] != "unstable" and residual < 2.0e-6:
            break
        if stability["status"] == "unstable":
            dm = seed_density.sum(axis=0) if restricted and seed_density is not None else seed_density
        else:
            dm = density
    converged = [s for s in seeds if s["converged"]]
    stable = [
        s
        for s in converged
        if s["stability"]["status"] == "stable" and s["density_residual"] < 2.0e-6
    ]
    selected_pool = stable or converged
    best = min(selected_pool, key=lambda r: r["energy_hartree"]) if selected_pool else None
    acceptable = (
        best is not None
        and best["density_residual"] < 2.0e-6
        and (
            best["stability"]["status"] == "stable"
            or best["stability"].get("lowest_curvature_hartree", -1.0)
            - best["stability"].get("residual", 1.0)
            >= -1.0e-6
        )
    )
    result = dict(
        request=request,
        request_sha256=key,
        converged=bool(converged),
        reference_qualified=bool(acceptable),
        selected=best,
        attempts=seeds,
        checkpoint=str(checkpoint),
        seed_source=seed_source,
        resumed_stationary_without_scf=resumed_stationary,
        spin_interpretation=(
            "restricted singlet Mermin ensemble; stability within the restricted sector"
            if restricted else
            "fixed Nalpha/Nbeta Mermin states; Wick S2 is an ensemble diagnostic, not a pure-spin certificate"
        ),
    )
    atomic_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--singlets-only", action="store_true")
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise RuntimeError("PBE0 acquisition is authorized only on verified Oracle")
    if not 1 <= args.workers <= 8:
        raise ValueError("at most eight reference workers")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = dict(
        basis="def2-tzvp",
        grid_level=3,
        temperature_kelvin=300.0,
        threads=4,
        memory_mb=4000,
        density_fitting="def2-universal-jkfit",
        maximum_attempts=3,
        maximum_cycles_per_attempt=160,
    )
    panel = iron_calibration_panel()
    atomic_json(
        args.output / "acquisition-plan.json",
        dict(
            schema="matrix.spin.calibration.reference-plan.v1",
            panel=panel,
            settings=settings,
            workers=args.workers,
            maximum_states=sum(
                1 for case in panel for m in case["multiplicities"]
                if not args.singlets_only or m == 1
            ),
            singlets_only=args.singlets_only,
            split_frozen_before_acquisition=True,
        ),
    )
    tasks = [
        (c, m, settings, str(args.output)) for c in panel for m in c["multiplicities"]
        if not args.singlets_only or m == 1
    ]
    results = []
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one_reference, task): (task[0]["name"], task[1]) for task in tasks}
        for future in as_completed(futures):
            name, multiplicity = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(name, multiplicity, result["reference_qualified"], flush=True)
            except Exception as error:
                import traceback

                traceback.print_exc()
                failures.append(dict(case=name, multiplicity=multiplicity, error=str(error)))
                atomic_json(args.output / "driver-errors.json", failures)
    if failures:
        raise RuntimeError(
            "PBE0 reference driver failures; preserved records and checkpoints are available"
        )
    atomic_json(
        args.output / "summary.json",
        dict(schema="matrix.spin.calibration.pbe0-references.v1", references=results),
    )
    for result in results:
        print(
            result["request"]["case"]["name"],
            result["request"]["multiplicity"],
            result["reference_qualified"],
            flush=True,
        )


if __name__ == "__main__":
    main()
