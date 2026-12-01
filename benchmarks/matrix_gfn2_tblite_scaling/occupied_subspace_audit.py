"""Certify occupied-only atom supports on a real GFN2 geometry.

The fixed-density energy gradient is differentiated at identical displaced
geometries for the full and compressed projectors.  Each projector is
S-transported to the displaced overlap, so the finite difference includes
the occupied-subspace Pulay response.  Density-independent gradient terms
cancel in the difference.  This is an offline certificate, not an SCF speed
benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2.external_dense_scf import prepare_native_dense_scf_function
from matrix_gfn2.localized_molecular_orbitals import localize_molecular_orbitals
from matrix_gfn2.occupied_local_subspace import certify_local_occupied_support


def seven_waters() -> tuple[tuple[str, ...], np.ndarray]:
    symbols = []
    coordinates = []
    for index in range(7):
        center = np.asarray((3.9 * index, 0.28 * np.sin(index),
                             0.23 * np.cos(index)))
        angle = 0.27 * index
        rotation = np.asarray(((np.cos(angle), -np.sin(angle), 0.0),
                               (np.sin(angle), np.cos(angle), 0.0),
                               (0.0, 0.0, 1.0)))
        for symbol, offset in zip(
            ("O", "H", "H"),
            ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0),
             (-0.2399872, 0.927297, 0.0)),
        ):
            symbols.append(symbol)
            coordinates.append(center + rotation @ np.asarray(offset))
    return tuple(symbols), np.asarray(coordinates)


def occupied_factor(density: np.ndarray, occupied: int) -> np.ndarray:
    values, vectors = eigh(density)
    if values[-occupied] <= 1.0e-9:
        raise ValueError("candidate density has insufficient occupied rank")
    return vectors[:, -occupied:] * np.sqrt(values[-occupied:] / 2.0)


def transported_density(coefficients: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    gram = coefficients.T @ overlap @ coefficients
    values, vectors = eigh(0.5 * (gram + gram.T))
    if values[0] <= 1.0e-10:
        raise ValueError("displaced overlap destroyed the occupied metric")
    inverse_root = (vectors / np.sqrt(values)) @ vectors.T
    transported = coefficients @ inverse_root
    return 2.0 * transported @ transported.T


def fixed_density_gradient(
    symbols: tuple[str, ...], xyz: np.ndarray,
    factor: np.ndarray, step_bohr: float,
) -> tuple[np.ndarray, int]:
    gradient = np.zeros_like(xyz)
    calls = 0
    for atom in range(len(xyz)):
        for axis in range(3):
            energies = []
            for sign in (-1.0, 1.0):
                displaced = xyz.copy()
                displaced[atom, axis] += sign * step_bohr / ANGSTROM_TO_BOHR
                worker = GFN2Calculator(symbols, scf_convergence_mode="tblite")
                _, overlap, _, _, callback = prepare_native_dense_scf_function(
                    worker, displaced,
                )
                _, value = callback(transported_density(factor, overlap))
                energies.append(float(value))
                calls += 1
            gradient[atom, axis] = (
                energies[1] - energies[0]
            ) / (2.0 * step_bohr)
        if (atom + 1) % 7 == 0 or atom + 1 == len(xyz):
            print(f"gradient progress: {atom + 1}/{len(xyz)} atoms", flush=True)
    return gradient, calls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=1.0e-8)
    parser.add_argument("--step-bohr", type=float, default=1.0e-3)
    parser.add_argument("--geometry-json", type=Path)
    parser.add_argument("--maximum-orthogonality-error", type=float,
                        default=1.0e-8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.geometry_json is None:
        symbols, xyz = seven_waters()
        system = "seven separated waters"
    else:
        geometry = json.loads(args.geometry_json.read_text())
        symbols = tuple(geometry["symbols"])
        xyz = np.asarray(geometry["coordinates_angstrom"], dtype=float)
        system = str(geometry["system"])
    started = perf_counter()
    with threadpool_limits(limits=1):
        calculator = GFN2Calculator(symbols, scf_convergence_mode="tblite")
        reference = calculator.evaluate(
            xyz, compute_bond_orders=False, collect_telemetry=False,
            retain_orbitals=True,
        )
        if not reference.converged or reference.orbital_state is None:
            raise RuntimeError("dense reference did not converge")
        state = reference.orbital_state
        occupation = state.alpha_occupations + state.beta_occupations
        if not np.all((occupation < 1.0e-9) | (abs(occupation - 2.0) < 1.0e-9)):
            raise RuntimeError("fractional occupations need a different certificate")
        localized = localize_molecular_orbitals(
            state.coefficients, state.overlap, state.ao_atom, occupation,
            maximum_sweeps=8, population_scheme="cholesky",
        )
        noccupied = int(np.count_nonzero(occupation > 1.0))
        reference_energy = None
        reference_gradient = None
        fixed_energy_calls = 0

        def energy_gradient(density: np.ndarray, weighted: np.ndarray):
            nonlocal reference_energy, reference_gradient, fixed_energy_calls
            factor = occupied_factor(density, noccupied)
            _, energy = calculator._active_native_context.scf_state_fock(density)
            gradient, calls = fixed_density_gradient(
                symbols, xyz, factor, args.step_bohr,
            )
            fixed_energy_calls += calls
            if reference_energy is None:
                reference_energy, reference_gradient = float(energy), gradient.copy()
            return float(energy), gradient

        certificate = certify_local_occupied_support(
            localized.coefficients[:, :noccupied], state.overlap,
            state.ao_atom, calculator._active_native_context.scf_state_fock,
            energy_gradient, thresholds=(args.threshold,),
            maximum_cluster_orbitals=noccupied,
            maximum_orthogonality_error=args.maximum_orthogonality_error,
            maximum_energy_error_hartree=1.0e-7,
            maximum_gradient_error_hartree_per_bohr=1.0e-6,
        )
        output = {
            "system": system,
            "atoms": len(symbols),
            "atomic_numbers": list(map(int, state.atomic_numbers)),
            "coordinates_angstrom": xyz.tolist(),
            "scf_mode": "tblite",
            "dense_converged": bool(reference.converged),
            "dense_iterations": int(reference.iterations),
            "dense_energy_hartree": float(reference.energy_hartree),
            "dense_gradient_hartree_per_bohr": (
                reference.gradient_hartree_per_bohr.tolist()
            ),
            "occupied_orbitals": noccupied,
            "ao_orbitals": len(state.overlap),
            "localization_sweeps": int(localized.sweeps),
            "localization_density_error": float(localized.density_error),
            "threshold": args.threshold,
            "orthogonality_budget": args.maximum_orthogonality_error,
            "step_bohr": args.step_bohr,
            "accepted": bool(certificate.accepted),
            "occupied_nnz": int(certificate.subspace.coefficients.nnz),
            "occupied_fill_fraction": certificate.subspace.fill_fraction,
            "maximum_orthogonality_error": certificate.orthogonality_error,
            "energy_error_hartree": certificate.energy_error_hartree,
            "maximum_gradient_error_hartree_per_bohr": (
                certificate.maximum_gradient_error_hartree_per_bohr
            ),
            "rms_gradient_error_hartree_per_bohr": (
                certificate.rms_gradient_error_hartree_per_bohr
            ),
            "maximum_density_error": certificate.density_error,
            "maximum_weighted_density_error": certificate.weighted_density_error,
            "largest_orthogonalization_cluster": (
                certificate.largest_orthogonalization_cluster
            ),
            "candidate_attempts": list(certificate.attempts),
            "fixed_energy_calls": fixed_energy_calls,
            "wall_seconds": perf_counter() - started,
            "gradient_method": "central difference of identical native GFN2 fixed-density energy with S-transport; common geometry-only terms cancel",
        }
    payload = json.dumps(output, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
