"""End-to-end occupied-only update across a seven-water geometry change.

The starting occupied space is obtained at the previous geometry.  The new
geometry is relaxed without target-geometry virtual orbitals or a target-
geometry Fock eigensolve.  A separate dense GFN2 result is computed solely
as an energy/gradient reference.  This is not a cold-start speed benchmark.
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
from matrix_gfn2.external_dense_scf import prepare_native_dense_scf_function
from matrix_gfn2.occupied_analytic_gradient import prepare_occupied_analytic_gradient
from matrix_gfn2.localized_molecular_orbitals import localize_molecular_orbitals
from matrix_gfn2.occupied_local_subspace import (
    OccupiedSubspace, _pruned_columns, relax_local_occupied_subspace,
)

from occupied_subspace_audit import (
    fixed_density_gradient, occupied_factor, seven_waters,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step-bohr", type=float, default=1.0e-3)
    parser.add_argument("--geometry-json", type=Path)
    parser.add_argument("--perturb-atom", type=int, default=3)
    parser.add_argument("--perturb-axis", type=int, default=1)
    parser.add_argument("--perturb-angstrom", type=float, default=0.02)
    parser.add_argument("--radius-angstrom", type=float, default=5.0)
    parser.add_argument("--initial-support-threshold", type=float,
                        default=1.0e-12)
    parser.add_argument("--reference-energy-tolerance", type=float,
                        default=1.0e-9)
    parser.add_argument("--reference-mixer-tolerance", type=float,
                        default=1.0e-7)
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
    if (not 0 <= args.perturb_atom < len(xyz)
            or not 0 <= args.perturb_axis < 3):
        raise ValueError("invalid perturbed atom or Cartesian axis")
    target_xyz = xyz.copy()
    target_xyz[args.perturb_atom, args.perturb_axis] += args.perturb_angstrom
    started = perf_counter()
    with threadpool_limits(limits=1):
        old_calculator = GFN2Calculator(symbols, scf_convergence_mode="tblite")
        old_result = old_calculator.evaluate(
            xyz, compute_bond_orders=False, collect_telemetry=False,
            retain_orbitals=True,
        )
        if not old_result.converged or old_result.orbital_state is None:
            raise RuntimeError("previous geometry did not converge")
        state = old_result.orbital_state
        occupation = state.alpha_occupations + state.beta_occupations
        noccupied = int(np.count_nonzero(occupation > 1.0))
        localized = localize_molecular_orbitals(
            state.coefficients, state.overlap, state.ao_atom, occupation,
            maximum_sweeps=8, population_scheme="cholesky",
        )
        source = OccupiedSubspace.from_dense(
            localized.coefficients[:, :noccupied], state.ao_atom,
        )
        previous_local, _ = _pruned_columns(
            source, state.overlap, args.initial_support_threshold, noccupied,
        )
        if previous_local.orthogonality_error(state.overlap) > 1.0e-8:
            raise RuntimeError("previous occupied support is not orthogonal")
        worker = GFN2Calculator(symbols, scf_convergence_mode="tblite")
        _, target_overlap, _, _, fock_and_energy = (
            prepare_native_dense_scf_function(worker, target_xyz)
        )
        c = previous_local.coefficients.toarray()
        values, vectors = eigh(c.T @ target_overlap @ c)
        if values[0] <= 1.0e-10:
            raise RuntimeError("transported occupied space lost rank")
        c = c @ ((vectors / np.sqrt(values)) @ vectors.T)
        initial, _ = _pruned_columns(
            OccupiedSubspace.from_dense(c, state.ao_atom),
            target_overlap, args.initial_support_threshold, noccupied,
        )
        if initial.orthogonality_error(target_overlap) > 1.0e-8:
            raise RuntimeError("transported occupied support is not orthogonal")
        transported_fill = initial.fill_fraction
        relaxation_started = perf_counter()
        stages = []
        thresholds = [args.initial_support_threshold]
        while thresholds[-1] > 1.0e-16:
            thresholds.append(max(1.0e-16, thresholds[-1] * 1.0e-2))
        stage_specs = [(threshold, args.radius_angstrom)
                       for threshold in thresholds]
        stage_specs.extend((thresholds[-1], radius) for radius in (
            args.radius_angstrom * 1.5, args.radius_angstrom * 2.0,
        ))
        for threshold, radius in stage_specs:
            local = relax_local_occupied_subspace(
                initial, target_overlap, target_xyz, fock_and_energy,
                radius_angstrom=radius,
                support_threshold=threshold,
                maximum_cycles=100, residual_tolerance=1.0e-7,
            )
            stages.append({
                "support_threshold": threshold,
                "radius_angstrom": radius,
                "cycles": local.cycles,
                "stationarity_residual": local.maximum_stationarity_residual,
                "converged": bool(local.converged),
                "fill_fraction": local.final_fill_fraction,
            })
            if local.converged:
                break
            initial = local.subspace
        relaxation_seconds = perf_counter() - relaxation_started
        reference_calculator = GFN2Calculator(
            symbols, scf_convergence_mode="tblite",
            scf_energy_tolerance_hartree=args.reference_energy_tolerance,
            scf_mixer_tolerance=args.reference_mixer_tolerance,
        )
        reference_started = perf_counter()
        reference = reference_calculator.evaluate(
            target_xyz, compute_bond_orders=False, collect_telemetry=False,
        )
        reference_seconds = perf_counter() - reference_started
        if not reference.converged:
            raise RuntimeError("target dense reference did not converge")
        _, reference_native_energy = (
            reference_calculator._active_native_context.scf_state_fock(
                np.asarray(reference.density)
            )
        )
        _, _, analytic_gradient = prepare_occupied_analytic_gradient(
            worker, target_xyz,
        )
        analytic_energy, local_analytic_gradient = analytic_gradient(local.subspace)
        analytic_difference = (
            local_analytic_gradient - reference.gradient_hartree_per_bohr
        )
        local_gradient, local_calls = fixed_density_gradient(
            symbols, target_xyz,
            occupied_factor(local.subspace.density(), noccupied), args.step_bohr,
        )
        reference_gradient, reference_calls = fixed_density_gradient(
            symbols, target_xyz,
            occupied_factor(np.asarray(reference.density), noccupied),
            args.step_bohr,
        )
        gradient_difference = local_gradient - reference_gradient
        energy_error = local.energy_hartree - float(reference_native_energy)
        maximum_gradient_error = float(np.max(abs(gradient_difference)))
        orthogonality = local.subspace.orthogonality_error(target_overlap)
        accepted = bool(
            local.converged and orthogonality <= 1.0e-8
            and abs(energy_error) <= 1.0e-7
            and maximum_gradient_error <= 1.0e-6
            and np.max(abs(analytic_difference)) <= 1.0e-6
            and abs(analytic_energy - reference.energy_hartree) <= 1.0e-7
        )
        output = {
            "system": system,
            "coordinates_initial_angstrom": xyz.tolist(),
            "coordinates_target_angstrom": target_xyz.tolist(),
            "perturb_atom_zero_based": args.perturb_atom,
            "perturb_axis_zero_based": args.perturb_axis,
            "perturb_angstrom": args.perturb_angstrom,
            "radius_angstrom": args.radius_angstrom,
            "initial_support_threshold": args.initial_support_threshold,
            "scf_mode": "tblite",
            "target_reference_energy_tolerance_hartree": (
                args.reference_energy_tolerance
            ),
            "target_reference_mixer_tolerance": (
                args.reference_mixer_tolerance
            ),
            "previous_dense_converged": bool(old_result.converged),
            "target_dense_converged": bool(reference.converged),
            "previous_dense_iterations": int(old_result.iterations),
            "target_dense_iterations": int(reference.iterations),
            "target_dense_energy_hartree": float(reference.energy_hartree),
            "target_dense_gradient_hartree_per_bohr": (
                reference.gradient_hartree_per_bohr.tolist()
            ),
            "target_occupied_solver_uses_virtual_orbitals": False,
            "target_occupied_solver_uses_fock_eigensolve": False,
            "occupied_stationarity_tolerance": 1.0e-7,
            "occupied_stationarity_residual": local.maximum_stationarity_residual,
            "occupied_relaxation_cycles": sum(
                stage["cycles"] for stage in stages
            ),
            "occupied_relaxation_final_stage_cycles": local.cycles,
            "occupied_relaxation_stages": stages,
            "occupied_relaxation_converged": bool(local.converged),
            "previous_local_fill_fraction": previous_local.fill_fraction,
            "transported_local_fill_fraction": transported_fill,
            "target_local_fill_fraction": local.final_fill_fraction,
            "target_local_orthogonality_error": orthogonality,
            "target_native_energy_difference_hartree": energy_error,
            "target_gradient_max_difference_hartree_per_bohr": (
                maximum_gradient_error
            ),
            "target_gradient_rms_difference_hartree_per_bohr": float(
                np.sqrt(np.mean(gradient_difference**2))
            ),
            "target_analytic_gradient_max_difference_hartree_per_bohr": float(
                np.max(abs(analytic_difference))
            ),
            "target_analytic_gradient_rms_difference_hartree_per_bohr": float(
                np.sqrt(np.mean(analytic_difference**2))
            ),
            "target_analytic_gradient_minus_finite_difference_max_hartree_per_bohr": float(
                np.max(abs(analytic_difference - gradient_difference))
            ),
            "target_analytic_energy_minus_dense_hartree": float(
                analytic_energy - reference.energy_hartree
            ),
            "step_bohr": args.step_bohr,
            "fixed_energy_calls": local_calls + reference_calls,
            "occupied_relaxation_seconds": relaxation_seconds,
            "target_dense_reference_seconds": reference_seconds,
            "total_audit_seconds": perf_counter() - started,
            "accepted": accepted,
            "gradient_method": "complete pair-packed analytic GFN2 gradient from local occupied P and Pulay W; independently checked against central differences of native fixed-density energy with S-transport",
        }
    payload = json.dumps(output, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
