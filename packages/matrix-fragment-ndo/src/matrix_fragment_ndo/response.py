"""Analytic fragment CPSCF responses reused from the GFN2 calculator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .model import FragmentNDOError, FragmentSpec, FragmentXTBReference


@dataclass(frozen=True)
class FragmentAnalyticResponse:
    """MO-energy and Mulliken shell-charge derivatives in the global frame."""

    orbital_energy_gradient_hartree_per_bohr: np.ndarray
    shell_atom_local: np.ndarray
    shell_labels: tuple[str, ...]
    shell_charge_gradient_electron_per_bohr: np.ndarray
    orbital_coefficient_gradient_per_bohr: np.ndarray
    orbital_centers_bohr: np.ndarray
    orbital_center_gradient_per_bohr: np.ndarray
    localized_orbital_energies_hartree: np.ndarray
    localized_orbital_energy_gradient_hartree_per_bohr: np.ndarray
    localized_orbital_fock_hartree: np.ndarray
    localized_orbital_fock_gradient_hartree_per_bohr: np.ndarray
    localized_orbital_coefficients: np.ndarray
    localized_orbital_coefficient_gradient_per_bohr: np.ndarray
    localized_orbital_centers_bohr: np.ndarray
    localized_orbital_center_gradient_per_bohr: np.ndarray


def canonical_orbital_centers_bohr(state: object) -> np.ndarray:
    """Return Mulliken-weighted centers indexed exactly like canonical MOs."""
    coefficients = np.asarray(state.coefficients, dtype=float)
    overlap_coefficients = np.asarray(state.overlap, dtype=float) @ coefficients
    atoms = np.asarray(state.ao_atom, dtype=int)
    coordinates = np.asarray(state.coordinates_bohr, dtype=float)
    populations = np.zeros((len(coordinates), coefficients.shape[1]))
    for atom in range(len(coordinates)):
        ao = np.flatnonzero(atoms == atom)
        populations[atom] = np.sum(coefficients[ao] * overlap_coefficients[ao], axis=0)
    return populations.T @ coordinates


def analytic_fragment_responses(
    reference: FragmentXTBReference,
    fragments: Sequence[FragmentSpec],
    atom_count: int,
    *,
    point_charge_coordinate_indices: Sequence[Sequence[int]] | None = None,
) -> tuple[FragmentAnalyticResponse, ...]:
    """Return analytic MO-energy and shell-charge response for each fragment.

    The stored calculator is reused so the CPSCF derivative kernels see the
    exact converged state and its resident integral/response context.
    """
    from matrix_gfn2.ground_state_response import (
        GroundStateDerivativeMatrices,
        solve_ground_state_coupled_response,
    )

    if len(reference.fragment_orbital_states) != len(fragments):
        raise FragmentNDOError("fragment states do not match the partition")
    if len(reference.fragment_calculators) != len(fragments):
        raise FragmentNDOError("fragment calculators were not retained for analytic response")
    if point_charge_coordinate_indices is None:
        point_charge_coordinate_indices = ((),) * len(fragments)
    if len(point_charge_coordinate_indices) != len(fragments):
        raise FragmentNDOError("point-charge coordinate maps must match the fragment count")
    results = []
    for fragment, calculator, state, point_indices in zip(
        fragments, reference.fragment_calculators,
        reference.fragment_orbital_states, point_charge_coordinate_indices, strict=True,
    ):
        if len(point_indices) != len(calculator.point_charges_electron):
            raise FragmentNDOError(
                f"point-charge coordinate map does not cover the embedding on {fragment.identifier}"
            )
        overlap = np.asarray(state.overlap, dtype=float)
        try:
            derivatives = calculator.ground_state_derivative_matrices(state)
            embedding = None
            if len(calculator.point_charges_electron):
                from matrix_gfn2.calculator import _point_charge_embedding

                embedding = _point_charge_embedding(
                    overlap,
                    derivatives.overlap_per_bohr,
                    state.ao_atom,
                    state.coordinates_bohr,
                    calculator.point_charge_coordinates_bohr,
                    calculator.point_charges_electron,
                )
                if embedding.hamiltonian_derivative_qm is None:
                    raise FragmentNDOError(
                        "embedded QM-nuclear Fock derivative was not produced"
                    )
                derivatives = GroundStateDerivativeMatrices(
                    derivatives.overlap_per_bohr,
                    derivatives.fock_hartree_per_bohr
                    + embedding.hamiltonian_derivative_qm,
                )
            coupled = solve_ground_state_coupled_response(
                state,
                derivatives,
                calculator.density_response_kernel(state),
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            raise FragmentNDOError(
                f"analytic GFN2 response failed for fragment {fragment.identifier}: {exc}"
            ) from exc
        ds = np.asarray(derivatives.overlap_per_bohr, dtype=float)
        dp = np.asarray(coupled.density_derivative, dtype=float)
        density = (
            np.asarray(state.coefficients)
            * (np.asarray(state.alpha_occupations) + np.asarray(state.beta_occupations))[None, :]
        ) @ np.asarray(state.coefficients).T
        ao_atom = np.asarray(state.ao_atom, dtype=int)
        ao_shell = np.asarray(state.ao_shell, dtype=str)
        keys = tuple(dict.fromkeys((int(atom), str(shell)) for atom, shell in zip(ao_atom, ao_shell, strict=True)))
        local_charge_gradient = np.zeros((len(keys), atom_count, 3))
        qm_charge_gradient = np.zeros((len(keys), len(fragment.atom_indices), 3))
        for shell_index, (local_atom, label) in enumerate(keys):
            orbitals = np.flatnonzero((ao_atom == local_atom) & (ao_shell == label))
            qm_charge_gradient[shell_index] = -np.einsum(
                "akij,ij->ak", dp[:, :, orbitals, :], overlap[orbitals, :]
            ) - np.einsum(
                "ij,akij->ak", density[orbitals, :], ds[:, :, orbitals, :]
            )
        local_charge_gradient[:, np.asarray(fragment.atom_indices), :] = qm_charge_gradient
        energy_gradient = np.zeros((state.nmo, atom_count, 3))
        fock_gradient = np.zeros((atom_count, 3, state.nao, state.nao))
        local_energy = np.asarray(coupled.orbital_energy_derivative, dtype=float)
        energy_gradient[:, np.asarray(fragment.atom_indices)] = np.moveaxis(local_energy, 2, 0)
        fock_gradient[np.asarray(fragment.atom_indices)] = np.asarray(
            coupled.fock_derivative, dtype=float
        )
        coefficient_gradient = np.zeros((state.nmo, state.nao, atom_count, 3))
        local_coefficients = np.asarray(coupled.coefficient_derivative, dtype=float)
        if local_coefficients.shape != (
            len(fragment.atom_indices), 3, state.nao, state.nmo
        ):
            raise FragmentNDOError("analytic MO coefficient response has incompatible dimensions")
        for local_atom, global_atom in enumerate(fragment.atom_indices):
            coefficient_gradient[:, :, global_atom, :] = np.transpose(
                local_coefficients[local_atom], (2, 1, 0)
            )
        # The canonical CPSCF response covers QM nuclei. External point
        # charges move the embedding Hamiltonian but have no overlap motion;
        # solve one analytic directional CPSCF problem for each charge axis.
        if point_indices:
            from matrix_gfn2.ground_state_response import solve_ground_state_directional_response

            if embedding is None:
                raise FragmentNDOError("point-charge response has no embedding derivatives")
            kernel = calculator.density_response_kernel(state)
            for point, global_coordinate in enumerate(point_indices):
                for axis in range(3):
                    directional = solve_ground_state_directional_response(
                        state,
                        np.zeros_like(overlap),
                        embedding.hamiltonian_derivative_point_charges[point, axis],
                        kernel,
                    )
                    energy_gradient[:, global_coordinate, axis] = directional.orbital_energy_derivative
                    fock_gradient[global_coordinate, axis] = directional.fock_derivative
                    coefficient_gradient[:, :, global_coordinate, axis] = directional.coefficient_derivative.T
                    for shell_index, (local_atom, label) in enumerate(keys):
                        orbitals = np.flatnonzero((ao_atom == local_atom) & (ao_shell == label))
                        local_charge_gradient[shell_index, global_coordinate, axis] = -np.einsum(
                            "ij,ij->", directional.density_derivative[orbitals, :], overlap[orbitals, :]
                        )
        # CPSCF determines the density response and therefore fixes only the
        # occupied--virtual part of the canonical MO connection.  The LMO
        # transform also needs the within-occupied and within-virtual gauge
        # response; it is the ordinary differentiated generalized
        # eigenproblem in those subspaces.  Omitting these rotations makes
        # localized coefficients depend on arbitrary eigensolver rotations.
        canonical = np.asarray(state.coefficients, dtype=float)
        orbital_energies = np.asarray(state.orbital_energies_hartree, dtype=float)
        for global_atom in range(atom_count):
            if global_atom in fragment.atom_indices:
                local_atom = fragment.atom_indices.index(global_atom)
                overlap_directions = ds[local_atom]
            else:
                overlap_directions = np.zeros((3, state.nao, state.nao))
            for axis in range(3):
                ds_mo = canonical.T @ overlap_directions[axis] @ canonical
                df_mo = canonical.T @ fock_gradient[global_atom, axis] @ canonical
                connection = -0.5 * ds_mo
                for left in range(state.nmo):
                    for right in range(left + 1, state.nmo):
                        gap = orbital_energies[right] - orbital_energies[left]
                        if abs(gap) <= 1.0e-8:
                            continue
                        rotation = (
                            df_mo[left, right]
                            - 0.5 * (orbital_energies[left] + orbital_energies[right])
                            * ds_mo[left, right]
                        ) / gap
                        connection[left, right] += rotation
                        connection[right, left] -= rotation
                coefficient_gradient[:, :, global_atom, axis] = (
                    canonical @ connection
                ).T
        global_charge_gradient = local_charge_gradient
        # Mulliken-weighted canonical MO centroids keep the coordinate, energy,
        # and CPSCF response indices identical. LMO centers remain available
        # separately for local channel screening.
        orbital_coefficients = np.asarray(state.coefficients, dtype=float)
        overlap_coefficients = overlap @ orbital_coefficients
        orbital_populations = np.zeros((len(fragment.atom_indices), state.nmo))
        for local_atom in range(len(fragment.atom_indices)):
            ao = np.flatnonzero(ao_atom == local_atom)
            orbital_populations[local_atom] = np.sum(
                orbital_coefficients[ao] * overlap_coefficients[ao], axis=0
            )
        local_coordinates = np.asarray(state.coordinates_bohr, dtype=float)
        orbital_centers = orbital_populations.T @ local_coordinates
        orbital_center_gradient = np.zeros((state.nmo, 3, 3 * atom_count))
        response_coefficients = coefficient_gradient
        for global_coordinate in range(atom_count):
            if global_coordinate in fragment.atom_indices:
                local_atom = fragment.atom_indices.index(global_coordinate)
                overlap_directions = ds[local_atom]
            else:
                overlap_directions = np.zeros((3, state.nao, state.nao))
            for axis in range(3):
                dcoefficients = response_coefficients[:, :, global_coordinate, axis].T
                d_overlap_coefficients = (
                    overlap @ dcoefficients
                    + overlap_directions[axis] @ orbital_coefficients
                )
                d_population = np.zeros_like(orbital_populations)
                for local_atom in range(len(fragment.atom_indices)):
                    ao = np.flatnonzero(ao_atom == local_atom)
                    d_population[local_atom] = np.sum(
                        dcoefficients[ao] * overlap_coefficients[ao]
                        + orbital_coefficients[ao] * d_overlap_coefficients[ao],
                        axis=0,
                    )
                d_center = d_population.T @ local_coordinates
                if global_coordinate in fragment.atom_indices:
                    local_atom = fragment.atom_indices.index(global_coordinate)
                    d_center[:, axis] += orbital_populations[local_atom]
                orbital_center_gradient[:, :, 3 * global_coordinate + axis] = d_center
        from matrix_gfn2.localized_molecular_orbitals import localize_molecular_orbitals

        local_overlap_derivative = np.zeros(
            (3 * atom_count, state.nao, state.nao), dtype=float
        )
        for local_atom, global_atom in enumerate(fragment.atom_indices):
            local_overlap_derivative[3 * global_atom:3 * global_atom + 3] = ds[local_atom]
        localized = localize_molecular_orbitals(
            state.coefficients,
            overlap,
            ao_atom,
            np.asarray(state.alpha_occupations) + np.asarray(state.beta_occupations),
            maximum_sweeps=12,
            coefficient_derivative=np.transpose(
                coefficient_gradient.reshape(state.nmo, state.nao, 3 * atom_count),
                (2, 1, 0),
            ),
            overlap_derivative=local_overlap_derivative,
        )
        if (localized.coefficient_derivative is None
                or localized.atom_population_derivative is None):
            raise FragmentNDOError("localized orbital response was not produced")
        localized_coefficients = localized.coefficients
        localized_coefficient_gradient = np.transpose(
            localized.coefficient_derivative, (2, 1, 0)
        )
        # The CT provider defines each localized energy from the canonical
        # eigenvalues and the canonical-to-localized rotation,
        # eps_loc[i] = sum_k eps[k] * T[k,i]**2. Differentiate that same
        # quantity explicitly. An expectation-value/Fock derivative is only
        # equivalent only when the converged generalized eigenproblem is exact.
        if localized.transform is None or localized.transform_derivative is None:
            raise FragmentNDOError("localized orbital energy response lacks its transform derivative")
        transform = np.asarray(localized.transform, dtype=float)
        transform_derivative = np.asarray(localized.transform_derivative, dtype=float)
        canonical_energies = np.asarray(state.orbital_energies_hartree, dtype=float)
        localized_energies = np.einsum(
            "k,ki->i", canonical_energies, transform**2, optimize=True
        )
        canonical_energy_gradient = energy_gradient.reshape(state.nmo, 3 * atom_count)
        localized_energy_gradient = (
            np.einsum(
                "kp,ki,ki->ip", canonical_energy_gradient, transform, transform,
                optimize=True,
            )
            + 2.0 * np.einsum(
                "k,pki,ki->ip", canonical_energies, transform_derivative,
                transform, optimize=True,
            )
        )
        localized_fock = transform.T @ (canonical_energies[:, None] * transform)
        localized_fock_gradient = (
            np.einsum(
                "pki,k,kj->ijp", transform_derivative, canonical_energies,
                transform, optimize=True,
            )
            + np.einsum(
                "ki,kp,kj->ijp", transform, canonical_energy_gradient,
                transform, optimize=True,
            )
            + np.einsum(
                "ki,k,pkj->ijp", transform, canonical_energies,
                transform_derivative, optimize=True,
            )
        )
        localized_populations = np.asarray(localized.atom_populations, dtype=float)
        population_sums = np.sum(localized_populations, axis=0)
        if np.any(population_sums <= 1.0e-12):
            raise FragmentNDOError("localized orbital has zero Mulliken population")
        localized_coordinates = np.asarray(state.coordinates_bohr, dtype=float)
        localized_center_numerator = localized_populations.T @ localized_coordinates
        localized_centers = localized_center_numerator / population_sums[:, None]
        localized_center_gradient = np.zeros((state.nmo, 3, 3 * atom_count))
        population_derivative = localized.atom_population_derivative
        for coordinate in range(3 * atom_count):
            dpop = population_derivative[:, :, coordinate]
            dsum = np.sum(dpop, axis=0)
            dnumerator = dpop.T @ localized_coordinates
            global_atom, axis = divmod(coordinate, 3)
            if global_atom in fragment.atom_indices:
                local_atom = fragment.atom_indices.index(global_atom)
                dnumerator[:, axis] += localized_populations[local_atom]
            localized_center_gradient[:, :, coordinate] = (
                (dnumerator * population_sums[:, None]
                 - localized_center_numerator * dsum[:, None])
                / population_sums[:, None] ** 2
            )
        results.append(FragmentAnalyticResponse(
            orbital_energy_gradient_hartree_per_bohr=energy_gradient.reshape(state.nmo, 3 * atom_count),
            shell_atom_local=np.asarray([item[0] for item in keys], dtype=int),
            shell_labels=tuple(item[1] for item in keys),
            shell_charge_gradient_electron_per_bohr=global_charge_gradient,
            orbital_coefficient_gradient_per_bohr=coefficient_gradient.reshape(
                state.nmo, state.nao, 3 * atom_count
            ),
            orbital_centers_bohr=orbital_centers,
            orbital_center_gradient_per_bohr=orbital_center_gradient,
            localized_orbital_energies_hartree=localized_energies,
            localized_orbital_energy_gradient_hartree_per_bohr=localized_energy_gradient.reshape(
                state.nmo, 3 * atom_count
            ),
            localized_orbital_fock_hartree=localized_fock,
            localized_orbital_fock_gradient_hartree_per_bohr=localized_fock_gradient,
            localized_orbital_coefficients=localized_coefficients,
            localized_orbital_coefficient_gradient_per_bohr=localized_coefficient_gradient.reshape(
                state.nmo, state.nao, 3 * atom_count
            ),
            localized_orbital_centers_bohr=localized_centers,
            localized_orbital_center_gradient_per_bohr=localized_center_gradient,
        ))
    return tuple(results)
