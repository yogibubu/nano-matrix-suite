from __future__ import annotations

import numpy as np
import pytest

from matrix_fragment_ndo import (
    FragmentNDOError,
    FragmentXTBReference,
    FrozenNDOInteraction,
    BondBasisParameters,
    FragmentSpec,
    NDOExcitation,
    evaluate_isolated_fragment_reference,
    evaluate_perturbative_correction,
    assemble_fragment_ndo_energy_gradient,
    adapt_bond_contraction,
    fragment_specs_from_oracle,
    solve_two_level_block,
    solve_bond_block,
    solve_bond_from_orbital_state,
    short_range_damped_single_excitation,
    gfn2_bond_basis_parameters,
    build_adapted_bond_orbital,
    frozen_shell_ndo_pair,
    evaluate_frozen_interfragment_ndo,
    InteractionCalibrationPoint,
    fit_interaction_scale,
    evaluate_interfragment_classical_terms,
    build_short_range_single_ct_excitations,
    analytic_fragment_responses,
    evaluate_fmm_interfragment_ndo,
)
from matrix_fragment_ndo.provider import _localized_block_ct_energy_gradient


def test_analytic_two_level_solution_matches_symmetric_eigensolver() -> None:
    for a, b, coupling in ((-0.8, 0.3, 0.12), (0.0, 0.0, -0.25), (0.5, -0.2, 0.0)):
        result = solve_two_level_block(a, b, coupling)
        hamiltonian = np.asarray(((a, coupling), (coupling, b)))
        np.testing.assert_allclose(result.eigenvalues_hartree, np.linalg.eigvalsh(hamiltonian))
        np.testing.assert_allclose(result.eigenvectors.T @ result.eigenvectors, np.eye(2), atol=1e-14)
        np.testing.assert_allclose(
            hamiltonian @ result.eigenvectors,
            result.eigenvectors * result.eigenvalues_hartree,
            atol=1e-14,
        )


def test_localized_ct_fock_block_response_is_analytic_and_rotation_invariant() -> None:
    donor = np.asarray(((-0.92, 0.035), (0.035, -0.71)))
    acceptor = np.asarray(((0.18, -0.025), (-0.025, 0.43)))
    overlap = np.asarray(((0.12, -0.04), (0.07, 0.09)))
    donor_gradient = np.asarray((
        ((0.011, -0.004), (-0.004, 0.008)),
        ((-0.003, 0.006), (0.006, 0.009)),
    ))
    acceptor_gradient = np.asarray((
        ((-0.007, 0.002), (0.002, 0.004)),
        ((0.005, -0.003), (-0.003, 0.006)),
    ))
    overlap_gradient = np.asarray((
        ((0.013, -0.002), (0.004, 0.008)),
        ((-0.005, 0.006), (0.009, -0.003)),
    ))
    energy, gradient, _, _ = _localized_block_ct_energy_gradient(
        donor, acceptor, overlap, donor_gradient, acceptor_gradient, overlap_gradient
    )
    step = 1.0e-6
    finite_difference = []
    for coordinate in range(2):
        plus = _localized_block_ct_energy_gradient(
            donor + step * donor_gradient[coordinate],
            acceptor + step * acceptor_gradient[coordinate],
            overlap + step * overlap_gradient[coordinate],
            donor_gradient, acceptor_gradient, overlap_gradient,
        )[0]
        minus = _localized_block_ct_energy_gradient(
            donor - step * donor_gradient[coordinate],
            acceptor - step * acceptor_gradient[coordinate],
            overlap - step * overlap_gradient[coordinate],
            donor_gradient, acceptor_gradient, overlap_gradient,
        )[0]
        finite_difference.append((plus - minus) / (2.0 * step))
    np.testing.assert_allclose(gradient, finite_difference, atol=2.0e-10, rtol=2.0e-8)

    angle_d, angle_a = 0.41, -0.73
    rotation_d = np.asarray(((np.cos(angle_d), -np.sin(angle_d)),
                             (np.sin(angle_d), np.cos(angle_d))))
    rotation_a = np.asarray(((np.cos(angle_a), -np.sin(angle_a)),
                             (np.sin(angle_a), np.cos(angle_a))))
    rotated = _localized_block_ct_energy_gradient(
        rotation_d.T @ donor @ rotation_d,
        rotation_a.T @ acceptor @ rotation_a,
        rotation_d.T @ overlap @ rotation_a,
        np.einsum("ia,pij,jb->pab", rotation_d, donor_gradient, rotation_d),
        np.einsum("ia,pij,jb->pab", rotation_a, acceptor_gradient, rotation_a),
        np.einsum("ia,pij,jb->pab", rotation_d, overlap_gradient, rotation_a),
    )
    assert rotated[0] == pytest.approx(energy, abs=2.0e-14)
    np.testing.assert_allclose(rotated[1], gradient, atol=2.0e-14, rtol=2.0e-13)


def test_perturbative_single_and_double_terms_return_analytic_gradient() -> None:
    # Coupling(x)=0.2+0.03x and gap(x)=1.4-0.02x at x=0.
    single = NDOExcitation(
        identifier="A-to-B",
        order=1,
        donor_fragments=(0,),
        acceptor_fragments=(1,),
        coupling_hartree=0.2,
        gap_hartree=1.4,
        coupling_gradient=np.asarray((0.03,)),
        gap_gradient=np.asarray((-0.02,)),
    )
    double = NDOExcitation(
        identifier="AB-double",
        order=2,
        donor_fragments=(0, 1),
        acceptor_fragments=(1, 0),
        coupling_hartree=0.05,
        gap_hartree=2.0,
        coupling_gradient=np.asarray((0.0,)),
        gap_gradient=np.asarray((0.0,)),
    )
    result = evaluate_perturbative_correction(
        (single, double), fragment_count=2, coordinate_count=1
    )
    h = 1.0e-6

    def energy(x: float) -> float:
        return -((0.2 + 0.03 * x) ** 2) / (1.4 - 0.02 * x) - 0.05**2 / 2.0

    finite_difference = (energy(h) - energy(-h)) / (2.0 * h)
    assert result.included_single_excitations == 1
    assert result.included_double_excitations == 1
    assert result.energy_hartree == pytest.approx(-0.2**2 / 1.4 - 0.05**2 / 2.0)
    assert result.gradient_hartree_per_bohr[0] == pytest.approx(finite_difference, abs=1e-11)


def test_single_excitation_cannot_transfer_charge_within_one_fragment() -> None:
    term = NDOExcitation(
        identifier="invalid-local-single",
        order=1,
        donor_fragments=(0,),
        acceptor_fragments=(0,),
        coupling_hartree=0.1,
        gap_hartree=1.0,
        coupling_gradient=np.zeros(1),
        gap_gradient=np.zeros(1),
    )
    with pytest.raises(FragmentNDOError, match="distinct fragments"):
        evaluate_perturbative_correction((term,), fragment_count=1, coordinate_count=1)


def test_short_range_ct_damping_and_analytic_gradient() -> None:
    raw = NDOExcitation("A-B", 1, (0,), (1,), 0.2, 1.4,
                        np.asarray((0.03,)), np.asarray((-0.02,)))
    distance, distance_derivative, radius = 2.0, 0.7, 1.3
    damped = short_range_damped_single_excitation(
        raw, distance, np.asarray((distance_derivative,)), radius
    )
    correction = evaluate_perturbative_correction(
        (damped,), fragment_count=2, coordinate_count=1
    )
    step = 1e-6

    def energy(x: float) -> float:
        r = distance + distance_derivative * x
        factor = np.exp(-((r / radius) ** 2))
        coupling = (0.2 + 0.03 * x) * factor
        gap = 1.4 - 0.02 * x
        return -coupling**2 / gap

    fd = (energy(step) - energy(-step)) / (2.0 * step)
    assert correction.gradient_hartree_per_bohr[0] == pytest.approx(fd, abs=1e-10)
    far = short_range_damped_single_excitation(
        raw, 8.0, np.asarray((1.0,)), radius
    )
    assert abs(far.coupling_hartree) < 1e-12


def test_adaptive_bond_basis_starts_from_gfn2_parameters() -> None:
    parameters = gfn2_bond_basis_parameters(1, "1s", (0.0, 0.0, 0.0))
    assert parameters.element == "H"
    assert len(parameters.primitive_exponents) == 3
    neutral = build_adapted_bond_orbital(parameters, (0.0, 0.0, 0.0), 0, 0.0)
    from matrix_gfn2.parameters import load_gfn2_parameters
    from matrix_gfn2.sto import slater_to_gaussians

    shell = load_gfn2_parameters().elements[1].shells[0]
    reference = slater_to_gaussians(
        shell.gaussian_count, 1, 0, shell.slater_exponent
    )
    np.testing.assert_allclose(
        [p.coefficient for p in neutral.gaussian.primitives],
        [p.coefficient for p in reference],
        atol=1e-14,
    )
    np.testing.assert_allclose(neutral.primitive_coefficient_derivative, 0.0)


def test_frozen_shell_ndo_provider_has_analytic_geometry_gradient() -> None:
    coords = np.asarray(((0.0, 0.0, 0.0), (2.3, 0.4, -0.1)))
    qa, qb = np.asarray((0.3, -0.1)), np.asarray((-0.2, 0.05))
    eta_a, eta_b = np.asarray((0.7, 0.5)), np.asarray((0.8, 0.6))
    energy, gradient = frozen_shell_ndo_pair(
        coords, np.asarray((0, 0)), qa, eta_a, np.asarray((1, 1)), qb, eta_b
    )
    step = 1.0e-6
    displaced = coords.copy()
    displaced[1, 0] += step
    plus = frozen_shell_ndo_pair(
        displaced, np.asarray((0, 0)), qa, eta_a, np.asarray((1, 1)), qb, eta_b
    )[0]
    displaced[1, 0] -= 2 * step
    minus = frozen_shell_ndo_pair(
        displaced, np.asarray((0, 0)), qa, eta_a, np.asarray((1, 1)), qb, eta_b
    )[0]
    assert np.isfinite(energy)
    assert gradient[1, 0] == pytest.approx((plus - minus) / (2 * step), abs=1e-10)


def test_real_fragment_states_feed_gfn2_gamma_ndo_provider() -> None:
    atoms = ("H", "H", "H", "H")
    coords = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0),
                         (3.0, 0.2, 0.0), (3.74, 0.2, 0.0)))
    fragments = (FragmentSpec("left", (0, 1)), FragmentSpec("right", (2, 3)))
    reference = evaluate_isolated_fragment_reference(atoms, coords, fragments)
    (interaction,) = evaluate_frozen_interfragment_ndo(atoms, coords, fragments, reference, cutoff_bohr=20.0)
    assert interaction.fragment_a == 0 and interaction.fragment_b == 1
    assert np.isfinite(interaction.energy_hartree)
    assert interaction.gradient_hartree_per_bohr.shape == (4, 3)
    np.testing.assert_allclose(interaction.gradient_hartree_per_bohr.sum(axis=0), 0.0, atol=1e-13)


def test_fmm_fragment_gamma_matches_untruncated_cross_fragment_reference() -> None:
    pytest.importorskip("fmm3dpy")
    from matrix_fragment_ndo import evaluate_frozen_interfragment_ndo

    atoms = ("O", "H", "H", "O", "H", "H")
    fragments = (FragmentSpec("A", (0, 1, 2)), FragmentSpec("B", (3, 4, 5)))
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    coordinates = np.vstack((monomer, monomer + np.asarray((3.5, 0.5, 0.0))))
    reference = evaluate_isolated_fragment_reference(atoms, coordinates, fragments)
    responses = analytic_fragment_responses(reference, fragments, len(atoms))
    exact, = evaluate_frozen_interfragment_ndo(
        atoms, coordinates, fragments, reference, cutoff_bohr=1000.0,
        response_states=responses,
    )
    fmm = evaluate_fmm_interfragment_ndo(
        atoms, coordinates, fragments, reference, response_states=responses,
        precision=1.0e-12, correction_cutoff_bohr=0.0,
        correction_opening_angle=0.2, correction_leaf_size=2,
    )
    assert abs(fmm.energy_hartree - exact.energy_hartree) <= max(
        fmm.hierarchical_correction_error_bound_hartree, 2.0e-10
    )
    np.testing.assert_allclose(
        fmm.gradient_hartree_per_bohr,
        exact.gradient_hartree_per_bohr,
        atol=2.0e-9,
    )
    refined = evaluate_fmm_interfragment_ndo(
        atoms, coordinates, fragments, reference, response_states=responses,
        precision=1.0e-12, correction_cutoff_bohr=0.0,
        correction_opening_angle=0.2, correction_leaf_size=2,
        exact_refinement_pairs=((0, 1),),
    )
    assert refined.energy_hartree == pytest.approx(exact.energy_hartree, abs=2.0e-12)
    np.testing.assert_allclose(
        refined.gradient_hartree_per_bohr,
        exact.gradient_hartree_per_bohr,
        atol=2.0e-11,
    )
    changed_partition = (FragmentSpec("all", (0, 1, 2, 3, 4, 5)),)
    with pytest.raises(FragmentNDOError, match="different fragment partition"):
        refined.add_exact_pair_correction(refined.exact_pair_corrections[0], changed_partition)


def test_local_fragment_pair_graph_filters_by_cutoff_and_reports_fill() -> None:
    from matrix_fragment_ndo import build_fragment_pair_graph

    fragments = (FragmentSpec("A", (0, 1)), FragmentSpec("B", (2, 3)))
    coordinates_bohr = np.asarray(((0, 0, 0), (0.7, 0, 0), (2, 0, 0), (8, 0, 0)))
    graph = build_fragment_pair_graph(coordinates_bohr, fragments, cutoff_bohr=1.5)
    assert graph.report.possible_cross_fragment_pairs == 4
    assert graph.report.active_cross_fragment_pairs == 1
    assert graph.report.active_fragment_pairs == 1
    assert graph.report.cross_fragment_fill_fraction == pytest.approx(0.25)
    assert graph.atom_pairs_by_fragment[(0, 1)] == ((1, 2),)


def test_calibration_uses_train_points_and_reports_holdout() -> None:
    fit = fit_interaction_scale((
        InteractionCalibrationPoint("train-a", -2.0, -1.0),
        InteractionCalibrationPoint("train-b", -4.0, -2.0),
        InteractionCalibrationPoint("holdout", -3.0, -1.0, "validation"),
    ))
    assert fit.scale == pytest.approx(2.0)
    assert fit.training_rmse_hartree == pytest.approx(0.0, abs=1e-14)
    assert fit.validation_rmse_hartree == pytest.approx(1.0)
    with pytest.raises(FragmentNDOError, match="exceeds allowed"):
        fit_interaction_scale(
            (InteractionCalibrationPoint("train", -2.0, -1.0),),
            maximum_relative_adjustment=0.1,
        )


def test_gfn2_repulsion_and_d4_cross_terms_have_analytic_frozen_charge_gradient() -> None:
    atoms = ("O", "H", "H", "O", "H", "H")
    fragments = (FragmentSpec("A", (0, 1, 2)), FragmentSpec("B", (3, 4, 5)))
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    coords = np.vstack((monomer, monomer + np.asarray((3.5, 0.5, 0.0))))
    reference = evaluate_isolated_fragment_reference(atoms, coords, fragments)
    result = evaluate_interfragment_classical_terms(atoms, coords, fragments, reference, cutoff_bohr=20.0)
    assert result.sparsity.active_cross_fragment_pairs == 9
    assert result.sparsity.possible_cross_fragment_pairs == 9
    assert result.d4_omitted_energy_bound_hartree >= 0.0
    assert result.coordination_omitted_bound >= 0.0
    result_half_d4 = evaluate_interfragment_classical_terms(
        atoms, coords, fragments, reference, cutoff_bohr=20.0, d4_scale=0.5
    )
    result_no_d4 = evaluate_interfragment_classical_terms(
        atoms, coords, fragments, reference, cutoff_bohr=20.0, d4_scale=0.0
    )
    d4_energy = sum(term.energy_hartree for term in result.dispersion)
    half_d4_energy = sum(term.energy_hartree for term in result_half_d4.dispersion)
    assert result.d4_scale == pytest.approx(1.0)
    assert result_half_d4.d4_scale == pytest.approx(0.5)
    assert half_d4_energy == pytest.approx(0.5 * d4_energy, abs=1e-14)
    assert sum(term.energy_hartree for term in result_no_d4.dispersion) == pytest.approx(0.0, abs=1e-14)
    np.testing.assert_allclose(
        result_half_d4.gradient_hartree_per_bohr - result_no_d4.gradient_hartree_per_bohr,
        0.5 * (result.gradient_hartree_per_bohr - result_no_d4.gradient_hartree_per_bohr),
        atol=1e-12,
    )
    gradient = result.gradient_hartree_per_bohr
    step = 1.0e-3
    plus = coords.copy()
    minus = coords.copy()
    plus[3, 0] += step * 0.529177210903
    minus[3, 0] -= step * 0.529177210903
    reference_plus = evaluate_isolated_fragment_reference(atoms, plus, fragments)
    reference_minus = evaluate_isolated_fragment_reference(atoms, minus, fragments)
    e_plus = evaluate_interfragment_classical_terms(atoms, plus, fragments, reference_plus, cutoff_bohr=20.0).energy_hartree
    e_minus = evaluate_interfragment_classical_terms(atoms, minus, fragments, reference_minus, cutoff_bohr=20.0).energy_hartree
    assert gradient[3, 0] == pytest.approx((e_plus - e_minus) / (2 * step), abs=2e-5)


def test_gfn2_fragment_orbitals_build_short_range_ct_with_analytic_coupling_gradient() -> None:
    atoms = ("H", "H", "H", "H")
    fragments = (FragmentSpec("A", (0, 1)), FragmentSpec("B", (2, 3)))
    coords = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0),
                         (3.2, 0.5, 0.0), (3.94, 0.5, 0.0)))
    reference = evaluate_isolated_fragment_reference(atoms, coords, fragments)
    states = reference.fragment_orbital_states
    ncoord = coords.size
    zero_energy_gradients = tuple(np.zeros((state.nmo, ncoord)) for state in states)
    coords_bohr = coords / 0.529177210903

    def correction(geometry: np.ndarray):
        excitations = build_short_range_single_ct_excitations(
            fragments, states, geometry, range_bohr=2.0, cutoff_bohr=20.0,
            ct_cutoff_bohr=20.0,
            orbital_energy_gradients=zero_energy_gradients,
        )
        return evaluate_perturbative_correction(
            excitations, fragment_count=2, coordinate_count=ncoord
        )

    base = correction(coords_bohr)
    assert base.included_single_excitations > 0
    step = 1e-6
    plus = coords_bohr.copy()
    minus = coords_bohr.copy()
    plus[2, 0] += step
    minus[2, 0] -= step
    finite_difference = (correction(plus).energy_hartree - correction(minus).energy_hartree) / (2 * step)
    assert base.gradient_hartree_per_bohr[6] == pytest.approx(finite_difference, abs=2e-9)


def test_default_ct_neighbor_cutoff_retains_close_water_dimer_couplings() -> None:
    atoms = ("O", "H", "H", "O", "H", "H")
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239, 0.927, 0.0)))
    coordinates = np.vstack((monomer, monomer + np.asarray((2.9, 0.5, 0.0))))
    fragments = (FragmentSpec("A", (0, 1, 2)), FragmentSpec("B", (3, 4, 5)))
    reference = evaluate_isolated_fragment_reference(atoms, coordinates, fragments)
    responses = analytic_fragment_responses(reference, fragments, len(atoms))
    energy_gradients = tuple(x.orbital_energy_gradient_hartree_per_bohr for x in responses)

    def evaluate(ct_cutoff_bohr=None):
        excitations = build_short_range_single_ct_excitations(
            fragments,
            reference.fragment_orbital_states,
            coordinates / 0.529177210903,
            range_bohr=4.0,
            cutoff_bohr=20.0,
            ct_cutoff_bohr=ct_cutoff_bohr,
            orbital_energy_gradients=energy_gradients,
        )
        result = evaluate_perturbative_correction(
            excitations, fragment_count=2, coordinate_count=coordinates.size
        )
        return excitations, result

    local_excitations, local = evaluate()
    full_excitations, full = evaluate(20.0)
    assert len(local_excitations) == len(full_excitations) == 16
    assert local.energy_hartree == pytest.approx(full.energy_hartree, abs=1.0e-14)
    assert local.gradient_hartree_per_bohr == pytest.approx(
        full.gradient_hartree_per_bohr, abs=1.0e-12
    )


def test_ct_centroid_screening_requires_explicit_localized_center_data() -> None:
    atoms = ("O", "H", "H", "O", "H", "H")
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239, 0.927, 0.0)))
    coordinates = np.vstack((monomer, monomer + np.asarray((2.9, 0.5, 0.0))))
    fragments = (FragmentSpec("A", (0, 1, 2)), FragmentSpec("B", (3, 4, 5)))
    reference = evaluate_isolated_fragment_reference(atoms, coordinates, fragments)
    states = reference.fragment_orbital_states
    assert reference.localized_orbital_centers_bohr is not None
    assert reference.localized_orbital_transforms is not None
    for state, transform in zip(states, reference.localized_orbital_transforms, strict=True):
        occupations = state.alpha_occupations + state.beta_occupations
        assert transform.T @ transform == pytest.approx(np.eye(state.nmo), abs=1.0e-8)
        assert transform.T @ (occupations[:, None] * transform) == pytest.approx(
            np.diag(occupations), abs=1.0e-8
        )
    derivatives = tuple(np.zeros((state.nmo, coordinates.size)) for state in states)
    kwargs = dict(
        fragments=fragments,
        orbital_states=states,
        coordinates_bohr=coordinates / 0.529177210903,
        range_bohr=4.0,
        cutoff_bohr=20.0,
        ct_cutoff_bohr=8.0,
        orbital_energy_gradients=derivatives,
    )
    unlocalized = build_short_range_single_ct_excitations(**kwargs)
    localized = build_short_range_single_ct_excitations(
        **kwargs, fragment_reference=reference
    )
    assert len(unlocalized) == 16
    assert 0 < len(localized) <= len(unlocalized)


def test_ct_cutoff_filters_localized_orbital_channels_and_is_refinable() -> None:
    atoms = ("O", "H", "H", "O", "H", "H")
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239, 0.927, 0.0)))
    coordinates = np.vstack((monomer, monomer + np.asarray((2.9, 0.5, 0.0))))
    fragments = (FragmentSpec("A", (0, 1, 2)), FragmentSpec("B", (3, 4, 5)))
    reference = evaluate_isolated_fragment_reference(atoms, coordinates, fragments)
    responses = analytic_fragment_responses(reference, fragments, len(atoms))
    centers = [
        np.tile(coordinates[np.asarray(fragment.atom_indices)].mean(axis=0) / 0.529177210903,
                (state.nmo, 1))
        for fragment, state in zip(fragments, reference.fragment_orbital_states, strict=True)
    ]
    acceptor_state = reference.fragment_orbital_states[1]
    occupation = np.asarray(acceptor_state.alpha_occupations) + np.asarray(acceptor_state.beta_occupations)
    virtual = np.flatnonzero(occupation < 2.0 - 1.0e-8)
    centers[1][virtual[0], 0] += 9.0
    energy_gradients = tuple(x.orbital_energy_gradient_hartree_per_bohr for x in responses)

    def count(cutoff):
        excitations = build_short_range_single_ct_excitations(
            fragments,
            reference.fragment_orbital_states,
            coordinates / 0.529177210903,
            range_bohr=4.0,
            cutoff_bohr=20.0,
            ct_cutoff_bohr=cutoff,
            orbital_centers_bohr=centers,
            orbital_energy_gradients=energy_gradients,
        )
        return len(excitations)

    assert count(8.0) == 8
    assert count(20.0) == 16


def test_rank_pruned_ct_integrals_are_additively_refined_and_differentiable() -> None:
    atoms = ("O", "H", "H", "O", "H", "H")
    fragments = (FragmentSpec("A", (0, 1, 2)), FragmentSpec("B", (3, 4, 5)))
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    coordinates = np.vstack((monomer, monomer + np.asarray((3.5, 0.5, 0.0))))
    reference = evaluate_isolated_fragment_reference(atoms, coordinates, fragments)
    states = reference.fragment_orbital_states
    coordinate_count = coordinates.size
    zero_energy_gradients = tuple(np.zeros((state.nmo, coordinate_count)) for state in states)
    coordinates_bohr = coordinates / 0.529177210903

    def correction(geometry, max_aos):
        excitations, report = build_short_range_single_ct_excitations(
            fragments, states, geometry, range_bohr=4.0, cutoff_bohr=20.0,
            orbital_energy_gradients=zero_energy_gradients,
            max_aos_per_orbital=max_aos, return_work_report=True,
        )
        value = evaluate_perturbative_correction(
            excitations, fragment_count=len(fragments), coordinate_count=coordinate_count
        )
        return value, report

    approximate, report = correction(coordinates_bohr, 1)
    full, full_report = correction(coordinates_bohr, None)
    assert report.evaluated_contracted_overlaps < report.possible_local_ao_pairs
    assert full_report.evaluated_contracted_overlaps == full_report.possible_local_ao_pairs
    assert approximate.energy_hartree != pytest.approx(full.energy_hartree, abs=1.0e-12)
    step = 1.0e-6
    plus, minus = coordinates_bohr.copy(), coordinates_bohr.copy()
    plus[3, 0] += step
    minus[3, 0] -= step
    finite_difference = (
        correction(plus, 1)[0].energy_hartree
        - correction(minus, 1)[0].energy_hartree
    ) / (2.0 * step)
    assert approximate.gradient_hartree_per_bohr[9] == pytest.approx(
        finite_difference, abs=2.0e-9
    )


def test_fragment_analytic_orbital_and_shell_charge_responses_match_finite_difference() -> None:
    atoms = ("O", "H", "H")
    fragments = (FragmentSpec("water", (0, 1, 2)),)
    coords = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    reference = evaluate_isolated_fragment_reference(atoms, coords, fragments)
    response = analytic_fragment_responses(reference, fragments, len(atoms))[0]
    step_angstrom = 1.0e-3
    displaced = []
    from matrix_fragment_ndo.provider import fragment_shell_state

    for sign in (-1.0, 1.0):
        geometry = coords.copy()
        geometry[1, 0] += sign * step_angstrom
        trial = evaluate_isolated_fragment_reference(atoms, geometry, fragments)
        state = trial.fragment_orbital_states[0]
        shell_state = fragment_shell_state(state, (0, 1, 2))
        displaced.append((state.orbital_energies_hartree, shell_state.shell_charges_electron))
    step_bohr = step_angstrom / 0.529177210903
    energy_fd = (displaced[1][0] - displaced[0][0]) / (2 * step_bohr)
    charge_fd = (displaced[1][1] - displaced[0][1]) / (2 * step_bohr)
    np.testing.assert_allclose(
        response.orbital_energy_gradient_hartree_per_bohr[:, 3], energy_fd,
        atol=2.0e-5, rtol=5.0e-4,
    )
    np.testing.assert_allclose(
        response.shell_charge_gradient_electron_per_bohr[:, 1, 0], charge_fd,
        atol=8.0e-5, rtol=5.0e-4,
    )


def test_localized_orbital_energy_response_conserves_total_fragment_energy() -> None:
    atoms = ("O", "H", "H")
    fragments = (FragmentSpec("water", (0, 1, 2)),)
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    reference = evaluate_isolated_fragment_reference(atoms, coordinates, fragments)
    response = analytic_fragment_responses(reference, fragments, len(atoms))[0]
    state = reference.fragment_orbital_states[0]
    np.testing.assert_allclose(
        np.sum(response.localized_orbital_energies_hartree),
        np.sum(state.orbital_energies_hartree),
        atol=2.0e-10,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        np.sum(response.localized_orbital_energy_gradient_hartree_per_bohr, axis=0),
        np.sum(response.orbital_energy_gradient_hartree_per_bohr, axis=0),
        atol=2.0e-8,
        rtol=1.0e-10,
    )


def test_embedded_fragment_orbital_response_includes_qm_nuclear_embedding_derivative() -> None:
    from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

    atoms = ("O", "H", "H")
    fragments = (FragmentSpec("water", (0, 1, 2)),)
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    point_coordinates = np.asarray(((3.2, 1.1, 0.4),))
    point_charges = np.asarray((0.25,))
    point_indices = ((3,),)

    def evaluate(geometry):
        return evaluate_isolated_fragment_reference(
            atoms,
            geometry,
            fragments,
            point_charge_coordinates_angstrom=(point_coordinates,),
            point_charges_electron=(point_charges,),
            point_charge_coordinate_indices=point_indices,
        )

    reference = evaluate(coordinates)
    response = analytic_fragment_responses(
        reference, fragments, 4, point_charge_coordinate_indices=point_indices
    )[0]
    step_angstrom = 1.0e-4
    displaced_energies = []
    for sign in (-1.0, 1.0):
        geometry = coordinates.copy()
        geometry[1, 0] += sign * step_angstrom
        trial = evaluate(geometry)
        state = trial.fragment_orbital_states[0]
        transform = trial.localized_orbital_transforms[0]
        displaced_energies.append(
            np.sum(state.orbital_energies_hartree[:, None] * transform**2, axis=0)
        )
    finite_difference = (displaced_energies[1] - displaced_energies[0]) / (
        2.0 * step_angstrom * ANGSTROM_TO_BOHR
    )
    np.testing.assert_allclose(
        response.localized_orbital_energy_gradient_hartree_per_bohr[:, 3],
        finite_difference,
        atol=8.0e-6,
        rtol=5.0e-4,
    )


def test_short_range_ct_gradient_uses_analytic_fragment_eigenvalue_response() -> None:
    from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

    atoms = ("O", "H", "H", "O", "H", "H")
    fragments = (FragmentSpec("A", (0, 1, 2)), FragmentSpec("B", (3, 4, 5)))
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    coords = np.vstack((monomer, monomer + np.asarray((3.5, 0.5, 0.0))))
    ncoord = coords.size

    def correction(geometry: np.ndarray):
        reference = evaluate_isolated_fragment_reference(atoms, geometry, fragments)
        responses = analytic_fragment_responses(reference, fragments, len(atoms))
        excitations = build_short_range_single_ct_excitations(
            fragments,
            reference.fragment_orbital_states,
            geometry * ANGSTROM_TO_BOHR,
            range_bohr=4.0,
            cutoff_bohr=20.0,
            fragment_reference=reference,
            orbital_energy_gradients=tuple(
                result.orbital_energy_gradient_hartree_per_bohr for result in responses
            ),
        )
        return evaluate_perturbative_correction(
            excitations, fragment_count=2, coordinate_count=ncoord
        )

    base = correction(coords)
    step_bohr = 2.0e-3
    plus, minus = coords.copy(), coords.copy()
    plus[3, 0] += step_bohr / ANGSTROM_TO_BOHR
    minus[3, 0] -= step_bohr / ANGSTROM_TO_BOHR
    finite_difference = (
        correction(plus).energy_hartree - correction(minus).energy_hartree
    ) / (2.0 * step_bohr)
    assert base.gradient_hartree_per_bohr[9] == pytest.approx(finite_difference, abs=3.0e-6)


def test_covalent_h2_fragment_ct_gradient_includes_mo_coefficient_response() -> None:
    from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

    atoms = ("H",) * 4
    fragments = (
        FragmentSpec("left-H2", (0, 1)),
        FragmentSpec("right-H2", (2, 3)),
    )
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0),
                              (1.48, 0.0, 0.0), (2.22, 0.0, 0.0)))

    def correction(geometry):
        reference = evaluate_isolated_fragment_reference(atoms, geometry, fragments)
        responses = analytic_fragment_responses(reference, fragments, len(atoms))
        excitations = build_short_range_single_ct_excitations(
            fragments,
            reference.fragment_orbital_states,
            geometry * ANGSTROM_TO_BOHR,
            range_bohr=3.0,
            cutoff_bohr=1.0e3,
            ct_cutoff_bohr=1.0e3,
            fragment_reference=reference,
            orbital_energy_gradients=tuple(
                item.orbital_energy_gradient_hartree_per_bohr for item in responses
            ),
            orbital_coefficient_gradients=tuple(
                item.orbital_coefficient_gradient_per_bohr for item in responses
            ),
        )
        return evaluate_perturbative_correction(
            excitations, fragment_count=2, coordinate_count=geometry.size
        )

    analytic = correction(coordinates)
    step = 1.0e-5
    plus, minus = coordinates.copy(), coordinates.copy()
    plus[1, 0] += step
    minus[1, 0] -= step
    finite_difference = (
        correction(plus).energy_hartree - correction(minus).energy_hartree
    ) / (2.0 * step * ANGSTROM_TO_BOHR)
    assert analytic.gradient_hartree_per_bohr[3] == pytest.approx(
        finite_difference, abs=2.0e-8
    )


def test_isolated_fragment_reference_conserves_fragment_charges_and_scatters_gradient() -> None:
    calls: list[tuple[tuple[str, ...], int, np.ndarray]] = []

    class Result:
        converged = True
        orbital_state = object()

        def __init__(self, energy: float, gradient: np.ndarray) -> None:
            self.energy_hartree = energy
            self.gradient_hartree_per_bohr = gradient

    class FakeCalculator:
        def __init__(self, atoms: tuple[str, ...], *, charge: int, multiplicity: int,
                     temperature_kelvin: float) -> None:
            self.atoms = atoms
            self.charge = charge
            assert multiplicity == 1
            assert temperature_kelvin == 0.0

        def evaluate(self, coordinates: np.ndarray, *, retain_orbitals: bool,
                     compute_bond_orders: bool) -> Result:
            assert retain_orbitals and not compute_bond_orders
            calls.append((self.atoms, self.charge, coordinates.copy()))
            return Result(float(len(self.atoms)), np.full_like(coordinates, self.charge + 1.0))

    coords = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)))
    fragments = (
        FragmentSpec("left", (0, 1), charge=1),
        FragmentSpec("right", (2,), charge=-1),
    )
    result = evaluate_isolated_fragment_reference(
        ("H", "H", "H"), coords, fragments, calculator_factory=FakeCalculator
    )
    assert result.energy_hartree == 3.0
    assert len(calls) == 2
    assert calls[0][1] == 1 and calls[1][1] == -1
    np.testing.assert_array_equal(result.gradient_hartree_per_bohr[0], (2.0, 2.0, 2.0))
    np.testing.assert_array_equal(result.gradient_hartree_per_bohr[2], (0.0, 0.0, 0.0))
    assert len(result.fragment_orbital_states) == 2


def test_oracle_fragment_records_are_converted_from_one_based_indices() -> None:
    class Record:
        identifier = "F001"
        atoms = (1, 3)
        charge = -1
        multiplicity = 2

    (fragment,) = fragment_specs_from_oracle((Record(),))
    assert fragment == FragmentSpec("F001", (0, 2), charge=-1, multiplicity=2)


def test_energy_gradient_assembly_keeps_model_components_separate() -> None:
    reference = FragmentXTBReference(
        energy_hartree=-1.0,
        gradient_hartree_per_bohr=np.zeros((2, 3)),
        fragment_energies_hartree=(-0.5, -0.5),
        fragment_orbital_states=(object(), object()),
    )
    correction = evaluate_perturbative_correction(
        (NDOExcitation("A-B", 1, (0,), (1,), 0.1, 1.0, np.zeros(6), np.zeros(6)),),
        fragment_count=2,
        coordinate_count=6,
    )
    result = assemble_fragment_ndo_energy_gradient(
        reference,
        (FrozenNDOInteraction("electrostatic-A-B", 0, 1, -0.2, np.ones((2, 3))),),
        correction,
        fragment_count=2,
    )
    assert result.intrafragment_xtb_hartree == -1.0
    assert result.frozen_interfragment_ndo_hartree == -0.2
    assert result.single_ct_hartree == pytest.approx(-0.01)
    assert result.energy_hartree == pytest.approx(-1.21)
    np.testing.assert_array_equal(result.gradient_hartree_per_bohr, np.ones((2, 3)))


def test_real_gfn2_calculators_supply_independent_h2_fragment_references() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.74, 0.0, 0.0), (5.0, 0.0, 0.0), (5.74, 0.0, 0.0))
    )
    result = evaluate_isolated_fragment_reference(
        ("H", "H", "H", "H"),
        coordinates,
        (FragmentSpec("left-H2", (0, 1)), FragmentSpec("right-H2", (2, 3))),
    )
    assert np.isfinite(result.energy_hartree)
    assert result.gradient_hartree_per_bohr.shape == (4, 3)
    assert all(state is not None for state in result.fragment_orbital_states)
    assert len(result.fragment_energies_hartree) == 2


@pytest.mark.parametrize(
    ("system", "energy_a", "energy_b", "coupling", "overlap", "charge_sign"),
    (
        ("H2", -0.5, -0.5, -0.3, 0.10, 0),
        ("HF", -0.5, -1.5, -0.3, 0.05, 1),
        ("CO", -0.8, -1.4, -0.4, 0.10, 1),
    ),
)
def test_bond_block_population_and_charge_adaptive_basis(
    system: str,
    energy_a: float,
    energy_b: float,
    coupling: float,
    overlap: float,
    charge_sign: int,
) -> None:
    del system  # Labels identify the controls; parameters here test the algebra only.
    result = solve_bond_block(energy_a, energy_b, coupling, overlap)
    hamiltonian = np.asarray(((energy_a, coupling), (coupling, energy_b)))
    metric = np.asarray(((1.0, overlap), (overlap, 1.0)))
    expected = np.sort(np.linalg.eigvals(np.linalg.solve(metric, hamiltonian)).real)
    np.testing.assert_allclose(result.eigenvalues_hartree, expected, atol=1e-13)
    assert result.bond_charges.sum() == pytest.approx(0.0, abs=1e-13)
    if charge_sign == 0:
        np.testing.assert_allclose(result.bond_charges, (0.0, 0.0), atol=1e-13)
    else:
        assert result.bond_charges[0] > 0.0
        assert result.bond_charges[1] < 0.0

    parameters = BondBasisParameters(
        element="H" if charge_sign == 0 else "A",
        shell="s",
        primitive_exponents=(2.0, 0.5),
        base_coefficients=(0.8, 0.6),
        charge_response=(0.1, -0.1),
        primitive_overlap=((1.0, 0.2), (0.2, 1.0)),
    )
    adapted = adapt_bond_contraction(parameters, float(result.bond_charges[0]))
    if charge_sign == 0:
        zero_charge = adapt_bond_contraction(parameters, 0.0)
        np.testing.assert_allclose(adapted.coefficients, zero_charge.coefficients, atol=1e-14)
    else:
        assert not np.allclose(adapted.coefficients,
                               adapt_bond_contraction(parameters, 0.0).coefficients)
    step = 1e-6
    finite_difference = (
        adapt_bond_contraction(parameters, result.bond_charges[0] + step).coefficients
        - adapt_bond_contraction(parameters, result.bond_charges[0] - step).coefficients
    ) / (2.0 * step)
    np.testing.assert_allclose(adapted.derivative_wrt_bond_charge, finite_difference, atol=1e-9)


@pytest.mark.parametrize(
    ("atoms", "distance", "shell_a", "shell_b", "expect_polarization"),
    (
        (("H", "H"), 0.74, "1s", "1s", False),
        (("H", "F"), 0.92, "1s", "2p", True),
        (("C", "O"), 1.13, "2p", "2p", True),
    ),
)
def test_bond_charge_seed_from_real_gfn2_diatomic_states(
    atoms: tuple[str, str],
    distance: float,
    shell_a: str,
    shell_b: str,
    expect_polarization: bool,
) -> None:
    from matrix_gfn2 import GFN2Calculator

    coordinates = np.asarray(((0.0, 0.0, 0.0), (distance, 0.0, 0.0)))
    result = GFN2Calculator(atoms, temperature_kelvin=0.0).evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=True
    )
    assert result.converged and result.orbital_state is not None
    bond = solve_bond_from_orbital_state(
        result.orbital_state, 0, shell_a, 1, shell_b
    )
    charges = bond.solution.bond_charges
    assert charges.sum() == pytest.approx(0.0, abs=1e-12)
    if expect_polarization:
        assert charges[0] > 0.0 and charges[1] < 0.0
    else:
        np.testing.assert_allclose(charges, (0.0, 0.0), atol=1e-12)
    parameters = BondBasisParameters(
        element=atoms[0],
        shell=shell_a,
        primitive_exponents=(2.0, 0.5),
        base_coefficients=(0.8, 0.6),
        charge_response=(0.1, -0.1),
        primitive_overlap=((1.0, 0.2), (0.2, 1.0)),
    )
    adapted = adapt_bond_contraction(parameters, float(charges[0]))
    neutral = adapt_bond_contraction(parameters, 0.0)
    if expect_polarization:
        assert not np.allclose(adapted.coefficients, neutral.coefficients)
    else:
        np.testing.assert_allclose(adapted.coefficients, neutral.coefficients, atol=1e-14)
