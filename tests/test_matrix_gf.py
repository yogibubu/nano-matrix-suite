from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_gaussian import hessian_input_from_gaussian_fchk
from matrix_gf import (
    BOHR_TO_ANGSTROM,
    GFAdaptiveCoordinateMetadata,
    GFAdaptiveObjectiveWeights,
    GFAdaptiveStoppingCriteria,
    adaptive_convergence_scan,
    adaptive_multilevel_refinement,
    apply_empirical_diagonal_scaling,
    coordinate_primitive_class_labels,
    format_gf_scaling_preview,
    diagonal_high_level_scaling,
    delocalized_internal_basis_from_b_matrix,
    fit_empirical_diagonal_scaling_factors,
    force_constants_from_external_derivatives,
    force_constants_from_scan_acquisition_plan,
    frequency_error_metrics,
    gf_from_acquired_force_constants_and_xyzin,
    gf_scaling_preview_from_xyzin,
    gf_from_cartesian_hessian_and_gic_b_matrix,
    large_amplitude_analysis_from_gf_matrices,
    iterative_diagonal_rescaling_validation,
    LargeAmplitudeTopologyContext,
    mode_first_sonic_coupling_selection,
    cartesian_normal_modes_from_hessian,
    cartesian_normal_modes_from_sonic_hessian,
    nonbonded_cartesian_hessian_correction,
    one_term_fourier_bootstrap,
    pulay_scaling_factors,
    pulay_scaling_preview,
    mode_overlap_diagnostics,
    plan_gf_l1_scan_acquisition,
    rank_adaptive_couplings,
    read_gf_ped_section,
    reconstruct_force_constants_with_acquired_offdiagonals,
    run_xyzin_gf_report_from_fchk,
    GFFiniteDifferenceStepEstimate,
    select_energy_second_derivative_step,
    select_finite_difference_step,
    selective_primitive_component_scaling,
    sonic_reactive_modes,
    solve_wilson_gf,
    validate_adaptive_refinement,
    write_csv_tables,
    write_gf_ped_section_from_report,
)
from matrix_smith import write_gicforge_build_sections
from matrix_smith import (
    CV_RADIAL_BOND_CLASS_DELTA_MILLIANGSTROM,
    CV_RADIAL_RADIUS_AWARE_PERIOD_LINE,
    cv_radial_bond_class_delta_milliangstrom,
    cv_radial_bond_delta_angstrom,
    cv_radial_posterior_amplitude_milliangstrom,
    cv_radial_radius_aware_alpha_milliangstrom,
)


ROOT = Path(__file__).resolve().parents[1]
MOLECULES = ROOT / "tests" / "fixtures" / "test_molecules" / "molecules"
GF_FIXTURES = ROOT / "tests" / "fixtures" / "gf"


def test_wilson_gf_solver_matches_diagonal_reference():
    result = solve_wilson_gf(
        np.diag([4.0, 9.0]),
        np.eye(2),
        scale_to_cm=False,
    )

    assert result.eigenvalues.tolist() == [4.0, 9.0]
    assert result.frequencies_cm.tolist() == [2.0, 3.0]


def test_wilson_gf_scaling_works_without_accessing_lazy_reexports():
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM

    result = solve_wilson_gf(np.diag([4.0, 9.0]), np.eye(2), scale_to_cm=True)
    assert result.frequencies_cm == pytest.approx(np.array([2.0, 3.0]) * HESSIAN_EIGENVALUE_TO_CM)


def test_reactive_modes_preserve_conserved_rows_and_diagonalize_reactive_block():
    force_constants = np.asarray(
        [
            [4.0, 0.2, 0.6, -0.3],
            [0.2, 3.0, -0.4, 0.5],
            [0.6, -0.4, -1.0, 0.8],
            [-0.3, 0.5, 0.8, 2.0],
        ]
    )
    g_matrix = np.asarray(
        [
            [1.2, 0.1, 0.0, 0.0],
            [0.1, 0.9, 0.0, 0.0],
            [0.0, 0.0, 1.5, 0.2],
            [0.0, 0.0, 0.2, 0.8],
        ]
    )

    result = sonic_reactive_modes(force_constants, g_matrix, 2)
    transformed = result.sonic_from_modes.T @ force_constants @ result.sonic_from_modes
    kinetic = np.linalg.inv(g_matrix)[2:, 2:]

    np.testing.assert_allclose(result.sonic_from_modes[:2, :2], np.eye(2))
    np.testing.assert_allclose(result.sonic_from_modes[:2, 2:], 0.0)
    np.testing.assert_allclose(result.sonic_from_modes[2:, :2], 0.0)
    np.testing.assert_allclose(
        result.reactive_basis.T @ kinetic @ result.reactive_basis,
        np.eye(2),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(transformed[2:, 2:], np.diag(result.eigenvalues), atol=1.0e-12)
    assert result.reactive_off_diagonal_norm_after < 1.0e-12
    assert result.conserved_coupling_invariance_residual < 1.0e-12
    assert np.sum(result.transition_mode_significance) == pytest.approx(1.0)
    assert 0.0 < result.reaction_subspace_coverage <= 1.0
    assert len(result.reaction_direction_coverages) == 1
    assert np.all(np.isfinite(result.normalized_conserved_coupling_by_mode))
    assert tuple(sorted(result.priority_order)) == (0, 1)


def test_reactive_modes_support_nonleading_conserved_rows_and_multiple_directions():
    force_constants = np.asarray(
        [
            [3.0, 0.2, 0.1, 0.0, -0.1],
            [0.2, -1.0, 0.3, 0.4, 0.0],
            [0.1, 0.3, 2.5, -0.2, 0.2],
            [0.0, 0.4, -0.2, 1.2, 0.5],
            [-0.1, 0.0, 0.2, 0.5, 2.0],
        ],
        dtype=float,
    )
    g_matrix = np.asarray(
        [
            [1.2, 0.1, 0.0, 0.0, 0.0],
            [0.1, 1.1, 0.1, 0.0, 0.0],
            [0.0, 0.1, 1.0, 0.1, 0.0],
            [0.0, 0.0, 0.1, 0.9, 0.1],
            [0.0, 0.0, 0.0, 0.1, 0.8],
        ],
        dtype=float,
    )
    directions = np.column_stack(
        (
            np.asarray((0.0, 1.0, 0.0, 0.0, 0.0)),
            np.asarray((0.0, 0.0, 0.0, 1.0, 1.0)),
        )
    )

    result = sonic_reactive_modes(
        force_constants,
        g_matrix,
        (0, 2),
        reaction_directions=directions,
    )

    assert result.conserved_indices == (0, 2)
    assert result.reactive_indices == (1, 3, 4)
    assert result.reactive_basis.shape == (3, 3)
    assert np.sum(result.transition_mode_significance) == pytest.approx(1.0)
    assert 0.0 < result.reaction_subspace_coverage <= 1.0
    assert len(result.reaction_direction_coverages) == 2
    assert result.metric_orthogonality_residual < 1.0e-12
    assert result.full_spectrum_residual < 1.0e-12


def test_reactive_modes_fix_the_gauge_inside_degenerate_blocks():
    force_constants = np.diag((3.0, 1.0, 1.0, 2.0))
    g_matrix = np.eye(4)
    angle = np.deg2rad(31.0)
    reference = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    result = sonic_reactive_modes(
        force_constants,
        g_matrix,
        1,
        reaction_directions=np.asarray((0.0, 0.0, 0.0, 1.0)),
        reference_reactive_basis=reference,
    )

    assert result.degenerate_blocks == ((0, 1), (2,))
    np.testing.assert_allclose(
        np.abs(result.reactive_basis[:, :2]),
        np.abs(reference[:, :2]),
        atol=1.0e-12,
    )
    assert min(result.reference_subspace_overlaps) == pytest.approx(1.0)


def test_degenerate_reactive_gauge_prioritizes_reaction_then_conserved_decoupling():
    force_constants = np.diag((3.0, 1.0, 1.0, 1.0, 2.0))
    force_constants[0, 1:4] = (0.1, 0.2, 0.3)
    force_constants[1:4, 0] = force_constants[0, 1:4]
    reaction_direction = np.asarray((0.0, 1.0, 1.0, 0.0, 0.0))

    result = sonic_reactive_modes(
        force_constants,
        np.eye(5),
        1,
        reaction_directions=reaction_direction,
    )

    expected = np.asarray((1.0, 1.0, 0.0, 0.0)) / np.sqrt(2.0)
    np.testing.assert_allclose(
        np.abs(result.reactive_basis[:, 0]),
        np.abs(expected),
        atol=1.0e-12,
    )
    assert result.transition_mode_significance[0] == pytest.approx(1.0)
    assert result.conserved_couplings[0, 1] == pytest.approx(0.0, abs=1.0e-12)
    assert result.full_spectrum_residual < 1.0e-12


def test_reactive_modes_reject_a_singular_wilson_metric():
    with pytest.raises(ValueError, match="positive definite"):
        sonic_reactive_modes(np.eye(3), np.diag((1.0, 1.0, 0.0)), 1)


def test_reactive_modes_report_when_the_unstable_mode_is_outside_the_reactive_region():
    result = sonic_reactive_modes(
        np.diag((-1.0, 2.0, 3.0)),
        np.eye(3),
        1,
    )

    assert not result.reactive_instability_captured
    assert result.reaction_direction_coverages == (0.0,)
    assert result.projected_reaction_direction_curvatures == (None,)


def test_cartesian_and_sonic_hessians_give_the_same_mass_weighted_vibration():
    coordinates_bohr = np.asarray(((-1.3, 0.0, 0.0), (1.3, 0.0, 0.0)))
    masses = np.asarray((1.0, 1.0))
    b_matrix_per_angstrom = np.asarray(((-1.0, 0.0, 0.0, 1.0, 0.0, 0.0),))
    sonic_hessian = np.asarray(((2.0,),))
    cartesian_hessian = (
        b_matrix_per_angstrom.T @ sonic_hessian @ b_matrix_per_angstrom
    ) * BOHR_TO_ANGSTROM**2

    from_cartesian = cartesian_normal_modes_from_hessian(
        cartesian_hessian,
        masses,
        coordinates_bohr,
    )
    from_sonic = cartesian_normal_modes_from_sonic_hessian(
        sonic_hessian,
        b_matrix_per_angstrom,
        masses,
        coordinates_bohr,
    )

    assert from_cartesian.external_rank == from_sonic.external_rank == 5
    assert from_cartesian.frequencies_cm.shape == (1,)
    np.testing.assert_allclose(from_sonic.frequencies_cm, from_cartesian.frequencies_cm)
    np.testing.assert_allclose(
        np.abs(from_sonic.cartesian_directions),
        np.abs(from_cartesian.cartesian_directions),
    )


def test_nonstationary_sonic_hessian_requires_coordinate_curvature_term():
    with pytest.raises(ValueError, match="non-stationary"):
        cartesian_normal_modes_from_sonic_hessian(
            np.asarray(((1.0,),)),
            np.asarray(((-1.0, 0.0, 0.0, 1.0, 0.0, 0.0),)),
            np.asarray((1.0, 1.0)),
            np.asarray(((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))),
            sonic_gradient=np.asarray((0.1,)),
        )


def test_wilson_gf_solver_routes_dense_diagonalization_through_matrix_core(monkeypatch):
    from matrix_gf import harmonic

    calls = []

    def fake_eigh(matrix):
        calls.append(matrix.shape)
        return np.linalg.eigh(matrix)

    monkeypatch.setattr(harmonic, "eigh_arrays", fake_eigh)

    solve_wilson_gf(np.diag([4.0, 9.0]), np.eye(2), scale_to_cm=False)

    assert calls == [(2, 2), (2, 2)]


def test_gf_can_solve_separated_symmetry_blocks():
    result = gf_from_cartesian_hessian_and_gic_b_matrix(
        np.asarray(
            [
                [4.0, 0.0, 0.0],
                [0.0, 9.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=float,
        ),
        np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float),
        np.asarray([1.0], dtype=float),
        gic_labels=("GIC001 R(1,2)", "GIC002 A(1,2,3)"),
        gic_names=("A1Str001", "B2Bend001"),
        gic_irreps=("A1", "B2"),
        block_by_irrep=True,
    )

    assert result.matrix_model == "FULL+SYMMETRY_PROJECTED+IRREP_BLOCKS"
    assert result.block_labels == ("A1", "B2")
    assert result.force_constants[0, 1] == 0.0
    assert result.frequencies_cm[0] < result.frequencies_cm[1]
    assert np.allclose(result.ped.values, np.diag([100.0, 100.0]))
    assert np.allclose(np.sum(result.ped.values, axis=0), 100.0)


def test_gf_can_use_distinct_hessian_and_metric_b_matrices():
    result = gf_from_cartesian_hessian_and_gic_b_matrix(
        np.diag([4.0, 0.0, 0.0]),
        np.asarray([[3.0, 0.0, 0.0]], dtype=float),
        np.asarray([1.0 / 3.0], dtype=float),
        b_matrix_hessian_transform=np.asarray([[2.0, 0.0, 0.0]], dtype=float),
        gic_labels=("GIC001 R(1,2)",),
    )

    assert result.force_constants[0, 0] == pytest.approx(1.0)
    assert result.g_matrix[0, 0] == pytest.approx(27.0)
    assert result.b_matrix[0, 0] == pytest.approx(3.0)


def test_gf_ped_uses_internal_displacements_and_is_invariant_under_coordinate_rescaling():
    hessian = np.array([[4.0, 1.0, 0.0], [1.0, 9.0, 0.0], [0.0, 0.0, 0.0]])
    b = np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.0]])
    scaling = np.diag([3.0, 0.5])
    options = {"masses_amu": np.ones(1), "gic_labels": ("coordinate 1", "coordinate 2")}
    result = gf_from_cartesian_hessian_and_gic_b_matrix(hessian, b, **options)
    scaled = gf_from_cartesian_hessian_and_gic_b_matrix(hessian, scaling @ b, **options)

    modes = result.modes_internal
    potential = modes.T @ result.force_constants @ modes
    np.testing.assert_allclose(potential, np.diag([3.8074175964, 9.1925824036]), atol=1.0e-10)
    np.testing.assert_allclose(modes.T @ np.linalg.solve(result.g_matrix, modes), np.eye(2), atol=1.0e-12)
    np.testing.assert_allclose(result.frequencies_cm, scaled.frequencies_cm)
    np.testing.assert_allclose(result.ped.values, scaled.ped.values)
    np.testing.assert_allclose(result.ped.values.sum(axis=0), 100.0)


def test_trinity_projects_radial_correction_into_sonic_before_subtraction():
    result = gf_from_cartesian_hessian_and_gic_b_matrix(
        np.diag([4.0, 0.0, 0.0]),
        np.asarray([[3.0, 0.0, 0.0]], dtype=float),
        np.asarray([1.0 / 3.0], dtype=float),
        b_matrix_hessian_transform=np.asarray([[2.0, 0.0, 0.0]], dtype=float),
        gic_labels=("GIC001 R(1,2)",),
        cartesian_hessian_correction=np.diag([1.0, 0.0, 0.0]),
        cartesian_hessian_correction_label="analytic radial chain rule; target=SONIC",
    )

    assert result.force_constants[0, 0] == pytest.approx(0.75)
    assert result.hessian_correction.endswith("target=SONIC")


def test_cv_radial_bond_response_parameters_cover_cv_radial_manuscript_table():
    assert len(CV_RADIAL_BOND_CLASS_DELTA_MILLIANGSTROM) == 46
    assert cv_radial_bond_class_delta_milliangstrom("C--H(sp$^3$)") == pytest.approx(
        -1.466579131717
    )
    assert cv_radial_bond_class_delta_milliangstrom("C-H(sp3)") == pytest.approx(-1.466579131717)
    assert cv_radial_bond_class_delta_milliangstrom("O=P") == pytest.approx(-3.244938011937)


def test_cv_radial_posterior_model_uses_radius_aware_gaussian_not_bond_response():
    intercept, slope = CV_RADIAL_RADIUS_AWARE_PERIOD_LINE[2]
    assert cv_radial_radius_aware_alpha_milliangstrom(6) == pytest.approx(
        0.76 * (intercept + slope * 4)
    )
    assert cv_radial_posterior_amplitude_milliangstrom(6, 8) == pytest.approx(
        0.76 * (intercept + slope * 4) + 0.66 * (intercept + slope * 6),
        abs=1.0e-6,
    )
    atomic = cv_radial_bond_delta_angstrom(6, 8, 1.42)
    classified = cv_radial_bond_delta_angstrom(6, 8, 1.42, bond_class="C=O")

    assert atomic is not None
    assert classified is not None
    assert classified == pytest.approx(atomic)
    assert classified != pytest.approx(
        atomic
        * (
            CV_RADIAL_BOND_CLASS_DELTA_MILLIANGSTROM["C=O"]
            / (0.76 * (intercept + slope * 4) + 0.66 * (intercept + slope * 6))
        )
    )


def test_gf_xh_local_class_comes_only_from_smith_family():
    hessian = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    b_matrix = np.asarray(
        [
            [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    topology = LargeAmplitudeTopologyContext(
        atomic_numbers=(6, 1),
        bonds=((1, 2),),
        bond_orders={(1, 2): 1.0},
    )

    ordinary = gf_from_cartesian_hessian_and_gic_b_matrix(
        hessian,
        b_matrix,
        np.asarray([12.0, 1.0], dtype=float),
        gic_labels=("R(1,2)", "AUX"),
        gic_names=("Str0001", "Aux0001"),
        large_amplitude_topology_context=topology,
    )
    local = gf_from_cartesian_hessian_and_gic_b_matrix(
        hessian,
        b_matrix,
        np.asarray([12.0, 1.0], dtype=float),
        gic_labels=("R(1,2)", "AUX"),
        gic_names=("XHSt0001", "Aux0001"),
        large_amplitude_topology_context=topology,
    )

    assert ordinary.gic_families[0] == "stretch"
    assert ordinary.gic_anharmonic_classes[0] == "NORMAL_MODE_VPT2"
    assert local.gic_families[0] == "local_xh_stretch"
    assert local.gic_anharmonic_classes[0] == "LOCAL_XH_STRETCH_UNSYMMETRIZED"


def test_large_amplitude_groups_local_xh_by_geminal_heavy_atom():
    water = large_amplitude_analysis_from_gf_matrices(
        force_constants=np.diag([0.001, 0.0015, 0.2]),
        g_matrix=np.eye(3),
        frequencies_cm=np.asarray([120.0, 130.0, 800.0], dtype=float),
        ped=np.eye(3) * 100.0,
        gic_labels=("R(1,2)", "R(1,3)", "A(2,1,3)"),
        gic_names=("XHSt0001", "XHSt0002", "Bend0001"),
        gic_irreps=("LOCAL", "LOCAL", "A1"),
        topology_context=LargeAmplitudeTopologyContext(
            atomic_numbers=(8, 1, 1),
            bonds=((1, 2), (1, 3)),
            bond_orders={(1, 2): 1.0, (1, 3): 1.0},
        ),
    )
    ammonia = large_amplitude_analysis_from_gf_matrices(
        force_constants=np.diag([0.001, 0.0012, 0.0014, 0.2]),
        g_matrix=np.eye(4),
        frequencies_cm=np.asarray([120.0, 125.0, 130.0, 800.0], dtype=float),
        ped=np.eye(4) * 100.0,
        gic_labels=("R(1,2)", "R(1,3)", "R(1,4)", "A(2,1,3)"),
        gic_names=("XHSt0001", "XHSt0002", "XHSt0003", "Bend0001"),
        gic_irreps=("LOCAL", "LOCAL", "LOCAL", "A1"),
        topology_context=LargeAmplitudeTopologyContext(
            atomic_numbers=(7, 1, 1, 1),
            bonds=((1, 2), (1, 3), (1, 4)),
            bond_orders={(1, 2): 1.0, (1, 3): 1.0, (1, 4): 1.0},
        ),
    )

    water_blocks = {block.label: block for block in water.blocks}
    ammonia_blocks = {block.label: block for block in ammonia.blocks}

    assert water_blocks["local_xh_stretch_atom001_XH2"].indices == (1, 2)
    assert water_blocks["local_xh_stretch_atom001_XH2"].family == "local_xh_stretch"
    assert water_blocks["local_xh_stretch_atom001_XH2"].anharmonic_class == (
        "LOCAL_XH_STRETCH_UNSYMMETRIZED"
    )
    assert ammonia_blocks["local_xh_stretch_atom001_XH3"].indices == (1, 2, 3)
    assert len(ammonia_blocks["local_xh_stretch_atom001_XH3"].frequencies_cm) == 3


def test_gf_large_amplitude_subspaces_use_existing_gic_blocks_without_projection():
    result = gf_from_cartesian_hessian_and_gic_b_matrix(
        np.diag([4.0, 9.0, 16.0]),
        np.eye(3),
        np.asarray([1.0], dtype=float),
        gic_labels=("GIC001 R(1,2)", "GIC002 D(1,2,3,4)", "GIC003 U(1,2,3,4)"),
        gic_names=("A1Str001", "A2Tors001", "B1OuPl001"),
        gic_irreps=("A1", "A2", "B1"),
    )
    large = result.large_amplitude

    assert large is not None
    assert [(item.index, item.family) for item in large.coordinates] == [
        (2, "torsion"),
        (3, "oop"),
    ]
    assert [(block.label, block.indices) for block in large.blocks] == [
        ("torsion", (2,)),
        ("oop", (3,)),
        ("all_large_amplitude", (2, 3)),
    ]
    assert np.allclose(large.blocks[0].frequencies_cm, [3.0 * 5140.487143715055])
    assert large.blocks[0].max_f_coupling_to_rest == 0.0
    assert large.mode_contributions[1].ped_percent == pytest.approx(100.0)
    assert large.mode_contributions[2].ped_percent == pytest.approx(100.0)


def test_large_amplitude_coupling_diagnostic_uses_both_f_and_g():
    base_kwargs = {
        "frequencies_cm": np.asarray([100.0, 200.0, 300.0], dtype=float),
        "ped": np.eye(3) * 100.0,
        "gic_labels": ("GIC001 R(1,2)", "GIC002 D(1,2,3,4)", "GIC003 U(1,2,3,4)"),
        "gic_names": ("A1Str001", "A2Tors001", "B1OuPl001"),
        "gic_irreps": ("A1", "A2", "B1"),
    }

    f_dominated = large_amplitude_analysis_from_gf_matrices(
        force_constants=np.asarray(
            [[9.0, 3.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=float,
        ),
        g_matrix=np.eye(3),
        **base_kwargs,
    )
    f_block = next(block for block in f_dominated.blocks if block.label == "torsion")
    assert f_block.relative_f_coupling_to_rest == pytest.approx(3.0 / 9.0)
    assert f_block.relative_g_coupling_to_rest == pytest.approx(0.0)
    assert f_block.relative_fg_coupling_to_rest == pytest.approx(3.0 / 9.0)

    g_dominated = large_amplitude_analysis_from_gf_matrices(
        force_constants=np.diag([9.0, 4.0, 1.0]),
        g_matrix=np.asarray(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.25], [0.0, 0.25, 1.0]],
            dtype=float,
        ),
        **base_kwargs,
    )
    g_block = next(block for block in g_dominated.blocks if block.label == "torsion")
    assert g_block.relative_f_coupling_to_rest == pytest.approx(0.0)
    assert g_block.relative_g_coupling_to_rest == pytest.approx(0.25)


def test_large_amplitude_block_frequency_model_can_drop_g_couplings():
    f_matrix = np.asarray(
        [[4.0, 1.0, 0.2], [1.0, 9.0, 0.3], [0.2, 0.3, 16.0]],
        dtype=float,
    )
    g_matrix = np.asarray(
        [[1.0, 0.35, 0.20], [0.35, 1.0, 0.15], [0.20, 0.15, 1.0]],
        dtype=float,
    )
    common = {
        "force_constants": f_matrix,
        "g_matrix": g_matrix,
        "frequencies_cm": np.asarray([100.0, 200.0, 300.0], dtype=float),
        "ped": np.eye(3) * 100.0,
        "gic_labels": ("D(1,2,3,4)", "D(2,3,4,5)", "R(1,2)"),
        "gic_names": ("Tors0001", "Tors0002", "Stre0001"),
        "frequency_cutoff_cm": None,
    }

    full = large_amplitude_analysis_from_gf_matrices(**common)
    projected = large_amplitude_analysis_from_gf_matrices(
        **common,
        block_frequency_model="projected",
    )
    diagonal_g = large_amplitude_analysis_from_gf_matrices(
        **common,
        block_frequency_model="diagonal-g",
    )
    separate = large_amplitude_analysis_from_gf_matrices(
        **common,
        block_frequency_model="separate",
    )

    full_block = full.blocks[0]
    projected_block = projected.blocks[0]
    diagonal_block = diagonal_g.blocks[0]
    separate_block = separate.blocks[0]
    assert full_block.frequency_model == "full"
    assert projected_block.frequency_model == "projected"
    assert diagonal_block.frequency_model == "diagonal-g"
    assert separate_block.frequency_model == "separate"
    assert not np.allclose(full_block.frequencies_cm, diagonal_block.frequencies_cm)
    assert not np.allclose(full_block.frequencies_cm, projected_block.frequencies_cm)
    assert separate_block.frequencies_cm == pytest.approx(
        tuple(sorted([2.0 * 5140.487143715055, 3.0 * 5140.487143715055]))
    )
    assert diagonal_block.relative_g_coupling_to_rest == pytest.approx(0.2)


def test_large_amplitude_dvr_plan_marks_active_torsion_periodicity_and_barrier():
    context = LargeAmplitudeTopologyContext(
        atomic_numbers=(6, 6, 1, 1, 1, 1, 1, 1),
        bonds=((1, 2), (1, 3), (1, 4), (1, 5), (2, 6), (2, 7), (2, 8)),
        bond_orders={(1, 2): 1.0},
        synthon_signatures={
            1: (6, False, 4, 4),
            2: (6, False, 4, 4),
            3: (1, False, 1, 1),
            4: (1, False, 1, 1),
            5: (1, False, 1, 1),
            6: (1, False, 1, 1),
            7: (1, False, 1, 1),
            8: (1, False, 1, 1),
        },
        coordinates_angstrom=(
            (0.0, 0.0, 0.0),
            (1.5, 0.0, 0.0),
            (-0.5, 1.0, 0.0),
            (-0.5, -0.5, 0.866),
            (-0.5, -0.5, -0.866),
            (2.0, 1.0, 0.0),
            (2.0, -0.5, 0.866),
            (2.0, -0.5, -0.866),
        ),
    )
    analysis = large_amplitude_analysis_from_gf_matrices(
        force_constants=np.diag([0.009]),
        g_matrix=np.eye(1),
        frequencies_cm=np.asarray([100.0], dtype=float),
        ped=np.asarray([[100.0]], dtype=float),
        gic_labels=("GIC001 D(3,1,2,6)",),
        gic_names=("A1Tors001",),
        gic_irreps=("A1",),
        frequency_cutoff_cm=1000.0,
        topology_context=context,
    )

    assert analysis.coordinates[0].active is True
    plan = analysis.dvr_candidates[0]
    assert plan.status == "ACTIVE_TORSION_1D"
    assert plan.central_bond == (1, 2)
    assert plan.periodicity == 3
    assert plan.force_constant_hartree == pytest.approx(0.009)
    assert plan.fourier_amplitude_cm == pytest.approx(0.009 * 219474.6313705 / 9.0)
    assert plan.barrier_cm == pytest.approx(2.0 * plan.fourier_amplitude_cm)
    assert plan.barrier_kcal_mol == pytest.approx(plan.barrier_cm / 349.755088918)
    assert plan.rotor_symmetry_number == 3
    assert plan.rotor_multiplicity == 1
    assert plan.hindered_rotor_status == "HINDERED_ROTOR_ACTIVE"
    assert plan.hindered_rotor_source == "SONIC_ONE_TERM_FOURIER"
    assert plan.g_inverse_diagonal == pytest.approx(1.0)
    assert plan.g_inverse_source == "EQUILIBRIUM_G_INVERSE"
    assert analysis.g_inverse == ((1.0,),)
    assert analysis.g_inverse_source == "EQUILIBRIUM_G_INVERSE"


def test_one_term_fourier_bootstrap_is_general_periodic_seed():
    seed = one_term_fourier_bootstrap(0.009, 3)

    assert seed.force_constant_hartree == pytest.approx(0.009)
    assert seed.periodicity == 3
    assert seed.amplitude_cm == pytest.approx(0.009 * 219474.6313705 / 9.0)
    assert seed.barrier_cm == pytest.approx(2.0 * seed.amplitude_cm)

    with pytest.raises(ValueError, match="periodicity"):
        one_term_fourier_bootstrap(0.009, 0)
    with pytest.raises(ValueError, match="force_constant"):
        one_term_fourier_bootstrap(-0.009, 3)


def test_torsion_periodicity_uses_synthon_zeff_equivalence_not_discrete_signature():
    context = LargeAmplitudeTopologyContext(
        atomic_numbers=(6, 6, 1, 1, 9, 17),
        bonds=((1, 2), (1, 3), (1, 4), (2, 5), (2, 6)),
        bond_orders={(1, 2): 1.0},
        synthon_signatures={
            3: (1, "left_a"),
            4: (1, "left_b"),
            5: (9, "fluoro"),
            6: (17, "chloro"),
        },
        synthon_zeff={
            3: 1.012,
            4: 1.030,
            5: 9.2,
            6: 17.2,
        },
        synthon_zeff_tolerance=0.035,
    )
    analysis = large_amplitude_analysis_from_gf_matrices(
        force_constants=np.diag([0.01]),
        g_matrix=np.eye(1),
        frequencies_cm=np.asarray([100.0], dtype=float),
        ped=np.asarray([[100.0]], dtype=float),
        gic_labels=("GIC001 D(3,1,2,5)",),
        gic_names=("A1Tors001",),
        gic_irreps=("A1",),
        frequency_cutoff_cm=1000.0,
        topology_context=context,
    )

    plan = analysis.dvr_candidates[0]
    assert plan.status == "ACTIVE_TORSION_1D"
    assert plan.central_bond == (1, 2)
    assert plan.periodicity == 2


def test_large_amplitude_dvr_plan_uses_global_g_inverse_diagonal():
    g_matrix = np.asarray(
        [
            [2.0, 0.5, 0.4],
            [0.5, 1.5, 0.0],
            [0.4, 0.0, 1.0],
        ],
        dtype=float,
    )
    analysis = large_amplitude_analysis_from_gf_matrices(
        force_constants=np.diag([0.001, 0.002, 1.0]),
        g_matrix=g_matrix,
        frequencies_cm=np.asarray([80.0, 120.0, 1000.0], dtype=float),
        ped=np.asarray([[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]]),
        gic_labels=("GIC001 D(1,2,3,4)", "GIC002 D(5,2,3,6)", "GIC003 R(2,3)"),
        gic_names=("A1Tors001", "A2Tors002", "A1Str001"),
        gic_irreps=("A1", "A2", "A1"),
        frequency_cutoff_cm=1000.0,
    )

    full_inverse = np.linalg.inv(g_matrix)
    torsion_subblock_inverse = np.linalg.inv(g_matrix[:2, :2])
    plan = analysis.dvr_candidates[0]
    torsion_block = next(block for block in analysis.blocks if block.family == "torsion")

    assert plan.g_inverse_diagonal == pytest.approx(full_inverse[0, 0])
    assert plan.g_inverse_diagonal != pytest.approx(torsion_subblock_inverse[0, 0])
    assert analysis.g_inverse[0][0] == pytest.approx(full_inverse[0, 0])
    assert np.asarray(torsion_block.g_inverse_block) == pytest.approx(full_inverse[:2, :2])
    assert not np.allclose(torsion_block.g_inverse_block, torsion_subblock_inverse)
    assert torsion_block.metric_role == "EQUILIBRIUM_REFERENCE_ONLY"
    assert torsion_block.kinetic_operator_status == "REQUIRES_PODOLSKY_GRID_METRIC"


def test_large_amplitude_dvr_plan_excludes_high_frequency_and_double_bond_torsions():
    frequency_excluded = large_amplitude_analysis_from_gf_matrices(
        force_constants=np.diag([1.0]),
        g_matrix=np.eye(1),
        frequencies_cm=np.asarray([1000.0], dtype=float),
        ped=np.asarray([[100.0]], dtype=float),
        gic_labels=("GIC001 D(3,1,2,4)",),
        gic_names=("A1Tors001",),
        gic_irreps=("A1",),
        frequency_cutoff_cm=250.0,
    )
    assert frequency_excluded.coordinates[0].active is False
    assert frequency_excluded.dvr_candidates[0].status == "EXCLUDED_FREQUENCY"

    context = LargeAmplitudeTopologyContext(
        atomic_numbers=(6, 6, 1, 1),
        bonds=((1, 2), (1, 3), (2, 4)),
        bond_orders={(1, 2): 1.8},
        synthon_signatures={1: (6,), 2: (6,), 3: (1,), 4: (1,)},
    )
    double_bond = large_amplitude_analysis_from_gf_matrices(
        force_constants=np.diag([0.001]),
        g_matrix=np.eye(1),
        frequencies_cm=np.asarray([100.0], dtype=float),
        ped=np.asarray([[100.0]], dtype=float),
        gic_labels=("GIC001 D(3,1,2,4)",),
        gic_names=("A1Tors001",),
        gic_irreps=("A1",),
        frequency_cutoff_cm=1000.0,
        topology_context=context,
    )
    assert double_bond.dvr_candidates[0].status == "EXCLUDED_HIGH_BOND_ORDER"


def test_large_amplitude_ring_puckering_records_high_bond_order_stiffening():
    context = LargeAmplitudeTopologyContext(
        atomic_numbers=(6, 6, 6, 6),
        bonds=((1, 2), (2, 3), (3, 4), (1, 4)),
        bond_orders={(1, 2): 1.1, (2, 3): 1.7, (3, 4): 1.1, (1, 4): 1.1},
        synthon_signatures={1: (6,), 2: (6,), 3: (6,), 4: (6,)},
    )
    analysis = large_amplitude_analysis_from_gf_matrices(
        force_constants=np.diag([0.001]),
        g_matrix=np.eye(1),
        frequencies_cm=np.asarray([120.0], dtype=float),
        ped=np.asarray([[100.0]], dtype=float),
        gic_labels=("RPck001=[0.5*D(1,2,3,4)-0.5*D(2,3,4,1)]",),
        gic_names=("A1RPck001",),
        gic_irreps=("A1",),
        frequency_cutoff_cm=1000.0,
        topology_context=context,
    )

    coordinate = analysis.coordinates[0]
    assert coordinate.family == "ring_puckering"
    assert coordinate.anharmonic_reason == "RING_MODE_HIGH_BOND_ORDER_STIFFENED"


def test_gf_projects_cross_irrep_force_and_metric_couplings_before_solving():
    result = gf_from_cartesian_hessian_and_gic_b_matrix(
        np.asarray(
            [
                [4.0, 1.0, 0.0],
                [1.0, 9.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=float,
        ),
        np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float),
        np.asarray([1.0], dtype=float),
        gic_labels=("GIC001 R(1,2)", "GIC002 A(1,2,3)"),
        gic_names=("A1Str001", "B2Bend001"),
        gic_irreps=("A1", "B2"),
        block_by_irrep=True,
    )

    assert result.force_constants[0, 1] == 0.0
    assert result.g_matrix[0, 1] == 0.0
    assert result.matrix_model == "FULL+SYMMETRY_PROJECTED+IRREP_BLOCKS"


def test_pulay_scaling_classes_match_multiple_gics_and_reject_mixed_types(tmp_path):
    labels = (
        "GIC001 R(1,2)",
        "GIC002 R(1,3)",
        "GIC003 A(2,1,3)",
        "GIC004 D(2,1,3,4)",
    )
    names = ("A1Str0001", "A1Str0002", "A1Bend0001", "B2Tors0001")
    scale_file = tmp_path / "scale.txt"
    scale_file.write_text(
        "default 1.0\nclass CH_stretches 0.95 R(1,2)|R(1,3)\nclass torsions:0.80:D(\n",
        encoding="utf-8",
    )

    factors = pulay_scaling_factors(
        4,
        labels=labels,
        names=names,
        scale_path=scale_file,
        scale_class_records=("bends:0.90:Bend",),
    )

    assert factors is not None
    assert factors.tolist() == pytest.approx([0.95, 0.95, 0.90, 0.80])
    with pytest.raises(ValueError, match="mixes coordinate types"):
        pulay_scaling_factors(
            4,
            labels=labels,
            names=names,
            scale_class_records=("bad:0.9:R(|A(",),
        )


def test_diagonal_high_level_scaling_reproduces_hl_diagonal_and_geometric_couplings():
    low = np.asarray(
        [
            [4.0, 1.5, 0.2],
            [1.5, 9.0, 0.3],
            [0.2, 0.3, 16.0],
        ],
        dtype=float,
    )
    high_diagonal = np.asarray([9.0, 4.0, 25.0], dtype=float)

    scaled = diagonal_high_level_scaling(low, high_diagonal)

    assert scaled.factors.tolist() == pytest.approx([2.25, 4.0 / 9.0, 25.0 / 16.0])
    assert np.diag(scaled.effective_force_constants).tolist() == pytest.approx(
        high_diagonal.tolist()
    )
    assert scaled.effective_force_constants[0, 1] == pytest.approx(
        low[0, 1] * np.sqrt(scaled.factors[0] * scaled.factors[1])
    )
    assert np.allclose(scaled.effective_force_constants, scaled.effective_force_constants.T)


@pytest.mark.parametrize(
    ("strategy", "multiplier"),
    (
        ("none", 1.0),
        ("harmonic", 2.0 * 2.25 * (4.0 / 9.0) / (2.25 + 4.0 / 9.0)),
        ("geometric", np.sqrt(2.25 * (4.0 / 9.0))),
        ("arithmetic", 0.5 * (2.25 + 4.0 / 9.0)),
        ("rms", np.sqrt(0.5 * (2.25**2 + (4.0 / 9.0) ** 2))),
    ),
)
def test_diagonal_high_level_scaling_supports_residual_coupling_means(strategy, multiplier):
    low = np.asarray([[4.0, 1.5], [1.5, 9.0]], dtype=float)
    scaled = diagonal_high_level_scaling(
        low,
        np.asarray([9.0, 4.0]),
        off_diagonal_scaling=strategy,
    )

    assert scaled.off_diagonal_scaling == strategy
    assert scaled.effective_force_constants[0, 1] == pytest.approx(1.5 * multiplier)


def test_diagonal_high_level_scaling_zeros_forbidden_pairs_before_residual_scaling():
    low = np.asarray(
        [[4.0, 1.5, 0.8], [1.5, 9.0, 0.6], [0.8, 0.6, 16.0]],
        dtype=float,
    )
    scaled = diagonal_high_level_scaling(
        low,
        np.asarray([8.0, 18.0, 32.0]),
        off_diagonal_scaling="none",
        gic_irreps=("A1", "A1", "B2"),
    )

    assert scaled.effective_force_constants[0, 1] == pytest.approx(1.5)
    assert scaled.effective_force_constants[0, 2] == 0.0
    assert scaled.effective_force_constants[1, 2] == 0.0
    assert scaled.symmetry_zeroed_pairs == 2


def test_second_pass_recomputes_vectors_for_requested_residual_coupling_model():
    low = np.asarray([[4.0, 1.2], [1.2, 9.0]], dtype=float)
    high = np.asarray([[8.0, 0.7], [0.7, 12.0]], dtype=float)
    metric = np.eye(2)

    unchanged = iterative_diagonal_rescaling_validation(
        low,
        metric,
        high,
        off_diagonal_scaling="none",
    )
    geometric = iterative_diagonal_rescaling_validation(
        low,
        metric,
        high,
        off_diagonal_scaling="geometric",
    )

    assert unchanged.first_pass_force_constants[0, 1] == pytest.approx(1.2)
    assert geometric.first_pass_force_constants[0, 1] == pytest.approx(
        1.2 * np.sqrt((8.0 / 4.0) * (12.0 / 9.0))
    )
    assert not np.allclose(unchanged.updated_mode_basis, geometric.updated_mode_basis)


def test_mode_first_selection_transforms_l1_mode_diagonal_and_excludes_cross_irreps():
    low = np.asarray(
        [[4.0, 0.8, 0.5], [0.8, 9.0, 0.4], [0.5, 0.4, 16.0]],
        dtype=float,
    )
    metadata = (
        GFAdaptiveCoordinateMetadata("q1", irrep="A1"),
        GFAdaptiveCoordinateMetadata("q2", irrep="A1"),
        GFAdaptiveCoordinateMetadata("q3", irrep="B2"),
    )
    g_matrix = np.asarray(
        [[1.0, 0.1, 0.2], [0.1, 1.1, 0.3], [0.2, 0.3, 0.9]],
        dtype=float,
    )
    result = mode_first_sonic_coupling_selection(
        low,
        g_matrix,
        np.asarray([7.0, 11.0, 20.0]),
        coordinate_metadata=metadata,
        off_diagonal_scaling="arithmetic",
    )

    assert result.off_diagonal_scaling == "arithmetic"
    assert result.ranking_strategy == "discrepancy"
    assert result.mode_projected_force_constants[0, 2] == 0.0
    assert result.mode_projected_force_constants[1, 2] == 0.0
    assert result.scaled_l0_force_constants[0, 2] == 0.0
    assert result.symmetry_projected_l0_force_constants[0, 2] == 0.0
    assert result.symmetry_projected_g_matrix[0, 2] == 0.0
    assert result.symmetry_projected_g_matrix[1, 2] == 0.0
    assert [(item.i, item.j) for item in result.candidates] == [(0, 1)]
    assert result.curvature_order_inversions == ()
    assert "mode_sonic_discrepancy" in result.candidates[0].reason


def test_mode_first_ranking_uses_unscaled_l0_but_inverse_field_uses_requested_mean():
    low = np.asarray([[4.0, 1.0], [1.0, 9.0]], dtype=float)
    high_mode_diagonal = np.asarray([8.0, 15.0], dtype=float)

    unchanged = mode_first_sonic_coupling_selection(
        low,
        np.eye(2),
        high_mode_diagonal,
        off_diagonal_scaling="none",
    )
    rms_scaled = mode_first_sonic_coupling_selection(
        low,
        np.eye(2),
        high_mode_diagonal,
        off_diagonal_scaling="rms",
    )

    assert unchanged.candidates == rms_scaled.candidates
    assert unchanged.symmetry_projected_l0_force_constants[0, 1] == pytest.approx(1.0)
    assert unchanged.scaled_l0_force_constants[0, 1] == pytest.approx(1.0)
    assert rms_scaled.scaled_l0_force_constants[0, 1] != pytest.approx(1.0)


def test_mode_first_rejects_curvature_order_inversion_unless_verified():
    low = np.diag([4.0, 9.0])
    inverted = np.asarray([12.0, 7.0])

    with pytest.raises(ValueError, match="reverse the L0 curvature order"):
        mode_first_sonic_coupling_selection(low, np.eye(2), inverted)

    accepted = mode_first_sonic_coupling_selection(
        low,
        np.eye(2),
        inverted,
        allow_curvature_order_inversions=True,
    )
    assert accepted.curvature_order_inversions == ((0, 1),)
    assert accepted.high_level_mode_diagonal.tolist() == [12.0, 7.0]


def test_mode_first_can_use_pt2_weighted_discrepancy_ranking():
    low = np.diag([4.0, 9.0, 16.0])
    low[0, 1] = low[1, 0] = 0.2
    low[0, 2] = low[2, 0] = 0.1
    mode_diagonal = np.asarray([5.0, 10.0, 17.0])

    direct = mode_first_sonic_coupling_selection(
        low,
        np.eye(3),
        mode_diagonal,
        ranking_strategy="discrepancy",
    )
    pt2 = mode_first_sonic_coupling_selection(
        low,
        np.eye(3),
        mode_diagonal,
        ranking_strategy="pt2",
    )

    assert direct.ranking_strategy == "discrepancy"
    assert pt2.ranking_strategy == "pt2"
    assert all("ranking_strategy=" in candidate.reason for candidate in pt2.candidates)

    with pytest.raises(ValueError, match="ranking_strategy"):
        mode_first_sonic_coupling_selection(
            low,
            np.eye(3),
            mode_diagonal,
            ranking_strategy="unknown",
        )


def test_reconstruct_force_constants_overwrites_acquired_l1_offdiagonals():
    low = np.asarray(
        [
            [4.0, 1.0, 0.5],
            [1.0, 9.0, 0.2],
            [0.5, 0.2, 16.0],
        ],
        dtype=float,
    )
    high_diagonal = np.asarray([9.0, 4.0, 25.0], dtype=float)

    result = reconstruct_force_constants_with_acquired_offdiagonals(
        low,
        high_diagonal,
        {(0, 1): 7.0},
        basis="sonic",
    )

    assert np.diag(result.force_constants).tolist() == pytest.approx(high_diagonal.tolist())
    assert result.force_constants[0, 1] == pytest.approx(7.0)
    assert result.force_constants[1, 0] == pytest.approx(7.0)
    assert result.force_constants[0, 2] == pytest.approx(
        low[0, 2] * np.sqrt(result.scaling.factors[0] * result.scaling.factors[2])
    )
    assert result.acquired_off_diagonal_pairs == ((0, 1),)


def test_force_constants_from_external_gradient_derivatives_adds_couplings():
    from matrix_gf import BOHR_TO_ANGSTROM

    low = np.asarray(
        [
            [4.0, 1.0, 0.5],
            [1.0, 9.0, 0.2],
            [0.5, 0.2, 16.0],
        ],
        dtype=float,
    )
    directions = np.eye(3) * BOHR_TO_ANGSTROM

    result = force_constants_from_external_derivatives(
        low,
        directions,
        energy_second_derivatives=np.asarray([8.0, 20.0, 32.0]),
        gradient_first_derivatives={1: np.asarray([2.5, 20.0, -1.5])},
        basis="normal_mode",
    )

    assert result.basis == "normal_mode"
    assert np.diag(result.force_constants).tolist() == pytest.approx([8.0, 20.0, 32.0])
    assert result.force_constants[0, 1] == pytest.approx(2.5)
    assert result.force_constants[1, 2] == pytest.approx(-1.5)
    assert result.force_constants[0, 2] == pytest.approx(
        low[0, 2] * np.sqrt(result.scaling.factors[0] * result.scaling.factors[2])
    )
    assert result.acquired_off_diagonal_pairs == ((0, 1), (1, 2))


def test_gf_l1_scan_acquisition_plan_uses_gradient_only_for_cost_effective_couplings():
    low = np.asarray(
        [
            [10.0, 0.2, 0.1, 0.0],
            [0.2, 12.0, 3.0, 0.0],
            [0.1, 3.0, 11.0, 0.3],
            [0.0, 0.0, 0.3, 9.0],
        ],
        dtype=float,
    )

    plan = plan_gf_l1_scan_acquisition(
        low,
        coordinate_labels=("q1", "q2", "q3", "q4"),
        energy_cost=1.0,
        gradient_cost=9.0,
        base_coupling_threshold=0.05,
    )

    assert plan.energy_indices == (0, 2, 3)
    assert plan.gradient_indices == (1,)
    assert plan.selected_pairs == ((1, 2),)
    assert plan.decisions[1].method == "gradient"
    assert plan.decisions[0].method == "energy"
    assert plan.total_estimated_cost == pytest.approx(12.0)


def test_force_constants_from_scan_acquisition_plan_requires_planned_derivatives():
    from matrix_gf import BOHR_TO_ANGSTROM

    low = np.asarray([[4.0, 1.0], [1.0, 9.0]], dtype=float)
    directions = np.eye(2) * BOHR_TO_ANGSTROM
    plan = plan_gf_l1_scan_acquisition(
        low,
        energy_cost=1.0,
        gradient_cost=1.0,
        base_coupling_threshold=0.1,
    )

    with pytest.raises(ValueError, match="Missing planned L1 scan derivatives"):
        force_constants_from_scan_acquisition_plan(
            plan,
            low,
            directions,
            energy_second_derivatives={1: 8.0},
            gradient_first_derivatives={},
        )

    result = force_constants_from_scan_acquisition_plan(
        plan,
        low,
        directions,
        energy_second_derivatives={1: 8.0},
        gradient_first_derivatives={0: np.asarray([5.0, 2.0])},
    )

    assert np.diag(result.force_constants).tolist() == pytest.approx([5.0, 8.0])
    assert result.force_constants[0, 1] == pytest.approx(2.0)


def test_select_finite_difference_step_chooses_stable_plateau():
    selection = select_finite_difference_step(
        (
            GFFiniteDifferenceStepEstimate(step=0.001, value=2.4),
            GFFiniteDifferenceStepEstimate(step=0.01, value=3.01),
            GFFiniteDifferenceStepEstimate(step=0.03, value=3.00),
            GFFiniteDifferenceStepEstimate(step=0.10, value=3.20),
        ),
        coordinate_label="q1",
    )

    assert selection.coordinate_label == "q1"
    assert selection.selected_step == pytest.approx(0.03)
    assert selection.selected_value == pytest.approx(3.00)


def test_select_energy_second_derivative_step_from_point_results():
    from matrix_link import PointEvaluationResult

    def results_for(step: float, noise: float = 0.0):
        values = (-step, 0.0, step)
        return tuple(
            PointEvaluationResult(
                point_index=index,
                displacement=q,
                energy_hartree=1.0 + 0.5 * 6.0 * q * q + noise * q * q,
            )
            for index, q in enumerate(values)
        )

    selection = select_energy_second_derivative_step(
        {
            0.002: results_for(0.002, noise=0.02),
            0.010: results_for(0.010),
            0.030: results_for(0.030),
            0.100: results_for(0.100, noise=0.05),
        },
        coordinate_label="q2",
        max_order=2,
    )

    assert selection.coordinate_label == "q2"
    assert selection.selected_value == pytest.approx(6.0)


def test_semidiagonal_cubic_from_gradient_second_derivatives(tmp_path):
    from matrix_gf import (
        semidiagonal_cubic_from_gradient_second_derivatives,
        write_semidiagonal_cubic_derivatives,
    )

    directions = np.asarray(
        [
            [0.52917721092, 0.0, 0.0],
            [0.0, 0.52917721092, 0.0],
        ]
    )

    cubic = semidiagonal_cubic_from_gradient_second_derivatives(
        directions,
        {1: np.asarray([2.0, 3.0, 0.0])},
        basis="normal_mode",
    )

    assert cubic.basis == "normal_mode"
    assert cubic.scanned_indices == (1,)
    assert cubic.cubic_fjii[:, 1].tolist() == pytest.approx([2.0, 3.0])
    path = write_semidiagonal_cubic_derivatives(tmp_path / "cubic.json", cubic)
    assert "matrix.gf.semidiagonal_cubic_derivatives.v1" in path.read_text(encoding="utf-8")


def test_selective_primitive_component_scaling_distributes_by_presence_weight():
    low = np.diag([4.0, 9.0, 16.0])
    high = np.asarray([16.0, 36.0, 25.0])
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    u_matrix = np.asarray(
        [
            [inv_sqrt2, inv_sqrt2, 0.0],
            [inv_sqrt2, -inv_sqrt2, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    result = selective_primitive_component_scaling(
        low,
        high,
        u_matrix,
        source_coordinate_names=("Qplus",),
        gic_names=("Qplus", "Qminus", "Local"),
        primitive_labels=("R(1,2)", "R(1,3)", "R(2,3)"),
    )

    assert result.selected_primitive_indices == (0,)
    assert result.selected_primitive_labels == ("R(1,2)",)
    assert result.source_coordinate_indices == (0,)
    assert result.component_weights.tolist() == pytest.approx([0.5, 0.5, 0.0])
    assert result.high_level_diagonal.tolist() == pytest.approx([10.0, 22.5, 16.0])
    assert np.diag(result.scaling.effective_force_constants).tolist() == pytest.approx(
        [10.0, 22.5, 16.0]
    )


def test_delocalized_internal_basis_diagonalizes_primitive_gram_rank():
    b_matrix = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=float,
    )

    basis = delocalized_internal_basis_from_b_matrix(b_matrix, rcond=1.0e-12)

    assert basis.rank == 2
    assert basis.b_matrix.shape == (2, 3)
    assert basis.u_matrix.shape == (3, 2)
    assert np.all(basis.eigenvalues > 0.0)
    assert np.linalg.matrix_rank(basis.b_matrix) == 2


def test_empirical_class_scaling_fits_and_applies_coordinate_classes():
    low = np.diag([2.0, 3.0, 4.0, 5.0])
    high = np.diag([2.2, 3.3, 3.6, 4.0])
    classes = ("CH_stretch", "CH_stretch", "bend", "torsion")

    fit = fit_empirical_diagonal_scaling_factors(low, high, classes)
    result = apply_empirical_diagonal_scaling(low, fit)

    assert {item.name: item.support for item in fit.factors} == {
        "CH_stretch": 2,
        "bend": 1,
        "torsion": 1,
    }
    assert fit.assigned_factors.tolist() == pytest.approx([1.1, 1.1, 0.9, 0.8])
    assert np.diag(result.scaling.effective_force_constants).tolist() == pytest.approx(
        [2.2, 3.3, 3.6, 4.0]
    )


def test_coordinate_primitive_class_labels_use_dominant_primitive_and_atoms():
    u_matrix = np.asarray(
        [
            [1.0, 0.0, 0.2],
            [0.0, 1.0, 0.8],
            [0.0, 0.0, 0.1],
        ],
        dtype=float,
    )

    classes = coordinate_primitive_class_labels(
        u_matrix,
        primitive_labels=("R(1,2)", "A(2,1,3)", "D(4,3,2,1)"),
        atomic_numbers=(6, 1, 1, 1),
        fallback_families=("stretch", "bend", "bend"),
    )

    assert classes == ("CH_stretch", "XH_bend", "XH_bend")


def test_coordinate_primitive_class_labels_use_pulay_style_heavy_atom_pairs():
    u_matrix = np.eye(4)

    classes = coordinate_primitive_class_labels(
        u_matrix,
        primitive_labels=("R(1,2)", "R(2,3)", "A(1,2,3)", "A(4,1,2)"),
        atomic_numbers=(6, 8, 7, 1),
        fallback_families=("stretch", "stretch", "bend", "bend"),
    )

    assert classes == ("CO_stretch", "NO_stretch", "heavy_bend", "XH_bend")


def test_diagonal_high_level_scaling_rejects_nonphysical_or_singular_inputs():
    with pytest.raises(ValueError, match="near-zero"):
        diagonal_high_level_scaling(np.diag([0.0, 1.0]), np.asarray([1.0, 1.0]))
    with pytest.raises(ValueError, match="non-negative"):
        diagonal_high_level_scaling(np.diag([1.0, 1.0]), np.asarray([1.0, -0.5]))


def test_frequency_and_mode_overlap_multilevel_diagnostics_are_deterministic():
    metrics = frequency_error_metrics(
        np.asarray([100.0, 205.0, 299.0]),
        np.asarray([101.0, 200.0, 301.0]),
    )
    assert metrics.deltas_cm.tolist() == pytest.approx([-1.0, 5.0, -2.0])
    assert metrics.max_abs_delta_cm == pytest.approx(5.0)

    theta = np.deg2rad(8.0)
    candidate = np.asarray(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    reference = np.eye(3)
    overlap = mode_overlap_diagnostics(candidate, reference)

    assert [(left, right) for left, right, _value in overlap.assignment] == [
        (1, 1),
        (2, 2),
        (3, 3),
    ]
    assert [value for _left, _right, value in overlap.assignment] == pytest.approx(
        [np.cos(theta), np.cos(theta), 1.0]
    )
    assert overlap.min_assigned_overlap == pytest.approx(np.cos(theta))


def test_adaptive_multilevel_ranking_enforces_symmetry_and_fragments():
    low = np.asarray(
        [
            [4.0, 0.8, 0.9, 0.7],
            [0.8, 5.0, 0.6, 0.5],
            [0.9, 0.6, 6.0, 0.4],
            [0.7, 0.5, 0.4, 7.0],
        ],
        dtype=float,
    )
    metadata = (
        GFAdaptiveCoordinateMetadata("s1", family="stretch", irrep="A1", fragment_id="frag1"),
        GFAdaptiveCoordinateMetadata("b1", family="bend", irrep="A1", fragment_id="frag1"),
        GFAdaptiveCoordinateMetadata("s2", family="stretch", irrep="B2", fragment_id="frag1"),
        GFAdaptiveCoordinateMetadata("s3", family="stretch", irrep="A1", fragment_id="frag2"),
    )

    ranked = rank_adaptive_couplings(low, np.diag(low), coordinate_metadata=metadata)
    pairs = {(item.i, item.j) for item in ranked}

    assert pairs == {(0, 1)}
    assert all(item.benefit_cost > 0.0 for item in ranked)


def test_pt2_ranking_uses_scaled_l0_couplings_and_l1_diagonal_separations():
    low = np.asarray(
        [
            [4.0, 0.4, 0.2],
            [0.4, 9.0, 0.3],
            [0.2, 0.3, 16.0],
        ],
        dtype=float,
    )
    high_diagonal = np.asarray([8.0, 8.1, 32.0], dtype=float)

    ranked = rank_adaptive_couplings(
        low,
        high_diagonal,
        ranking_strategy="pt2",
    )

    # The nearly degenerate L1 diagonal pair ranks first even though another
    # admissible L0 coupling is larger after diagonal scaling.
    assert [(item.i, item.j) for item in ranked] == [(0, 1), (1, 2), (0, 2)]
    expected_coupling = 0.4 * np.sqrt((8.0 / 4.0) * (8.1 / 9.0))
    assert ranked[0].score == pytest.approx(expected_coupling**2 / 0.1)
    assert ranked[0].benefit_cost == pytest.approx(ranked[0].score)
    assert "l1_diagonal_separation" in ranked[0].reason


def test_pt2_ranking_regularizes_exact_l1_diagonal_degeneracy():
    low = np.asarray([[4.0, 0.5], [0.5, 9.0]], dtype=float)
    high_diagonal = np.asarray([8.0, 8.0], dtype=float)

    ranked = rank_adaptive_couplings(
        low,
        high_diagonal,
        ranking_strategy="pt2",
        pt2_denominator_floor=1.0e-3,
    )

    expected_coupling = 0.5 * np.sqrt((8.0 / 4.0) * (8.0 / 9.0))
    assert len(ranked) == 1
    assert ranked[0].score == pytest.approx(expected_coupling**2 / (8.0e-3))
    assert "l1_diagonal_separation=0" in ranked[0].reason
    assert "denominator=0.008" in ranked[0].reason


def test_adaptive_multilevel_without_l1_matrix_only_ranks_candidates():
    low = np.asarray([[4.0, 0.5], [0.5, 9.0]], dtype=float)
    result = adaptive_multilevel_refinement(
        low,
        np.eye(2),
        np.asarray([5.0, 8.0], dtype=float),
        coordinate_metadata=(
            GFAdaptiveCoordinateMetadata("q1", family="stretch", irrep="A1"),
            GFAdaptiveCoordinateMetadata("q2", family="bend", irrep="A1"),
        ),
    )

    assert result.stop_reason == "NO_HIGH_LEVEL_MATRIX"
    assert result.acquired_pairs == ()
    assert [(candidate.i, candidate.j) for candidate in result.candidates] == [(0, 1)]
    assert np.diag(result.final_force_constants).tolist() == pytest.approx([5.0, 8.0])


def test_adaptive_multilevel_refinement_acquires_l1_elements_and_improves_reference_error():
    low = np.asarray(
        [
            [4.0, 0.2, 0.1],
            [0.2, 7.0, 0.3],
            [0.1, 0.3, 10.0],
        ],
        dtype=float,
    )
    high = np.asarray(
        [
            [5.0, 1.2, 0.1],
            [1.2, 8.0, 0.3],
            [0.1, 0.3, 11.0],
        ],
        dtype=float,
    )
    metadata = (
        GFAdaptiveCoordinateMetadata(
            "q1", family="stretch", irrep="A1", fragment_id="f", neighbors=(1,)
        ),
        GFAdaptiveCoordinateMetadata(
            "q2", family="bend", irrep="A1", fragment_id="f", neighbors=(0, 2)
        ),
        GFAdaptiveCoordinateMetadata(
            "q3", family="torsion", irrep="A1", fragment_id="f", neighbors=(1,)
        ),
    )

    result = adaptive_multilevel_refinement(
        low,
        np.eye(3),
        np.diag(high),
        high_level_force_constants=high,
        coordinate_metadata=metadata,
        stopping=GFAdaptiveStoppingCriteria(max_cycles=1, batch_size=1),
        objective_weights=GFAdaptiveObjectiveWeights(frequency=1.0, mode_overlap=0.0, cost=0.0),
        scale_to_cm=False,
    )

    initial_validation = validate_adaptive_refinement(
        result.initial_force_constants,
        np.eye(3),
        high,
        scale_to_cm=False,
    )
    assert len(result.acquired_pairs) == 1
    acquired_i, acquired_j = result.acquired_pairs[0]
    assert result.validation is not None
    assert result.validation.frequency_metrics.rms_delta_cm < (
        initial_validation.frequency_metrics.rms_delta_cm
    )
    assert result.final_force_constants[acquired_i, acquired_j] == pytest.approx(
        high[acquired_i, acquired_j]
    )


def test_adaptive_multilevel_refinement_rolls_back_when_cost_objective_worsens():
    low = np.asarray([[4.0, 0.5], [0.5, 9.0]], dtype=float)
    high = np.asarray([[5.0, 0.7], [0.7, 10.0]], dtype=float)
    result = adaptive_multilevel_refinement(
        low,
        np.eye(2),
        np.diag(high),
        high_level_force_constants=high,
        coordinate_metadata=(
            GFAdaptiveCoordinateMetadata("q1", irrep="A1"),
            GFAdaptiveCoordinateMetadata("q2", irrep="A1"),
        ),
        stopping=GFAdaptiveStoppingCriteria(max_cycles=1),
        objective_weights=GFAdaptiveObjectiveWeights(frequency=0.0, mode_overlap=0.0, cost=1.0),
        scale_to_cm=False,
    )

    assert result.acquired_pairs == ()
    assert result.cycles[0].stop_reason == "ROLLBACK"
    assert result.final_force_constants[0, 1] == pytest.approx(result.initial_force_constants[0, 1])


def test_adaptive_multilevel_refinement_rejects_poor_sonic_conditioning():
    with pytest.raises(ValueError, match="conditioning"):
        adaptive_multilevel_refinement(
            np.diag([4.0, 9.0]),
            np.diag([1.0, 1.0e-14]),
            np.asarray([4.0, 9.0], dtype=float),
            condition_threshold=1.0e-8,
        )


def test_zero_offdiagonal_prediction_has_undefined_correlation():
    low = np.diag([4.0, 9.0, 16.0])
    high = np.asarray(
        [[5.0, 0.4, -0.2], [0.4, 10.0, 0.3], [-0.2, 0.3, 18.0]],
        dtype=float,
    )
    scan = adaptive_convergence_scan(
        low,
        np.eye(3),
        high,
        acquired_pair_counts=(0,),
        scale_to_cm=False,
    )

    assert scan.geometric_scaling.off_diagonal_relative_rms_error == pytest.approx(1.0)
    assert np.isnan(scan.geometric_scaling.off_diagonal_correlation)


def test_pulay_scaling_preview_reports_rules_and_final_assignments(tmp_path):
    labels = ("GIC001 R(1,2)", "GIC002 R(1,3)", "GIC003 A(2,1,3)")
    names = ("A1Str0001", "A1Str0002", "A1Bend0001")
    scale_file = tmp_path / "scale.txt"
    scale_file.write_text(
        "default 1.0\nclass CH_stretches 0.95 R(1,2)|R(1,3)\n",
        encoding="utf-8",
    )

    preview = pulay_scaling_preview(
        3,
        labels=labels,
        names=names,
        scale_path=scale_file,
        scale_class_records=("bends:0.90:Bend",),
    )
    text = format_gf_scaling_preview(preview)

    assert preview.changed_count == 3
    assert [rule.name for rule in preview.rules] == ["default", "CH_stretches", "bends"]
    assert preview.rules[1].matches == (1, 2)
    assert preview.rules[1].family == "stretch"
    assert [(item.identifier, item.factor, item.source) for item in preview.assignments] == [
        ("GIC001", pytest.approx(0.95), "class CH_stretches"),
        ("GIC002", pytest.approx(0.95), "class CH_stretches"),
        ("GIC003", pytest.approx(0.90), "class bends"),
    ]
    assert "TRINITY Pulay scaling preview" in text
    assert "class    CH_stretches" in text
    assert "GIC003" in text


def test_gf_scaling_preview_reads_frozen_xyzin_gics(tmp_path):
    source = MOLECULES / "h2ocart.inp"
    xyzin = tmp_path / "h2o.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin)

    preview = gf_scaling_preview_from_xyzin(
        xyzin,
        scale_class_records=("stretches:0.97:Str",),
    )
    text = format_gf_scaling_preview(preview)

    assert preview.xyzin_path == xyzin
    assert preview.assignments
    assert any(item.source == "class stretches" for item in preview.assignments)
    assert any(item.factor == pytest.approx(0.97) for item in preview.assignments)
    assert "Frozen xyzin:" in text


def test_legacy_discrete_nonbonded_correction_excludes_12_13_and_scales_14_terms():
    coords = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    atomic_numbers = np.asarray([1, 1, 1, 1], dtype=int)
    charges = np.asarray([1.0, -1.0, 1.0, -1.0], dtype=float)
    bonds = ((1, 2), (2, 3), (3, 4))

    zero_14 = nonbonded_cartesian_hessian_correction(
        coords,
        atomic_numbers,
        bonds,
        charges=charges,
        electrostatic=True,
        uff_vdw=True,
        one_four_scale=0.0,
        topology_scaling="discrete_graph",
    )
    half_14 = nonbonded_cartesian_hessian_correction(
        coords,
        atomic_numbers,
        bonds,
        charges=charges,
        electrostatic=True,
        uff_vdw=True,
        one_four_scale=0.5,
        topology_scaling="discrete_graph",
    )
    full_14 = nonbonded_cartesian_hessian_correction(
        coords,
        atomic_numbers,
        bonds,
        charges=charges,
        electrostatic=True,
        uff_vdw=True,
        one_four_scale=1.0,
        topology_scaling="discrete_graph",
    )

    assert np.allclose(zero_14, 0.0)
    assert np.allclose(half_14, 0.5 * full_14)
    assert np.allclose(half_14, half_14.T)


def test_xyzin_gf_report_runs_from_fchk_and_frozen_gics(tmp_path):
    source = MOLECULES / "h2ocart.inp"
    xyzin = tmp_path / "h2o.xyzin"
    scale = tmp_path / "scale.txt"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin)
    scale.write_text("GIC003 0.90\n", encoding="utf-8")

    report = run_xyzin_gf_report_from_fchk(
        GF_FIXTURES / "h2o.fchk",
        xyzin,
        scale_path=scale,
        local=True,
        force_threshold=1.0e-12,
    )
    written = write_csv_tables(report, tmp_path / "csv", prefix="gic_gf")
    section = write_gf_ped_section_from_report(
        xyzin,
        report,
        source_kind="fchk",
        source_path=GF_FIXTURES / "h2o.fchk",
        report_path=tmp_path / "gf.report",
        csv_dir=tmp_path / "csv",
    )
    reread = read_gf_ped_section(xyzin)

    assert "TRINITY harmonic analysis from SMITH-generated SONIC coordinates" in report.text
    assert "Frozen xyzin:" in report.text
    assert "Pulay Hessian scaling: applied" in report.text
    assert "Matrix model: LOCAL" in report.text
    assert "Force-constant threshold:" in report.text
    assert len(report.result.frequencies_cm) == definition.rank
    assert np.all(np.isfinite(report.result.frequencies_cm))
    assert report.result.ped.values.shape == (definition.rank, definition.rank)
    assert (tmp_path / "csv" / "gic_gf_frequencies.csv").is_file()
    assert "ped.csv" in written
    assert "g_inverse.csv" in written
    assert "large_amplitude_coordinates.csv" in written
    assert "large_amplitude_blocks.csv" in written
    assert "large_amplitude_g_inverse_blocks.csv" in written
    assert section.source_kind == "fchk"
    assert reread.source_path == GF_FIXTURES / "h2o.fchk"
    assert reread.report_path == tmp_path / "gf.report"
    assert len(reread.modes) == definition.rank
    assert len(reread.gics) == definition.rank
    assert len(reread.gics[0].ped) == definition.rank


def test_acquired_force_constants_run_gf_ped_with_cv_corrected_metric(tmp_path):
    source = MOLECULES / "h2ocart.inp"
    xyzin = tmp_path / "h2o.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin)
    hessian_input = hessian_input_from_gaussian_fchk(GF_FIXTURES / "h2o.fchk")
    l0 = gf_from_acquired_force_constants_and_xyzin(
        np.diag([1.0, 1.0, 1.0]),
        hessian_input,
        xyzin,
    )
    acquired = reconstruct_force_constants_with_acquired_offdiagonals(
        l0.force_constants,
        np.diag(l0.force_constants),
    )

    result = gf_from_acquired_force_constants_and_xyzin(
        acquired,
        hessian_input,
        xyzin,
        cv_correction=True,
    )

    assert result.matrix_model == "ACQUIRED_L1"
    assert "CV_RADIAL" in result.coordinate_source
    assert result.frequencies_cm.shape == l0.frequencies_cm.shape
    assert result.ped.values.shape == (len(result.gic_labels), len(result.frequencies_cm))
    assert np.all(np.isfinite(result.g_matrix))


def test_acquired_sonic_force_constants_retain_bohr_metric_units(tmp_path):
    from matrix_architect import cartesian_hessian_to_internal
    from matrix_gaussian import read_gaussian_fchk
    from matrix_smith import write_sonic_build_sections_from_cartesian

    fchk = GF_FIXTURES / "h2o.fchk"
    xyzin = tmp_path / "h2o_from_fchk.xyzin"
    definition = write_sonic_build_sections_from_cartesian(
        fchk,
        xyzin,
        source_kind="fchk",
        symmetrize=True,
    )
    native = read_gaussian_fchk(fchk)
    hessian_input = native.to_hessian_input()
    force_constants, _audit = cartesian_hessian_to_internal(
        definition,
        native.cartesian_coordinates_bohr * BOHR_TO_ANGSTROM,
        native.cartesian_gradient_hartree_per_bohr,
        hessian_input.cartesian_hessian,
    )

    acquired = gf_from_acquired_force_constants_and_xyzin(
        force_constants,
        hessian_input,
        xyzin,
        block_by_irrep=True,
    )

    np.testing.assert_allclose(
        np.sort(acquired.frequencies_cm),
        np.sort(native.harmonic_frequencies_cm),
        rtol=0.0,
        atol=0.5,
    )


def test_xyzin_gf_report_applies_cv_correction_with_symmetrized_gics(tmp_path):
    source = MOLECULES / "h2ocart.inp"
    xyzin = tmp_path / "h2o_sym.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)

    report = run_xyzin_gf_report_from_fchk(
        GF_FIXTURES / "h2o.fchk",
        xyzin,
        cv_correction=True,
    )

    assert "CV_RADIAL_GAUSSIAN" in report.result.coordinate_source
    assert "CV_RADIAL_GAUSSIAN" in report.text
    assert len(report.result.frequencies_cm) == definition.rank
    assert np.all(np.isfinite(report.result.frequencies_cm))
    assert report.result.b_matrix.shape == (definition.rank, 9)


def test_xyzin_gf_report_can_use_symmetry_blocks(tmp_path):
    source = MOLECULES / "h2ocart.inp"
    xyzin = tmp_path / "h2o.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)

    report = run_xyzin_gf_report_from_fchk(
        GF_FIXTURES / "h2o.fchk",
        xyzin,
        block_by_irrep=True,
    )

    assert "IRREP_BLOCKS" in report.result.matrix_model
    assert report.result.block_labels
