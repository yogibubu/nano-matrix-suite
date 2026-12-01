from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from matrix_dvr import lam_rotation_surface_from_scan_files
from matrix_rovib import (
    LAMRotationSurface,
    LAMRotationSymmetry,
    FiniteMolecularSymmetryGroup,
    MolecularSymmetryIrrep,
    LOCK_LAM_ROTATION_SURFACE_SCHEMA,
    NativeRotorParameters,
    PermutationInversionSymmetry,
    InternalRotorLAM,
    MultiLAMFourierTerm,
    MultiLAMP1RotationAnticommutatorTerm,
    MultiLAMP1RotationCubicTerm,
    MultiLAMP2RotationTerm,
    MultiTopRAMParameters,
    RAMOneTopParameters,
    build_qm_seeded_lam_request,
    diagonalize_rotor,
    fit_ram36_nonlinear,
    lam_rotation_transitions,
    lock_native_available,
    read_lam_rotation_surface,
    ram_one_top_surface,
    ram_multi_top_surface,
    rho_axis_frame,
    solve_lam_rotation,
    solve_ram_one_top_k_contracted,
    track_ram_states_by_overlap,
    write_lam_rotation_surface,
)
from matrix_rovib import (
    LOCK_LINE_FIELDS,
    LOCK_LINES_SCHEMA,
    LOCKWorkflowRequest,
    run_lock_workflow,
)


def test_lock_native_rigid_rotor_has_asymmetric_top_j1_levels():
    parameters = NativeRotorParameters(A_MHz=10_000.0, B_MHz=6_000.0, C_MHz=4_000.0)

    block = diagonalize_rotor(parameters, 1)

    assert block.energies_MHz == pytest.approx([10_000.0, 14_000.0, 16_000.0])


def test_high_j_asymmetric_top_assignments_are_complete_and_unique():
    parameters = NativeRotorParameters(
        610273.080837168,
        33513.7705293567,
        31671.690476385,
        (
            -0.115314314999399,
            -3.45468285958303,
            -123.57386142231,
            -0.00611477323386208,
            -0.000806826251918652,
        ),
        reduction="A",
    )
    assignments = diagonalize_rotor(parameters, 7).assignments
    expected = {(Ka, Kc) for Ka in range(8) for Kc in (7 - Ka, 7 - Ka + 1) if 0 <= Kc <= 7}

    assert len(assignments) == 15
    assert {(Ka, Kc) for Ka, Kc, _parity in assignments} == expected


def test_lock_constant_surface_separates_lam_and_rotation():
    q = np.arange(8, dtype=float) * (2.0 * np.pi / 8.0)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=np.zeros(8),
        F_MHz=np.full((8, 1, 1), 100.0),
        rho=np.zeros((8, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (8, 3, 3)),
        periodic=(True,),
    )

    result = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=3)

    assert result.blocks[0].energies_MHz == pytest.approx([0.0, 100.0, 100.0], abs=1e-9)
    assert result.blocks[1].energies_MHz[:3] == pytest.approx(
        [10_000.0, 10_100.0, 10_100.0], abs=1e-8
    )
    assert result.hermiticity_error_MHz < 1e-9


def test_production_lam_rotation_solver_accepts_generic_molecular_actions():
    q = np.arange(8, dtype=float) * (2.0 * np.pi / 8.0)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=np.zeros(8),
        F_MHz=np.full((8, 1, 1), 100.0),
        rho=np.zeros((8, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (8, 3, 3)),
        periodic=(True,),
    )
    group = FiniteMolecularSymmetryGroup(
        name="C2",
        operations=("E", "C2"),
        multiplication_table=((0, 1), (1, 0)),
        irreps=(
            MolecularSymmetryIrrep("A", 1, (1, 1)),
            MolecularSymmetryIrrep("B", 1, (1, -1)),
        ),
        identity_irrep="A",
    )
    symmetry = LAMRotationSymmetry(
        group=group,
        primitive_lam_actions=(np.eye(8), np.eye(8)),
        rotational_actions={0: (np.ones((1, 1)), np.ones((1, 1)))},
    )

    reference = solve_lam_rotation(surface, j_values=(0,), lam_state_count=3)
    reduced = solve_lam_rotation(
        surface, j_values=(0,), lam_state_count=3, rovibrational_symmetry=symmetry
    )

    assert "symmetry-blocked" in reduced.diagonalizer_backends
    assert reduced.blocks[0].energies_MHz == pytest.approx(reference.blocks[0].energies_MHz)


def test_two_lam_production_solver_resolves_nonabelian_irreps():
    permutations = (
        (0, 1, 2), (1, 2, 0), (2, 0, 1),
        (1, 0, 2), (0, 2, 1), (2, 1, 0),
    )
    lookup = {row: index for index, row in enumerate(permutations)}
    table = tuple(tuple(
        lookup[tuple(left[right[index]] for index in range(3))]
        for right in permutations
    ) for left in permutations)
    group = FiniteMolecularSymmetryGroup(
        name="S3 generic two-LAM qualification",
        operations=("E", "r", "r2", "s1", "s2", "s3"),
        multiplication_table=table,
        irreps=(
            MolecularSymmetryIrrep("A1", 1, (1, 1, 1, 1, 1, 1)),
            MolecularSymmetryIrrep("A2", 1, (1, 1, 1, -1, -1, -1)),
            MolecularSymmetryIrrep("E", 2, (2, -1, -1, 0, 0, 0)),
        ),
    )
    q = np.arange(3, dtype=float) * (2 * np.pi / 3)
    surface = LAMRotationSurface(
        coordinates=(q, q), potential_MHz=np.zeros((3, 3)),
        F_MHz=np.broadcast_to(np.diag((100.0, 70.0)), (3, 3, 2, 2)),
        rho=np.zeros((3, 3, 3, 2)),
        R_MHz=np.broadcast_to(np.diag((10_000.0, 6_000.0, 4_000.0)), (3, 3, 3, 3)),
        periodic=(True, True),
    )
    primitive = []
    for permutation in permutations:
        matrix = np.zeros((3, 3))
        for source, target in enumerate(permutation):
            matrix[target, source] = 1.0
        primitive.append(np.kron(matrix, np.eye(3)))
    symmetry = LAMRotationSymmetry(
        group, tuple(primitive), {0: tuple(np.ones((1, 1)) for _ in permutations)},
    )
    result = solve_lam_rotation(
        surface, j_values=(0,), lam_state_count=9,
        rovibrational_symmetry=symmetry,
    )
    labels = {level.rovibrational_irrep for level in result.blocks[0].levels}
    assert labels == {"A1", "E"}
    assert result.blocks[0].energies_MHz.shape == (9,)


def test_lock_higher_order_torsion_rotation_operators_have_analytic_limits():
    q = np.arange(12, dtype=float) * (2.0 * np.pi / 12.0)
    p2_metric = np.zeros((12, 1, 3, 3))
    p2_metric[:, 0, 0, 0] = 0.25
    p_cubic = np.zeros((12, 1, 3))
    p_cubic[:, 0, 0] = 0.1
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=np.zeros(12),
        F_MHz=np.full((12, 1, 1), 100.0),
        rho=np.zeros((12, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (12, 3, 3)),
        periodic=(True,),
        lam_quartic_kinetic_MHz=np.full((12, 1), 0.5),
        p2_rotational_metric_MHz=p2_metric,
        p_rotational_cubic_MHz=p_cubic,
    )

    torsion = solve_lam_rotation(surface, j_values=(0,), lam_state_count=3)
    coupled = solve_lam_rotation(surface, j_values=(1,), lam_state_count=3, workers=2)

    assert torsion.blocks[0].energies_MHz == pytest.approx([0.0, 100.5, 100.5], abs=1e-9)
    assert coupled.hermiticity_error_MHz < 1e-9
    assert np.all(np.isfinite(coupled.blocks[1].energies_MHz))


def test_ram_one_top_builder_maps_belgi_operator_conventions():
    parameters = RAMOneTopParameters.from_cm1(
        A=0.293,
        B=0.118,
        C=0.086,
        D_ab=-0.005,
        Delta_J=1.0e-8,
        Delta_JK=2.0e-8,
        Delta_K=3.0e-8,
        delta_J=4.0e-8,
        delta_K=5.0e-8,
        F=5.64,
        V3=420.0,
        V6=-9.0,
        rho=0.055,
        k5=1.0e-4,
        Fv=-2.0e-4,
        c2=-3.0e-5,
        Delta_ab=-4.0e-6,
        Lv=5.0e-7,
        Gv=-6.0e-6,
        k4=-7.0e-4,
        Nv=8.0e-5,
        HJ=1.0e-14,
        HJK=-2.0e-14,
        HKJ=3.0e-14,
        HK=9.0e-14,
        h1=-4.0e-14,
        h2=5.0e-14,
        h3=-6.0e-14,
    )
    surface = ram_one_top_surface(parameters, grid_size=48)

    assert surface.rho[:, 0, 0] == pytest.approx(parameters.rho)
    assert surface.R_MHz[:, 0, 1] == pytest.approx(parameters.D_ab)
    assert surface.quartic_distortion_MHz[0] == pytest.approx(
        [
            -parameters.Delta_J,
            -parameters.Delta_JK,
            -parameters.Delta_K,
            -parameters.delta_J,
            -parameters.delta_K,
        ]
    )
    assert surface.lam_quartic_kinetic_MHz[:, 0] == pytest.approx(parameters.k4)
    assert surface.p2_rotational_metric_MHz[:, 0, 0, 1] == pytest.approx(
        parameters.Delta_ab
    )
    assert surface.p_rotational_cubic_MHz[:, 0, 0] == pytest.approx(parameters.Lv)
    assert surface.sextic_distortion_MHz[0] == pytest.approx(
        [
            parameters.HJ,
            parameters.HJK,
            parameters.HKJ,
            parameters.HK,
            parameters.h1,
            parameters.h2,
            parameters.h3,
        ]
    )

    frame = rho_axis_frame((0.055, 0.004, 0.0))
    assert frame @ frame.T == pytest.approx(np.eye(3), abs=1.0e-12)
    assert np.linalg.det(frame) == pytest.approx(1.0)


def test_ram_k_contracted_basis_response_matches_finite_difference():
    parameters = RAMOneTopParameters.from_cm1(
        A=0.293, B=0.118, C=0.086, F=5.64, V3=420.0, V6=-9.0,
        rho=0.055, k4=-2.7e-4,
    )
    common = dict(
        j_values=(2,), k_truncation=6, torsional_states_per_symmetry=5,
        levels_per_symmetry=15,
    )
    analytic = solve_ram_one_top_k_contracted(
        parameters, compute_parameter_derivatives=True,
        contracted_basis_response=True, **common,
    ).blocks[2]
    for name, step in (("V3", 0.02), ("k4", 0.02)):
        plus = solve_ram_one_top_k_contracted(
            replace(parameters, **{name: getattr(parameters, name) + step}), **common
        ).blocks[2].energies_MHz
        minus = solve_ram_one_top_k_contracted(
            replace(parameters, **{name: getattr(parameters, name) - step}), **common
        ).blocks[2].energies_MHz
        finite = (plus - minus) / (2.0 * step)
        assert analytic.parameter_derivatives_MHz[name][:12] == pytest.approx(
            finite[:12], rel=2.0e-4, abs=2.0e-5
        )


def test_ram_k_adaptive_retention_and_overlap_tracking_are_equivalent():
    parameters = RAMOneTopParameters.from_cm1(
        A=0.293, B=0.118, C=0.086, F=5.64, V3=420.0, V6=-9.0,
        rho=0.055, k4=-2.7e-4,
    )
    common = dict(
        j_values=(1, 2),
        k_truncation=5,
        torsional_states_per_symmetry=5,
        return_state_vectors=True,
    )
    constant = solve_ram_one_top_k_contracted(
        parameters, levels_per_symmetry=15, **common
    )
    adaptive = solve_ram_one_top_k_contracted(
        parameters, levels_per_symmetry={1: 9, 2: 15}, **common
    )

    for symmetry in ("A", "E+"):
        constant_J1 = [
            level.energy_MHz
            for level in constant.blocks[1].levels
            if level.lam_symmetry == symmetry
        ][:9]
        adaptive_J1 = [
            level.energy_MHz
            for level in adaptive.blocks[1].levels
            if level.lam_symmetry == symmetry
        ]
        assert adaptive_J1 == pytest.approx(constant_J1, abs=1.0e-8)
        mapping = track_ram_states_by_overlap(
            constant, adaptive, J=2, symmetry=symmetry
        )
        assert mapping.minimum_squared_overlap == pytest.approx(1.0, abs=1.0e-10)
        assert mapping.reference_indices == mapping.current_indices

    with pytest.raises(ValueError, match="one positive count"):
        solve_ram_one_top_k_contracted(
            parameters,
            j_values=(1, 2),
            levels_per_symmetry={1: 9},
            k_truncation=5,
            torsional_states_per_symmetry=5,
        )
    with pytest.raises(ValueError, match="energy window"):
        solve_ram_one_top_k_contracted(
            parameters,
            j_values=(1,),
            return_state_vectors=True,
            state_vector_energy_window_MHz=-1.0,
        )


def test_ram36_fit_resume_reuses_saved_predictions_and_jacobian(tmp_path: Path):
    coordinates = np.asarray((-1.0, 0.0, 1.0, 2.0))
    observed = 2.5 * coordinates - 0.75
    checkpoint = tmp_path / "ram36-checkpoint.json"
    calls = {"derivatives": 0}
    accepted = []

    def evaluator(values, derivatives):
        if derivatives:
            calls["derivatives"] += 1
        predictions = values["slope"] * coordinates + values["offset"]
        jacobian = np.column_stack((coordinates, np.ones_like(coordinates)))
        return predictions, jacobian if derivatives else None

    first = fit_ram36_nonlinear(
        {"slope": 1.0, "offset": 0.0},
        observed,
        np.ones_like(observed),
        evaluator,
        parameter_scales={"slope": 1.0, "offset": 1.0},
        maximum_iterations=1,
        checkpoint=checkpoint,
        accepted_callback=lambda values: accepted.append(dict(values)),
    )
    assert checkpoint.exists()
    calls["derivatives"] = 0
    resumed = fit_ram36_nonlinear(
        {"slope": 1.0, "offset": 0.0},
        observed,
        np.ones_like(observed),
        evaluator,
        parameter_scales={"slope": 1.0, "offset": 1.0},
        maximum_iterations=1,
        checkpoint=checkpoint,
        resume=True,
        accepted_callback=lambda values: accepted.append(dict(values)),
    )

    assert resumed["training_rms_MHz"] < first["training_rms_MHz"]
    assert resumed["parameters"] == pytest.approx({"slope": 2.5, "offset": -0.75})
    assert len(resumed["history"]) == 2
    assert calls["derivatives"] == 0
    assert len(accepted) == 2
    assert accepted[-1] == pytest.approx(resumed["parameters"])


def test_qm_seed_predicates_expand_over_fitted_parameter_paths():
    seed = {
        "schema": "matrix.lock.qm_seed.v1",
        "parameters": [
            {"name": "V3", "path": "potential.cos.3", "value": 1.0, "sigma": 0.2},
            {"name": "V6", "path": "potential.cos.6", "value": 0.0, "sigma": 0.5},
            {"name": "rho", "path": "rho.0.0.scale", "value": 1.0,
             "sigma": 0.1, "fit": False},
        ],
        "predicates": [{
            "name": "torsional-surface", "path_pattern": "potential.cos.*",
            "sigma": 0.1, "source": "CCSD(T)-F12",
        }],
    }
    observations = [{
        "label": "line-1", "frequency_MHz": 1000.0, "uncertainty_MHz": 0.1,
        "lower": {"J": 0, "Ka": 0, "Kc": 0, "reference_index": 0},
        "upper": {"J": 1, "Ka": 0, "Kc": 1, "reference_index": 0},
    }]

    request = build_qm_seeded_lam_request(seed, observations, validation_fraction=0.0)

    assert [item["path"] for item in request["predicates"]] == [
        "potential.cos.3", "potential.cos.6",
    ]
    assert all(item["source"] == "CCSD(T)-F12" for item in request["predicates"])


def test_multi_lam_builder_resolves_product_symmetry_sectors():
    parameters = MultiTopRAMParameters(
        A_MHz=9_000.0, B_MHz=4_000.0, C_MHz=3_000.0,
        tops=(
            InternalRotorLAM("top-1", 1_000.0, (0.08, 0.0, 0.0), 800.0),
            InternalRotorLAM("top-2", 900.0, (0.02, 0.01, 0.0), 600.0),
        ),
        kinetic_couplings_MHz=((0.0, 25.0), (25.0, 0.0)),
        potential_couplings=(MultiLAMFourierTerm(30.0, (3, 3), ("cos", "cos")),),
        nuclear_spin_weights=(1.0,) * 9,
    )
    surface = ram_multi_top_surface(parameters, grid_sizes=(6, 6))
    result = solve_lam_rotation(
        surface, j_values=(0,), lam_state_count=18, level_count=36
    )
    sectors = {level.lam_symmetry for level in result.blocks[0].levels}

    assert surface.symmetry_sector_count == 9
    assert sectors == {
        "A/A", "A/E+", "A/E-", "E+/A", "E+/E+", "E+/E-",
        "E-/A", "E-/E+", "E-/E-",
    }


def test_multi_lam_builder_emits_general_higher_order_rotation_surfaces():
    parameters = MultiTopRAMParameters(
        A_MHz=9000.0,
        B_MHz=4000.0,
        C_MHz=3000.0,
        tops=(
            InternalRotorLAM("top-1", 1000.0, (0.08, 0.0, 0.0), 800.0),
            InternalRotorLAM("top-2", 1000.0, (0.08, 0.0, 0.0), 800.0),
        ),
        p2_rotation_couplings=(
            MultiLAMP2RotationTerm(
                0,
                ((0.5, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, -0.1)),
                (3, 3),
                ("cos", "cos"),
            ),
        ),
        p1_rotation_cubic_couplings=(
            MultiLAMP1RotationCubicTerm(1, (0.2, 0.0, 0.0), (3, 3), ("sin", "sin")),
        ),
        p1_rotation_anticommutator_couplings=(
            MultiLAMP1RotationAnticommutatorTerm(
                0, 2, 0, -0.07, (3, 3), ("cos", "cos")
            ),
        ),
        quartic_distortion_MHz=(1.0e-3, -2.0e-3, 3.0e-3, 0.0, 0.0),
        pi2_rotation_MHz=(0.01, -0.02, 0.03),
    )
    surface = ram_multi_top_surface(parameters, grid_sizes=(6, 6))
    assert np.max(np.abs(surface.p2_rotational_metric_MHz[..., 0, 0, 0])) > 0.0
    assert np.max(np.abs(surface.p_rotational_cubic_MHz[..., 1, 0])) > 0.0
    assert np.max(
        np.abs(surface.p_rotational_anticommutator_MHz[..., 0, 2, 0])
    ) > 0.0
    assert surface.quartic_distortion_MHz[..., 2].flat[0] == pytest.approx(3.0e-3)
    assert surface.pi2_rotation_MHz == pytest.approx((0.01, -0.02, 0.03))


def test_product_symmetry_survives_coupled_truncation_and_roundoff():
    parameters = MultiTopRAMParameters(
        A_MHz=9_250.0, B_MHz=4_100.0, C_MHz=2_950.0,
        tops=(
            InternalRotorLAM("top-1", 1_075.0, (0.06, 0.02, 0.0), 780.0),
            InternalRotorLAM("top-2", 1_075.0, (0.06, -0.02, 0.0), 780.0),
        ),
        potential_couplings=(MultiLAMFourierTerm(27.3, (3, 3), ("cos", "cos")),),
        nuclear_spin_weights=(1.0,) * 9,
    )
    surface = ram_multi_top_surface(parameters, grid_sizes=(12, 12))

    result = solve_lam_rotation(
        surface,
        j_values=(6,),
        lam_state_count=36,
        level_count=220,
        workers=2,
    )
    complete = solve_lam_rotation(
        surface,
        j_values=(6,),
        lam_state_count=36,
        workers=2,
    )

    sectors = {level.lam_symmetry for level in result.blocks[6].levels}
    assert len(result.blocks[6].levels) >= 220
    assert len(sectors) == 9
    assert result.hermiticity_error_MHz < 1.0e-8
    np.testing.assert_allclose(
        result.blocks[6].energies_MHz,
        complete.blocks[6].energies_MHz[: len(result.blocks[6].energies_MHz)],
        rtol=0.0,
        atol=2.0e-7,
    )


def test_lock_coupled_assignments_are_unique_within_torsional_symmetry():
    parameters = RAMOneTopParameters.from_cm1(
        A=0.29308980,
        B=0.11841455,
        C=0.08558655,
        D_ab=-0.005714,
        F=5.64,
        V3=420.3157,
        V6=-9.010,
        rho=0.0551544,
    )
    result = solve_lam_rotation(
        ram_one_top_surface(parameters, grid_size=48),
        j_values=(3,),
        lam_state_count=9,
    )

    assignments = [
        (level.lam_symmetry, level.torsional_state, level.Ka, level.Kc)
        for level in result.blocks[3].levels
    ]
    assert len(assignments) == len(set(assignments))


def test_parallel_j_blocks_match_serial_lock_solution():
    q = np.arange(36, dtype=float) * (2.0 * np.pi / 36.0)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=250.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=(1000.0 + 20.0 * np.cos(3.0 * q))[:, None, None],
        rho=np.column_stack((0.12 + 0.01 * np.cos(3.0 * q), np.zeros((36, 2))))[:, :, None],
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (36, 3, 3)),
        periodic=(True,),
        torsional_symmetry_order=3,
    )
    serial = solve_lam_rotation(
        surface, j_values=range(5), lam_state_count=9, level_count=20,
        diagonalizer_backend="scipy", workers=1,
    )
    parallel = solve_lam_rotation(
        surface, j_values=range(5), lam_state_count=9, level_count=20,
        diagonalizer_backend="scipy", workers=3,
    )

    assert parallel.hermiticity_error_MHz == pytest.approx(serial.hermiticity_error_MHz)
    assert parallel.assembly_backends == serial.assembly_backends
    assert parallel.diagonalizer_backends == serial.diagonalizer_backends
    for J in serial.blocks:
        assert parallel.blocks[J].energies_MHz == pytest.approx(
            serial.blocks[J].energies_MHz, abs=2e-8
        )


def test_lock_lam_solver_reuses_watson_centrifugal_distortion():
    q = np.arange(8, dtype=float) * (2.0 * np.pi / 8.0)
    parameters = NativeRotorParameters(
        A_MHz=10_000.0,
        B_MHz=6_000.0,
        C_MHz=4_000.0,
        quartic_MHz=(0.01, -0.02, 0.03, -0.004, 0.005),
        sextic_MHz=(1e-6, -2e-6, 3e-6, -4e-6, 5e-7, -6e-7, 7e-7),
        reduction="S",
    )
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=np.zeros(8),
        F_MHz=np.full((8, 1, 1), 100.0),
        rho=np.zeros((8, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (8, 3, 3)),
        periodic=(True,),
    )

    result = solve_lam_rotation(
        surface,
        j_values=(1,),
        lam_state_count=1,
        centrifugal_distortion=parameters,
    )

    assert result.blocks[1].energies_MHz == pytest.approx(
        diagonalize_rotor(parameters, 1).energies_MHz, abs=1e-9
    )
    assert result.distortion_model == "Watson S quartic+sextic"


def test_coordinate_dependent_watson_distortion_matches_constant_limit(tmp_path):
    q = np.arange(12, dtype=float) * (2.0 * np.pi / 12.0)
    quartic = (0.01, -0.02, 0.03, -0.004, 0.005)
    sextic = (1e-6, -2e-6, 3e-6, -4e-6, 5e-7, -6e-7, 7e-7)
    parameters = NativeRotorParameters(
        A_MHz=10_000.0,
        B_MHz=6_000.0,
        C_MHz=4_000.0,
        quartic_MHz=quartic,
        sextic_MHz=sextic,
        reduction="A",
    )
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=np.zeros(12),
        F_MHz=np.full((12, 1, 1), 100.0),
        rho=np.zeros((12, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (12, 3, 3)),
        periodic=(True,),
        quartic_distortion_MHz=np.broadcast_to(quartic, (12, 5)),
        sextic_distortion_MHz=np.broadcast_to(sextic, (12, 7)),
        distortion_reduction="A",
        lam_quartic_kinetic_MHz=np.zeros((12, 1)),
        p2_rotational_metric_MHz=np.zeros((12, 1, 3, 3)),
        p_rotational_cubic_MHz=np.zeros((12, 1, 3)),
        p_rotational_anticommutator_MHz=np.zeros((12, 1, 3, 3)),
    )

    result = solve_lam_rotation(surface, j_values=(2,), lam_state_count=1)
    assert result.blocks[2].energies_MHz == pytest.approx(
        diagonalize_rotor(parameters, 2).energies_MHz, abs=2e-8
    )
    assert result.hermiticity_error_MHz < 1e-9
    assert result.distortion_model == "coordinate-dependent Watson A quartic+sextic"

    path = write_lam_rotation_surface(tmp_path / "surface.npz", surface)
    loaded = read_lam_rotation_surface(path)
    with np.load(path, allow_pickle=False) as payload:
        assert str(payload["schema"]) == LOCK_LAM_ROTATION_SURFACE_SCHEMA
    assert loaded.distortion_reduction == "A"
    assert loaded.quartic_distortion_MHz == pytest.approx(surface.quartic_distortion_MHz)
    assert loaded.sextic_distortion_MHz == pytest.approx(surface.sextic_distortion_MHz)
    assert loaded.lam_quartic_kinetic_MHz == pytest.approx(surface.lam_quartic_kinetic_MHz)
    assert loaded.p2_rotational_metric_MHz == pytest.approx(surface.p2_rotational_metric_MHz)
    assert loaded.p_rotational_cubic_MHz == pytest.approx(surface.p_rotational_cubic_MHz)
    assert loaded.p_rotational_anticommutator_MHz == pytest.approx(
        surface.p_rotational_anticommutator_MHz
    )

    modulation = (1.0 + 0.2 * np.cos(q))[:, None]
    varying = replace(
        surface,
        quartic_distortion_MHz=np.asarray(quartic)[None, :] * modulation,
    )
    dense = solve_lam_rotation(
        varying,
        j_values=(2,),
        lam_state_count=5,
        level_count=10,
        diagonalizer_backend="scipy",
    )
    matrix_free = solve_lam_rotation(
        varying,
        j_values=(2,),
        lam_state_count=5,
        level_count=10,
        diagonalizer_backend="arpack",
    )
    assert matrix_free.blocks[2].energies_MHz == pytest.approx(
        dense.blocks[2].energies_MHz, abs=2e-6
    )


def test_coordinate_dependent_dipole_enables_torsional_sector_changes():
    q = np.arange(48, dtype=float) * (2.0 * np.pi / 48.0)
    common = dict(
        coordinates=(q,),
        potential_MHz=200.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=np.full((48, 1, 1), 1000.0),
        rho=np.zeros((48, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (48, 3, 3)),
        periodic=(True,),
        torsional_symmetry_order=3,
    )
    invariant = LAMRotationSurface(**common, dipole_au=np.broadcast_to((1.0, 0.0, 0.0), (48, 3)))
    varying_dipole = np.zeros((48, 3))
    varying_dipole[:, 0] = 1.0 + 0.5 * np.cos(q)
    varying = replace(invariant, dipole_au=varying_dipole)
    result = solve_lam_rotation(varying, j_values=(0, 1), lam_state_count=9)

    invariant_lines = lam_rotation_transitions(invariant, result)
    varying_lines = lam_rotation_transitions(varying, result)

    assert all(row["symmetry_sector_l"] == row["symmetry_sector_u"] for row in invariant_lines)
    assert any(row["symmetry_sector_l"] != row["symmetry_sector_u"] for row in varying_lines)


@pytest.mark.skipif(not lock_native_available(), reason="compiled LOCK kernel is unavailable")
def test_compiled_lock_assembly_matches_python_and_partial_eigensolver():
    q = np.arange(16, dtype=float) * (2.0 * np.pi / 16.0)
    quartic = np.zeros((16, 5))
    quartic[:, 0] = 0.01 * (1.0 + 0.2 * np.cos(q))
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=300.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=(1200.0 + 20.0 * np.cos(3.0 * q))[:, None, None],
        rho=np.column_stack((0.15 + 0.01 * np.cos(3.0 * q), np.zeros((16, 2))))[:, :, None],
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (16, 3, 3)),
        periodic=(True,),
        quartic_distortion_MHz=quartic,
    )
    reference = solve_lam_rotation(
        surface,
        j_values=(2,),
        lam_state_count=9,
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    optimized = solve_lam_rotation(
        surface,
        j_values=(2,),
        lam_state_count=9,
        level_count=12,
        assembly_backend="compiled",
        diagonalizer_backend="scipy",
    )

    assert optimized.blocks[2].energies_MHz == pytest.approx(
        reference.blocks[2].energies_MHz[:12], abs=2e-6
    )
    assert optimized.assembly_backends == ("lock-cpp",)
    assert "scipy" in optimized.diagonalizer_backends


def test_matrix_free_two_lam_diagonalizer_matches_dense_reference():
    q1 = np.arange(8, dtype=float) * (2.0 * np.pi / 8.0)
    q2 = np.linspace(-0.6, 0.6, 7)
    shape = (len(q1), len(q2))
    potential = 120.0 * (1.0 - np.cos(2.0 * q1[:, None])) + 80.0 * q2[None, :] ** 2
    F = np.broadcast_to(np.asarray([[900.0, 25.0], [25.0, 500.0]]), shape + (2, 2))
    rho = np.zeros(shape + (3, 2))
    rho[..., 0, 0] = 0.12
    rho[..., 1, 1] = 0.03
    R = np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), shape + (3, 3))
    surface = LAMRotationSurface(
        coordinates=(q1, q2),
        potential_MHz=potential,
        F_MHz=F,
        rho=rho,
        R_MHz=R,
        periodic=(True, False),
    )

    dense = solve_lam_rotation(
        surface,
        j_values=(2,),
        lam_state_count=8,
        level_count=10,
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    matrix_free = solve_lam_rotation(
        surface,
        j_values=(2,),
        lam_state_count=8,
        level_count=10,
        diagonalizer_backend="arpack",
    )

    assert matrix_free.basis.energies_MHz == pytest.approx(dense.basis.energies_MHz, abs=2e-6)
    assert matrix_free.blocks[2].energies_MHz == pytest.approx(
        dense.blocks[2].energies_MHz, abs=2e-5
    )
    assert matrix_free.assembly_backends == ("matrix-free",)
    assert matrix_free.diagonalizer_backends == ("scipy-arpack",)


def test_matrix_free_degenerate_lam_basis_is_orthonormal_and_matches_dense():
    q = np.arange(96, dtype=float) * (2.0 * np.pi / 96.0)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=350.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=(1100.0 + 40.0 * np.cos(3.0 * q))[:, None, None],
        rho=np.column_stack((0.14 + 0.01 * np.cos(3.0 * q), np.zeros((96, 2))))[:, :, None],
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (96, 3, 3)),
        periodic=(True,),
    )
    dense = solve_lam_rotation(
        surface,
        j_values=(3,),
        lam_state_count=24,
        level_count=16,
        diagonalizer_backend="scipy",
    )
    matrix_free = solve_lam_rotation(
        surface,
        j_values=(3,),
        lam_state_count=24,
        level_count=16,
        diagonalizer_backend="arpack",
    )

    gram = matrix_free.basis.vectors.conj().T @ matrix_free.basis.vectors
    # Retention completes a degenerate multiplet at the requested boundary.
    assert len(matrix_free.basis.energies_MHz) >= 24
    assert gram == pytest.approx(np.eye(len(matrix_free.basis.energies_MHz)), abs=2e-10)
    assert matrix_free.blocks[3].energies_MHz == pytest.approx(
        dense.blocks[3].energies_MHz, abs=2e-5
    )


def test_lock_labels_torsional_sectors_and_applies_spin_weights():
    q = np.arange(48, dtype=float) * (2.0 * np.pi / 48.0)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=200.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=np.full((48, 1, 1), 1000.0),
        rho=np.zeros((48, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (48, 3, 3)),
        periodic=(True,),
        torsional_symmetry_order=3,
        nuclear_spin_weights=(0.5, 0.25, 0.25),
    )

    result = solve_lam_rotation(surface, j_values=(0,), lam_state_count=9)

    assert set(result.basis.symmetry_sectors) == {0, 1, 2}
    assert {level.lam_symmetry for level in result.blocks[0].levels} == {"A", "E+", "E-"}
    assert {
        level.lam_symmetry: level.spin_weight for level in result.blocks[0].levels
    } == pytest.approx({"A": 0.5, "E+": 0.25, "E-": 0.25})


def test_permutation_inversion_species_filter_and_surface_roundtrip(tmp_path):
    q = np.linspace(-1.0, 1.0, 9)
    symmetry = PermutationInversionSymmetry(
        species=("A+", "A-"),
        multiplication_table=((0, 1), (1, 0)),
        nuclear_spin_weights=(1.0, 0.0),
        lam_sector_species=(0,),
        rotation_species_by_ka_kc_parity=(0, 1, 0, 1),
    )
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=100.0 * q**2,
        F_MHz=np.full((9, 1, 1), 800.0),
        rho=np.zeros((9, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (9, 3, 3)),
        periodic=(False,),
        permutation_inversion_symmetry=symmetry,
    )
    restored = read_lam_rotation_surface(
        write_lam_rotation_surface(tmp_path / "pi-surface.npz", surface)
    )
    assert restored.permutation_inversion_symmetry == symmetry

    result = solve_lam_rotation(
        restored, j_values=(0, 1), lam_state_count=2, level_count=12,
        diagonalizer_backend="numpy",
    )
    assert result.blocks[0].levels
    assert all(level.lam_symmetry == "A+" for block in result.blocks.values() for level in block.levels)
    assert all(level.spin_weight == pytest.approx(1.0) for block in result.blocks.values() for level in block.levels)
    assert all(level.Kc % 2 == 0 for level in result.blocks[1].levels)


def test_trinity_to_lock_workflow_writes_levels_lines_and_manifest(tmp_path):
    q = np.arange(24, dtype=float) * (2.0 * np.pi / 24.0)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=150.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=np.full((24, 1, 1), 900.0),
        rho=np.zeros((24, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (24, 3, 3)),
        periodic=(True,),
        torsional_symmetry_order=3,
        nuclear_spin_weights=(0.5, 0.25, 0.25),
    )
    surface_path = write_lam_rotation_surface(tmp_path / "surface.npz", surface)

    result = run_lock_workflow(
        LOCKWorkflowRequest(
            surface=surface_path,
            outdir=tmp_path / "run",
            j_max=1,
            lam_states=6,
            levels_per_j=12,
            dipole_au=(1.0, 0.0, 0.0),
            temperature_K=4.0,
            maximum_lam_state=0,
            assembly_backend="python",
            diagonalizer_backend="numpy",
        )
    )

    manifest = json.loads(result.manifest.read_text())
    assert manifest["schema"] == "matrix.lock.workflow.v1"
    assert manifest["artifact_schemas"] == {
        "surface": LOCK_LAM_ROTATION_SURFACE_SCHEMA,
        "levels": "matrix.lock.lam_rotation_result.v1",
        "lines": LOCK_LINES_SCHEMA,
    }
    assert result.levels.is_file()
    assert result.lines is not None and result.lines.is_file()
    with result.lines.open(newline="", encoding="utf-8") as handle:
        assert tuple(next(csv.reader(handle))) == LOCK_LINE_FIELDS
    assert result.transition_count > 0
    schema_dir = Path(__file__).resolve().parents[1] / "docs" / "schemas"
    for artifact, schema_name in (
        (result.levels, "matrix.lock.lam_rotation_result.v1.json"),
        (result.manifest, "matrix.lock.workflow.v1.json"),
    ):
        schema = json.loads((schema_dir / schema_name).read_text())
        Draft202012Validator(schema).validate(json.loads(artifact.read_text()))


def test_esalc_scan_builds_lock_metric_surface(tmp_path):
    surface_csv = tmp_path / "surface.csv"
    geometry_xyz = tmp_path / "geometry.xyz"
    grid = np.linspace(-0.2, 0.2, 5)
    atoms = ("C", "H", "H", "H")
    reference = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with surface_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bend", "energy_hartree"])
        writer.writerows((q, -40.0 + 0.01 * q * q) for q in grid)
    with geometry_xyz.open("w", encoding="utf-8") as handle:
        for q in grid:
            geometry = reference.copy()
            geometry[1] = [np.cos(q), np.sin(q), 0.2 * q]
            geometry[2] += [0.1 * q, 0.0, 0.05 * q * q]
            handle.write("4\nframe\n")
            for atom, xyz in zip(atoms, geometry, strict=True):
                handle.write(f"{atom} {xyz[0]} {xyz[1]} {xyz[2]}\n")

    surface = lam_rotation_surface_from_scan_files(
        surface_csv, geometry_xyz, ("bend",), periodic=(False,)
    )

    assert surface.grid_shape == (5,)
    assert np.min(surface.F_MHz) > 0.0
    assert np.min(np.linalg.eigvalsh(surface.R_MHz)) > 0.0
    assert surface.metadata["producer"] == "TRINITY/ESALC"


def test_lock_artifact_schema_catalog_matches_runtime_contracts():
    schema_dir = Path(__file__).resolve().parents[1] / "docs" / "schemas"
    catalog = json.loads((schema_dir / "matrix.lock.artifacts.v1.json").read_text())
    surface = json.loads((schema_dir / catalog["artifacts"]["surface"]).read_text())
    levels = json.loads((schema_dir / catalog["artifacts"]["levels"]).read_text())
    lines = json.loads((schema_dir / catalog["artifacts"]["lines"]).read_text())
    workflow = json.loads((schema_dir / catalog["artifacts"]["workflow"]).read_text())
    spectral_fit = json.loads((schema_dir / catalog["artifacts"]["spectral_fit"]).read_text())
    spectral_fit_result = json.loads(
        (schema_dir / catalog["artifacts"]["spectral_fit_result"]).read_text()
    )
    lam_fit = json.loads((schema_dir / catalog["artifacts"]["lam_spectral_fit"]).read_text())
    lam_fit_result = json.loads(
        (schema_dir / catalog["artifacts"]["lam_spectral_fit_result"]).read_text()
    )
    global_fit = json.loads((schema_dir / catalog["artifacts"]["global_spectral_fit"]).read_text())
    global_fit_result = json.loads(
        (schema_dir / catalog["artifacts"]["global_spectral_fit_result"]).read_text()
    )
    fit_validation = json.loads(
        (schema_dir / catalog["artifacts"]["fit_validation_suite"]).read_text()
    )
    differential = json.loads(
        (schema_dir / catalog["artifacts"]["ram_k_differential_audit"]).read_text()
    )
    tomography = json.loads(
        (schema_dir / catalog["artifacts"]["ram_k_operator_tomography"]).read_text()
    )
    acetone = json.loads(
        (schema_dir / catalog["artifacts"]["acetone_qm_blind_validation"]).read_text()
    )
    scientific = json.loads(
        (schema_dir / catalog["artifacts"]["scientific_qualification_suite"]).read_text()
    )

    assert surface["schema"] == LOCK_LAM_ROTATION_SURFACE_SCHEMA
    assert levels["$id"] == "matrix.lock.lam_rotation_result.v1"
    assert tuple(column["name"] for column in lines["columns"]) == LOCK_LINE_FIELDS
    assert workflow["$id"] == "matrix.lock.workflow.v1"
    assert spectral_fit["$id"] == "matrix.lock.spectral_fit.v1"
    assert spectral_fit_result["$id"] == "matrix.lock.spectral_fit_result.v1"
    assert lam_fit["$id"] == "matrix.lock.lam_spectral_fit.v1"
    assert lam_fit_result["$id"] == "matrix.lock.lam_spectral_fit_result.v1"
    assert global_fit["$id"] == "matrix.lock.global_spectral_fit.v1"
    assert global_fit_result["$id"] == "matrix.lock.global_spectral_fit_result.v1"
    assert fit_validation["$id"] == "matrix.lock.fit_validation_suite.v1"
    assert differential["$id"] == "matrix.lock.ram_k_differential_audit.v1"
    assert tomography["$id"] == "matrix.lock.ram_k_operator_tomography.v1"
    assert acetone["$id"] == "matrix.lock.acetone_qm_blind_validation.v1"
    assert scientific["$id"] == "matrix.lock.scientific_qualification_suite.v4"
