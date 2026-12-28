from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from matrix_rovib import (
    EigensolverWorkspace,
    apply_operator,
    assemble_operator,
    calpgm_level_jacobians,
    calpgm_coupled_block_diagonal,
    apply_calpgm_coupled_block,
    assemble_calpgm_coupled_block,
    assemble_calpgm_coupled_sparse,
    calpgm_native_matrix,
    calpgm_qm_parameter_constraints,
    calpgm_qm_parameter_priors,
    calpgm_transition_catalog,
    compile_calpgm_block,
    decode_calpgm_identifier,
    fit_calpgm_native,
    read_eigensolver_workspace,
    read_calpgm_aggregate_map,
    read_calpgm_parameters,
    solve_calpgm_native,
    track_calpgm_solution,
    write_eigensolver_workspace,
)
from matrix_rovib.native_rotor import angular_momentum_operators
from tools import matrix_run


FIXTURES = Path(__file__).parent / "fixtures" / "lock"


def _rigid_model(A=10_000.0, B=6_000.0, C=4_000.0):
    parameters = [
        {"identifier": identifier, "value": value, "label": label, "ratio_constrained": False}
        for identifier, value, label in (
            (10000, A, "A"),
            (20000, B, "B"),
            (30000, C, "C"),
        )
    ]
    return {
        "schema": "matrix.lock.calpgm_model.v1",
        "options": [{"nvib": 1, "spin_degeneracy_code": 0}],
        "control": {"parameter_count": 3},
        "parameters": parameters,
    }


def test_calpgm_factorized_block_matches_dense_operator_sum():
    model = _rigid_model()
    block = compile_calpgm_block(model, 2)
    dense = assemble_operator(block.operator_model)
    reference = np.zeros_like(dense)
    for parameter in model["parameters"]:
        code = decode_calpgm_identifier(parameter["identifier"], state_count=1)
        reference += parameter["value"] * calpgm_native_matrix(
            code,
            angular_momentum_operators(2),
            state_count=1,
            spin_twice=(),
        )
    assert np.allclose(dense, reference)
    vector = np.linspace(0.0, 1.0, block.dimension).astype(complex)
    assert np.allclose(apply_operator(block.operator_model, vector, backend="python"), dense @ vector)


def test_calpgm_catalog_keeps_absorption_to_smaller_j():
    model = _rigid_model(A=281970.56, B=38833.99, C=34004.24)
    solved = solve_calpgm_native(model, J_values=(3, 4))
    lines = calpgm_transition_catalog(
        solved, dipole_debye=(1.0, 0.0, 0.0), temperature_K=300.0
    )
    cross_ladder = [
        row for row in lines
        if row["lower_J"] == 4 and row["upper_J"] == 3
        and 690_000 < row["frequency_MHz"] < 694_000
    ]
    assert len(cross_ladder) == 1
    assert cross_ladder[0]["line_strength_D2"] > 0.0
    ids = {
        (row["lower_J"], row["lower_level"], row["upper_J"], row["upper_level"])
        for row in lines
    }
    assert len(ids) == len(lines)
    assert all((ju, u, jl, l) not in ids for jl, l, ju, u in ids)


def test_coupled_calpgm_matrix_free_getqq_matches_dense_spin_solver():
    model = read_calpgm_parameters(FIXTURES / "ch3o_2025_spfit.par")
    aggregate = read_calpgm_aggregate_map(FIXTURES / "ch3o_2025_spfit.fit")
    compiled = compile_calpgm_block(model, 2, aggregate_map=aggregate, n_max=5)
    block = compiled.coupled_block
    dense = assemble_calpgm_coupled_block(block)
    sparse = assemble_calpgm_coupled_sparse(block)
    rng = np.random.default_rng(20261017)
    vector = rng.normal(size=block.dimension) + 1j * rng.normal(size=block.dimension)

    assert np.allclose(
        apply_calpgm_coupled_block(block, vector), dense @ vector, atol=5.0e-9
    )
    assert np.allclose(sparse.toarray(), dense, atol=5.0e-9)
    assert np.allclose(
        calpgm_coupled_block_diagonal(block), np.diag(dense).real, atol=5.0e-9
    )
    dense_result = solve_calpgm_native(
        model,
        F_values=(2,),
        aggregate_map=aggregate,
        levels_per_block=8,
        matrix_free_threshold=10_000,
        n_max=5,
    )
    from matrix_rovib.adaptive_solver import AdaptiveSolverPolicy
    # Resolve below the unchanged absolute residual gate in MHz.
    sparse_result = solve_calpgm_native(
        model,
        F_values=(2,),
        aggregate_map=aggregate,
        levels_per_block=8,
        matrix_free_threshold=1,
        policy=AdaptiveSolverPolicy(dense_max_dimension=1, tolerance=1.0e-11),
        n_max=5,
    )
    assert "scipy-eigsh" in sparse_result.blocks[0].backend
    assert np.allclose(
        sparse_result.blocks[0].energies_MHz,
        dense_result.blocks[0].energies_MHz,
        atol=5.0e-7,
    )
    assert np.max(sparse_result.blocks[0].residual_norms_MHz) < 1.0e-6


def test_calpgm_native_solver_tracking_jacobian_intensities_and_workspace(tmp_path):
    model = _rigid_model()
    workspace = EigensolverWorkspace()
    reference = solve_calpgm_native(
        model,
        J_values=range(3),
        levels_per_block=None,
        workspace=workspace,
        workers=2,
    )
    shifted = solve_calpgm_native(
        model,
        J_values=range(3),
        levels_per_block=None,
        parameters={"A": 10_000.1},
        workspace=workspace,
        workers=2,
    )
    tracked, diagnostics = track_calpgm_solution(reference, shifted)
    assert min(item.minimum_principal_overlap for item in diagnostics.values()) > 0.999
    derivatives = calpgm_level_jacobians(tracked, backend="python")
    assert derivatives[2][0] == ("A", "B", "C")
    assert derivatives[2][1].shape == (5, 3)
    lines = calpgm_transition_catalog(
        reference,
        dipole_debye=(1.0, 0.5, 0.2),
        temperature_K=20.0,
    )
    assert lines
    assert max(item["relative_intensity"] for item in lines) == pytest.approx(100.0)

    target = write_eigensolver_workspace(tmp_path / "workspace.npz", workspace)
    restored = read_eigensolver_workspace(target)
    assert restored.vectors.keys() == workspace.vectors.keys()
    assert all(
        np.allclose(restored.vectors[key], workspace.vectors[key])
        for key in workspace.vectors
    )


def test_calpgm_native_fit_recovers_general_rigid_parameters_and_qm_priors(tmp_path):
    model = _rigid_model(9_800.0, 6_200.0, 3_900.0)
    truth = solve_calpgm_native(
        model,
        J_values=range(3),
        levels_per_block=None,
        parameters={"A": 10_000.0, "B": 6_000.0, "C": 4_000.0},
    )
    by_J = {block.J: block for block in truth.blocks}
    observations = []
    for J in (1, 2):
        for level, energy in enumerate(by_J[J].energies_MHz):
            observations.append(
                {
                    "lower": {"J": 0, "level": 0},
                    "upper": {"J": J, "level": level},
                    "frequency_MHz": float(energy - by_J[0].energies_MHz[0]),
                    "uncertainty_MHz": 0.01,
                }
            )
    seed = {
        "schema": "matrix.lock.qm_seed.v1",
        "parameters": [
            {"path": "calpgm.parameters.A", "value": 9_950.0, "sigma": 500.0},
            {"path": "calpgm.parameters.B", "value": 6_050.0, "sigma": 500.0},
            {"path": "calpgm.parameters.C", "value": 4_050.0, "sigma": 500.0},
        ],
        "predicates": [
            {
                "name": "rotational-constants",
                "path_pattern": "calpgm.parameters.*",
                "sigma": 1000.0,
            }
        ],
    }
    assert set(calpgm_qm_parameter_priors(model, seed)) == {"A", "B", "C"}
    constraints = calpgm_qm_parameter_constraints(model, seed)
    assert sum(item["kind"] == "predicate" for item in constraints) == 3
    checkpoint = tmp_path / "fit-checkpoint.json"
    result = fit_calpgm_native(
        model,
        {
            "schema": "matrix.lock.calpgm_native_fit.v1",
            "variables": ["A", "B", "C"],
            "scales": {"A": 500.0, "B": 500.0, "C": 500.0},
            "observations": observations,
            "qm_seed": seed,
            "loss": "linear",
            "maximum_evaluations": 30,
        },
        checkpoint=checkpoint,
    )
    assert result["status"] == "converged"
    assert result["analytic_jacobian"]
    assert result["parameters"]["A"] == pytest.approx(10_000.0, abs=0.1)
    assert result["parameters"]["B"] == pytest.approx(6_000.0, abs=0.1)
    assert result["parameters"]["C"] == pytest.approx(4_000.0, abs=0.1)
    assert result["predicate_count"] == 3
    assert checkpoint.is_file()
    assert checkpoint.with_suffix(".json.npz").is_file()
    resumed = fit_calpgm_native(
        model,
        {
            "schema": "matrix.lock.calpgm_native_fit.v1",
            "variables": ["A", "B", "C"],
            "scales": {"A": 500.0, "B": 500.0, "C": 500.0},
            "observations": observations,
            "qm_seed": seed,
            "loss": "linear",
            "maximum_evaluations": 3,
        },
        checkpoint=checkpoint,
    )
    assert resumed["resumed_from_checkpoint"]
    root = Path(__file__).resolve().parents[1]
    schema = json.loads(
        (root / "docs/schemas/matrix.lock.calpgm_native_fit_result.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(resumed)


def test_calpgm_native_fit_reports_an_unobservable_energy_origin():
    model = _rigid_model()
    model["parameters"].insert(0, {
        "identifier": 99,
        "value": 123.0,
        "label": "E",
        "ratio_constrained": False,
    })
    model["control"]["parameter_count"] = 4
    truth = solve_calpgm_native(model, J_values=range(2), levels_per_block=None)
    observations = [
        {
            "lower": {"J": 0, "level": 0},
            "upper": {"J": 1, "level": level},
            "frequency_MHz": float(energy - truth.blocks[0].energies_MHz[0]),
            "uncertainty_MHz": 0.01,
        }
        for level, energy in enumerate(truth.blocks[1].energies_MHz)
    ]
    result = fit_calpgm_native(model, {
        "schema": "matrix.lock.calpgm_native_fit.v1",
        "variables": ["E", "A", "B", "C"],
        "scales": {"E": 1.0, "A": 10.0, "B": 10.0, "C": 10.0},
        "initial_parameters": {"E": 124.0, "A": 9_999.0,
                               "B": 5_999.0, "C": 3_999.0},
        "observations": observations,
        "loss": "linear",
        "maximum_evaluations": 20,
    })
    assert result["status"] == "converged"
    assert result["frozen_unobservable_variables"] == ["E"]
    assert result["unidentifiable_parameters"] == ["E"]
    assert result["parameter_standard_errors"]["E"] is None


def test_calpgm_native_cli_writes_schema_valid_levels_and_lines(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result_path = tmp_path / "levels.json"
    lines_path = tmp_path / "lines.json"
    checkpoint = tmp_path / "workspace.npz"
    rc = matrix_run.main(
        [
            "lock",
            "native-calpgm",
            str(FIXTURES / "ch3o_2025_spfit.par"),
            "--fit-file",
            str(FIXTURES / "ch3o_2025_spfit.fit"),
            "--f-max",
            "1",
            "--levels-per-block",
            "8",
            "--workers",
            "2",
            "--checkpoint",
            str(checkpoint),
            "--dipole-debye",
            "1.0",
            "0.2",
            "0.1",
            "--lines",
            str(lines_path),
            "--out",
            str(result_path),
        ]
    )
    assert rc == 0
    payload = json.loads(result_path.read_text())
    schema = json.loads(
        (root / "docs/schemas/matrix.lock.calpgm_native_result.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(payload)
    line_payload = json.loads(lines_path.read_text())
    line_schema = json.loads(
        (root / "docs/schemas/matrix.lock.calpgm_native_catalog.v1.json").read_text()
    )
    Draft202012Validator(line_schema).validate(line_payload)
    assert line_payload["transitions"]
    assert checkpoint.is_file()


def test_calpgm_aggregate_map_cli_writes_schema_valid_artifact(tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "aggregate-map.json"
    rc = matrix_run.main([
        "lock", "map-calpgm", str(FIXTURES / "ch3o_2025_spfit.fit"),
        "--out", str(output),
    ])

    assert rc == 0
    payload = json.loads(output.read_text())
    schema = json.loads(
        (root / "docs/schemas/matrix.lock.calpgm_aggregate_map.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(payload)
    assert payload["unique_state_count"] == 32
