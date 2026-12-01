from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from matrix_link import (
    GeometryEvaluationService,
    OptimizerSettings,
    PointEvaluationResult,
    TypedOnicRuntime,
    coordinate_model_from_typed_onic,
    optimize_geometry,
)
from matrix_gaussian import write_gicforge_gaussian_input
from matrix_gaussian.writers import _evaluate_gaussian_gic_expression
from matrix_smith import (
    TypedOnicArtifact,
    build_audited_composite_onic_definition,
    build_exponential_map_relative_pose_block,
    build_inverse_distance_projector_block,
    build_natural_internal_block,
    build_symmetry_adapted_cartesian_block,
    evaluate_exponential_map_relative_pose_block,
    evaluate_inverse_distance_projector_block,
    evaluate_natural_internal_block,
    evaluate_symmetry_adapted_cartesian_block,
    gaussian_gic_lines_from_typed_onic_artifact,
    read_typed_onic_artifact_from_xyzin,
    write_onic_block_contract,
    write_typed_onic_artifact,
)
from tests.test_matrix_smith_m13_nh3_composite import (
    _m13_nh3_fixture,
    _nh3_natural_definition,
    _relative_pose_definition,
)


@pytest.fixture(scope="module")
def m13_nh3_link_runtimes():
    atoms, coordinates, symmetry, operations, anchors = _m13_nh3_fixture()
    natural_definition = _nh3_natural_definition(coordinates, operations)
    molecule = build_natural_internal_block(
        natural_definition,
        atom_indices_one_based=(14, 15, 16, 17),
    )
    pose_definition = _relative_pose_definition(coordinates, anchors)
    substrates = (
        build_symmetry_adapted_cartesian_block(
            atoms,
            coordinates,
            symmetry=symmetry,
            atom_indices_one_based=tuple(range(1, 14)),
            site_anchor_atom_indices_one_based=anchors,
        ),
        build_inverse_distance_projector_block(
            atoms,
            coordinates,
            symmetry=symmetry,
            atom_indices_one_based=tuple(range(1, 14)),
            site_anchor_atom_indices_one_based=anchors,
        ),
    )
    runtimes = []
    for substrate in substrates:
        pose = build_exponential_map_relative_pose_block(
            pose_definition,
            reference_block=substrate,
            moving_block=molecule,
        )
        substrate_b = (
            evaluate_symmetry_adapted_cartesian_block(substrate, coordinates).b_matrix
            if substrate.representation == "SYMMETRY_ADAPTED_CARTESIAN"
            else evaluate_inverse_distance_projector_block(substrate, coordinates).b_matrix
        )
        molecule_b = evaluate_natural_internal_block(
            molecule,
            natural_definition,
            coordinates,
        ).b_matrix
        pose_b = evaluate_exponential_map_relative_pose_block(
            pose,
            pose_definition,
            coordinates,
            reference_block=substrate,
            moving_block=molecule,
        ).b_matrix
        composite = build_audited_composite_onic_definition(
            atoms,
            coordinates,
            blocks=(substrate, molecule, pose),
            block_b_matrices=(substrate_b, molecule_b, pose_b),
            symmetry=symmetry,
            site_anchor_atom_indices_one_based=anchors,
            provenance=("LINK_M13_NH3_NATIVE_CONSUMPTION_FIXTURE",),
        )
        runtime = TypedOnicRuntime(
            composite,
            payloads={"MOL1": natural_definition, "POSE1": pose_definition},
        )
        runtimes.append(runtime)
    return coordinates, natural_definition, pose_definition, tuple(runtimes)


def test_link_consumes_both_frozen_m13_nh3_contracts_in_exact_block_order(
    m13_nh3_link_runtimes,
) -> None:
    coordinates, _natural, _pose, runtimes = m13_nh3_link_runtimes

    for runtime in runtimes:
        evaluation = runtime.evaluate(coordinates)
        assert evaluation.values.shape == (45,)
        assert evaluation.b_matrix.to_dense().shape == (45, 51)
        assert np.linalg.matrix_rank(evaluation.b_matrix.to_dense(), tol=1.0e-9) == 45
        assert tuple(item.identifier for item in evaluation.blocks) == ("SUB1", "MOL1", "POSE1")
        assert tuple(item.coordinate_slice for item in evaluation.blocks) == (
            (0, 33),
            (33, 39),
            (39, 45),
        )
        assert all(
            item.rank == item.coordinate_slice[1] - item.coordinate_slice[0]
            for item in evaluation.blocks
        )
        assert evaluation.b_matrix.row_labels == runtime.coordinate_identifiers
        assert evaluation.direct_sum_certificate.component_count == 2
        assert evaluation.direct_sum_certificate.separator_row_count == 6
        assert evaluation.direct_sum_certificate.is_nontrivial


def test_link_typed_value_only_path_does_not_build_the_full_runtime_evaluation(
    m13_nh3_link_runtimes,
    monkeypatch,
) -> None:
    coordinates, _natural, _pose, runtimes = m13_nh3_link_runtimes

    for runtime in runtimes:
        expected = runtime.evaluate(coordinates).values

        def forbidden_full_evaluation(_coordinates):
            raise AssertionError("value-only typed ONIC path rebuilt the full B matrix")

        monkeypatch.setattr(runtime, "evaluate", forbidden_full_evaluation)
        np.testing.assert_allclose(runtime._values(coordinates), expected, atol=1.0e-13)


def test_link_fails_closed_on_missing_or_changed_delegated_payload(
    m13_nh3_link_runtimes,
) -> None:
    _coordinates, natural_definition, pose_definition, runtimes = m13_nh3_link_runtimes
    composite = runtimes[0].definition

    with pytest.raises(ValueError, match="missing frozen payloads.*POSE1"):
        TypedOnicRuntime(composite, payloads={"MOL1": natural_definition})

    changed_natural = replace(
        natural_definition,
        reference_coordinates_angstrom=tuple(
            (x + 0.01, y, z) for x, y, z in natural_definition.reference_coordinates_angstrom
        ),
    )
    with pytest.raises(ValueError, match="payload (checksum|reference)"):
        TypedOnicRuntime(
            composite,
            payloads={"MOL1": changed_natural, "POSE1": pose_definition},
        )


def test_link_compiles_the_canonical_serialized_contract(
    m13_nh3_link_runtimes,
    tmp_path,
) -> None:
    coordinates, natural_definition, pose_definition, runtimes = m13_nh3_link_runtimes
    target = tmp_path / "m13_nh3.xyzin"
    target.write_text("17\nM13--NH3 LINK typed ONIC fixture\n", encoding="utf-8")
    write_typed_onic_artifact(
        target,
        runtimes[0].definition,
        payloads={"MOL1": natural_definition, "POSE1": pose_definition},
    )

    restored = TypedOnicRuntime.from_xyzin(target)
    artifact = read_typed_onic_artifact_from_xyzin(target)

    assert artifact is not None
    assert tuple(identifier for identifier, _payload in artifact.payloads) == ("MOL1", "POSE1")
    assert restored.definition == runtimes[0].definition
    assert restored.coordinate_identifiers == runtimes[0].coordinate_identifiers
    assert restored.evaluate(coordinates).values == pytest.approx(
        runtimes[0].evaluate(coordinates).values
    )


def test_typed_artifact_canonicalizes_payload_order_to_the_block_contract(
    m13_nh3_link_runtimes,
    tmp_path,
) -> None:
    _coordinates, natural_definition, pose_definition, runtimes = m13_nh3_link_runtimes
    target = tmp_path / "reordered-payloads.xyzin"
    target.write_text("17\ncanonical payload order\n", encoding="utf-8")

    artifact = write_typed_onic_artifact(
        target,
        runtimes[0].definition,
        payloads=(("POSE1", pose_definition), ("MOL1", natural_definition)),
    )

    assert tuple(identifier for identifier, _payload in artifact.payloads) == (
        "MOL1",
        "POSE1",
    )


def test_typed_cartesian_and_inverse_distance_blocks_write_gaussian_readallgic(
    m13_nh3_link_runtimes,
    tmp_path,
) -> None:
    coordinates, natural_definition, pose_definition, runtimes = m13_nh3_link_runtimes
    atoms, _fixture_coordinates, _symmetry, _operations, _anchors = _m13_nh3_fixture()
    gaussian_coordinates = [tuple(float(value) for value in row) for row in coordinates]

    for runtime in runtimes:
        representation = runtime.definition.blocks[0].representation
        prefix = "C" if representation == "SYMMETRY_ADAPTED_CARTESIAN" else "I"
        artifact = TypedOnicArtifact(
            definition=runtime.definition,
            payloads=(("MOL1", natural_definition), ("POSE1", pose_definition)),
        )
        gaussian_lines = gaussian_gic_lines_from_typed_onic_artifact(artifact)
        substrate_lines = [line for line in gaussian_lines if line.startswith(prefix)]

        assert len(substrate_lines) == runtime.definition.blocks[0].target_rank
        assert all("." not in line.split("=", 1)[0] for line in gaussian_lines)
        if prefix == "C":
            assert any("X(" in line for line in substrate_lines)
        else:
            assert all("1/R(" in line for line in substrate_lines)
        assert max(
            abs(
                _evaluate_gaussian_gic_expression(
                    line.split("=", 1)[1],
                    gaussian_coordinates,
                    {},
                )
            )
            for line in substrate_lines
        ) < 1.0e-9

        source = tmp_path / f"{representation.lower()}.xyzin"
        source.write_text(
            "17\ntyped ONIC Gaussian export\n"
            + "".join(
                f"{atom} {x:.16g} {y:.16g} {z:.16g}\n"
                for atom, (x, y, z) in zip(atoms, coordinates, strict=True)
            ),
            encoding="utf-8",
        )
        write_typed_onic_artifact(
            source,
            runtime.definition,
            payloads={"MOL1": natural_definition, "POSE1": pose_definition},
        )
        target = tmp_path / f"{representation.lower()}.gjf"
        write_gicforge_gaussian_input(source, target)
        text = target.read_text(encoding="utf-8")

        assert "readallgic" in text.lower()
        assert f"{prefix}0001" in text
        assert ("1/R(" in text) is (prefix == "I")
        assert "V0001(Inactive)" in text


def test_keymaker_launches_the_self_contained_typed_artifact_without_payload_injection(
    m13_nh3_link_runtimes,
    tmp_path,
    monkeypatch,
) -> None:
    from matrix_gui.keymaker_exploitation import _run_link
    from matrix_gui.keymaker_onic import inspect_keymaker_onic_handoff

    coordinates, natural_definition, pose_definition, runtimes = m13_nh3_link_runtimes
    atoms, _fixture_coordinates, _symmetry, _operations, _anchors = _m13_nh3_fixture()
    target = tmp_path / "m13_nh3.xyzin"
    target.write_text(
        "17\nM13--NH3 Keymaker typed ONIC fixture\n"
        + "".join(
            f"{atom} {x:.16g} {y:.16g} {z:.16g}\n"
            for atom, (x, y, z) in zip(atoms, coordinates, strict=True)
        ),
        encoding="utf-8",
    )
    write_typed_onic_artifact(
        target,
        runtimes[0].definition,
        payloads={"MOL1": natural_definition, "POSE1": pose_definition},
    )
    handoff = inspect_keymaker_onic_handoff(target, menu="exploitation")
    request_file = tmp_path / "request.json"
    result_file = tmp_path / "result.json"
    request_file.write_text("{}\n", encoding="utf-8")
    commands: list[tuple[str, ...]] = []

    def fake_run(command, **_kwargs):
        frozen = tuple(str(item) for item in command)
        commands.append(frozen)
        output = Path(frozen[frozen.index("--optimized-xyzin") + 1])
        output.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        return type("Completed", (), {"returncode": 0})()

    monkeypatch.setattr("matrix_gui.keymaker_exploitation.subprocess.run", fake_run)
    request = {
        "onic_handoff": handoff,
        "options": {
            "qm_program": "xtb",
            "optimizer": "link",
            "xtb_model": "GFN-XTB",
        },
        "expected_result": str(result_file),
    }

    _run_link(request, request_file)

    assert handoff["direct_launch_ready"] is True
    assert "--coordinate-kind" in commands[0]
    coordinate_kind = commands[0][commands[0].index("--coordinate-kind") + 1]
    assert coordinate_kind == "typed_onic"
    assert "--coordinate" not in commands[0]
    assert json.loads(result_file.read_text(encoding="utf-8"))["status"] == "complete"


def test_link_builds_complete_sparse_b_prime_for_typed_direct_sum(
    m13_nh3_link_runtimes,
) -> None:
    coordinates, _natural, _pose, runtimes = m13_nh3_link_runtimes
    derivative = runtimes[0].b_prime(
        coordinates,
        step_angstrom=2.0e-5,
        parallel_workers=1,
    )

    assert derivative.shape == (45, 51, 51)
    assert derivative.coordinate_labels == runtimes[0].coordinate_identifiers
    assert derivative.backend == "architect-sparse-general-typed-onic-b-prime.v1"
    assert derivative.nnz > 0
    assert np.all(np.isfinite(derivative.to_dense()))


@pytest.mark.parametrize("runtime_index", (0, 1))
def test_link_realizes_simultaneous_substrate_molecule_and_pose_targets_without_drift(
    m13_nh3_link_runtimes,
    runtime_index: int,
) -> None:
    _coordinates, _natural, _pose, runtimes = m13_nh3_link_runtimes
    runtime = runtimes[runtime_index]
    target = runtime.reference_values.copy()
    target[0] += 1.0e-3
    target[33] += 8.0e-4
    target[39] += 2.0e-3
    target[42] += 1.0e-3

    result = runtime.realize(
        target,
        tolerance=2.0e-8,
        max_iterations_per_substep=80,
    )

    assert result.converged
    assert np.linalg.norm(result.residual) < 2.0e-8
    assert tuple(item.identifier for item in result.block_diagnostics) == (
        "SUB1",
        "MOL1",
        "POSE1",
    )
    assert all(item.status == "PASS" for item in result.block_diagnostics)
    assert all(item.residual_norm < 2.0e-8 for item in result.block_diagnostics)


def test_link_inverse_distance_realization_reports_bounded_continuation(
    m13_nh3_link_runtimes,
) -> None:
    _coordinates, _natural, _pose, runtimes = m13_nh3_link_runtimes
    runtime = runtimes[1]
    target = runtime.reference_values.copy()
    target[0] += 0.25

    result = runtime.realize(
        target,
        tolerance=5.0e-8,
        max_iterations_per_substep=80,
    )

    assert result.substeps == 3
    assert result.converged
    assert result.block_diagnostics[0].representation == "INVERSE_DISTANCE_PROJECTOR"
    assert result.block_diagnostics[0].residual_norm < 5.0e-8


def test_link_typed_realization_respects_fixed_atoms(m13_nh3_link_runtimes) -> None:
    coordinates, _natural, _pose, runtimes = m13_nh3_link_runtimes
    runtime = runtimes[0]
    target = runtime.reference_values.copy()
    target[33] += 5.0e-4

    result = runtime.realize(
        target,
        fixed_atom_indices=(0,),
        tolerance=2.0e-8,
        max_iterations_per_substep=80,
    )

    assert result.converged
    assert result.coordinates_angstrom[0] == pytest.approx(coordinates[0], abs=1.0e-14)
    assert all(item.iterations == result.iterations for item in result.block_diagnostics)


def test_link_optimizer_runs_typed_m13_nh3_contract_end_to_end(
    m13_nh3_link_runtimes,
    tmp_path,
    monkeypatch,
) -> None:
    coordinates, _natural, _pose, runtimes = m13_nh3_link_runtimes
    runtime = runtimes[0]
    atoms, _fixture_coordinates, _symmetry, _operations, _anchors = _m13_nh3_fixture()
    xyzin = tmp_path / "m13_nh3.xyzin"
    xyzin.write_text(
        "17\nM13--NH3 typed ONIC optimizer fixture\n"
        + "".join(
            f"{atom} {x:.16g} {y:.16g} {z:.16g}\n"
            for atom, (x, y, z) in zip(atoms, coordinates, strict=True)
        ),
        encoding="utf-8",
    )
    write_onic_block_contract(xyzin, runtime.definition)
    model = coordinate_model_from_typed_onic(runtime)

    target_q = np.zeros(runtime.coordinate_count, dtype=float)
    target_q[0] = 2.0e-3
    target_q[33] = 1.5e-3
    target_q[39] = 3.0e-3
    target_q[42] = 2.0e-3
    target_realization = runtime.realize(
        runtime.reference_values + target_q,
        tolerance=2.0e-9,
        max_iterations_per_substep=80,
    )
    assert target_realization.converged
    target_coordinates = target_realization.coordinates_angstrom
    initial_projectors: list[np.ndarray | None] = []
    original_realize = runtime.realize

    def tracked_realize(*args, **kwargs):
        projector = kwargs.get("initial_cartesian_from_q")
        initial_projectors.append(
            None if projector is None else np.asarray(projector, dtype=float).copy()
        )
        return original_realize(*args, **kwargs)

    monkeypatch.setattr(runtime, "realize", tracked_realize)

    def harmonic_mock(
        _service,
        point,
        *,
        tag,
        requested_properties=(),
    ) -> PointEvaluationResult:
        del tag
        delta = (np.asarray(point.coordinates_angstrom, dtype=float) - target_coordinates).reshape(
            -1
        ) * 1.8897261254578281
        return PointEvaluationResult(
            point_index=point.index,
            displacement=0.0,
            energy_hartree=0.5 * float(delta @ delta),
            gradient_hartree_per_bohr=(
                delta if not requested_properties or "gradient" in requested_properties else None
            ),
            source="in-memory typed ONIC harmonic mock",
            execution={"energy_evaluations": 1, "gradient_evaluations": 1},
        )

    monkeypatch.setattr(
        GeometryEvaluationService,
        "_evaluate_external_command",
        harmonic_mock,
    )
    directions_bohr = model.directions_angstrom * 1.8897261254578281
    initial_hessian = directions_bohr @ directions_bohr.T

    result = optimize_geometry(
        xyzin,
        run_dir=tmp_path / "optimization",
        coordinate_model=model,
        engine_command="in-memory-harmonic-mock",
        settings=OptimizerSettings(
            max_steps=10,
            trust_radius=0.02,
            max_trust_radius=0.05,
            gradient_tolerance=2.0e-6,
            step_tolerance=2.0e-5,
            energy_tolerance=1.0e-10,
        ),
        initial_hessian=initial_hessian,
        initial_hessian_source="typed-onic-harmonic-mock",
    )

    assert result.converged
    assert result.initial_hessian_source == "typed-onic-harmonic-mock"
    assert result.final_energy_hartree < 1.0e-10
    assert initial_projectors
    assert any(projector is not None for projector in initial_projectors)
    final_q = runtime.evaluate(result.final_coordinates_angstrom).values - runtime.reference_values
    np.testing.assert_allclose(final_q, target_q, atol=2.0e-5)
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    runtime_manifest = json.loads(
        (tmp_path / "optimization" / "link_runtime_method_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert runtime_manifest["invocation"]["coordinate_kind"] == "typed_onic"
    assert any(
        "TYPED_ONIC_FINITE_PREDICTOR_NONLINEAR_CORRECTOR" in item["coordinate_model_status"]
        for item in summary["iterations"]
    )
    assert any(
        "onic_inverse=SMITH_CERTIFIED_EXACT_BORDERED_DIRECT_SUM"
        in item["coordinate_model_status"]
        for item in summary["iterations"]
    )
