from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import write_xyz
import matrix_gui.ts_guess_complete_string as complete_string_module
from matrix_gui.ts_guess_complete_string import (
    TIER3_STRING_CONTRACT,
    _complete_string_status,
    _high_curvature_refinement_segments,
    _improved_string_tangent,
    _string_turning_angles_degrees,
    complete_string_arc_targets,
    complete_string_progress_targets,
    prepare_transition_state_complete_string,
    prepare_transition_state_complete_string_continuation,
    qualify_transition_state_complete_string_local_maxima,
)
from matrix_gui.ts_guess_freezing_string import TS_GUESS_FREEZING_STRING_RESULT_SCHEMA


def test_complete_string_arc_targets_are_uniform_across_unequal_segments():
    targets = complete_string_arc_targets(
        (np.asarray((0.0, 1.0)), np.asarray((0.0, 1.0, 2.0, 3.0))),
        5,
    )

    assert targets[0].segment_index == 1
    assert targets[0].segment_fraction == pytest.approx(0.0)
    assert targets[1].segment_index == 1
    assert targets[1].segment_fraction == pytest.approx(1.0 / 3.0)
    assert targets[2].segment_index == 1
    assert targets[2].segment_fraction == pytest.approx(2.0 / 3.0)


def test_complete_string_progress_targets_are_uniform_on_absolute_gauge():
    assert complete_string_progress_targets(5) == (0.25, 0.5, 0.75)


def test_complete_string_refines_only_segments_adjacent_to_sharp_corners():
    coordinates = tuple(
        np.asarray(((-0.5 * distance, 0.0, 0.0), (0.5 * distance, 0.0, 0.0)))
        for distance in (0.7, 0.8, 0.9)
    )
    angles = _string_turning_angles_degrees(coordinates)

    assert angles[0] == pytest.approx(0.0)
    assert _high_curvature_refinement_segments(
        (10.0, 90.0, 20.0),
        threshold_degrees=45.0,
        maximum_new_nodes=2,
    ) == (1, 2)


def test_improved_string_tangent_uses_energy_order_and_extremum_weights():
    backward = np.asarray((1.0, 0.0))
    forward = np.asarray((0.0, 1.0))

    np.testing.assert_allclose(
        _improved_string_tangent(backward, forward, (-2.0, -1.0, 0.0)),
        forward,
    )
    np.testing.assert_allclose(
        _improved_string_tangent(backward, forward, (0.0, -1.0, -2.0)),
        backward,
    )
    weighted = _improved_string_tangent(
        backward,
        forward,
        (-0.8, 0.0, -0.2),
    )
    assert weighted[1] > weighted[0] > 0.0
    assert np.linalg.norm(weighted) == pytest.approx(1.0)


def test_complete_string_finishes_a_resolved_multistep_profile():
    assert (
        _complete_string_status("TIER3_REQUIRED_MULTISTEP_STRING")
        == "TIER3_COMPLETE_MULTISTEP_STRING"
    )


@pytest.mark.parametrize(
    ("path_builder", "steps_per_node", "attempts", "maximum_steps", "maximum_evaluations"),
    (
        ("MIXED_INTRAFRAGMENT_SONIC_QUATERNION_PATH", 1, 8, 12, 192),
        ("REACTION_KERNEL_CHART", 20, 1, 240, 480),
    ),
)
def test_prepare_complete_string_freezes_bounded_parallel_protocol_without_launch(
    tmp_path,
    path_builder,
    steps_per_node,
    attempts,
    maximum_steps,
    maximum_evaluations,
):
    exploration = tmp_path / "exploration"
    freezing = exploration / "freezing-string"
    freezing.mkdir(parents=True)
    endpoint_a = exploration / "minimum-a.xyz"
    endpoint_b = exploration / "minimum-b.xyz"
    node_paths = []
    for index in range(5):
        path = freezing / f"node-{index:03d}.xyz"
        write_xyz(
            path,
            ("H", "H"),
            np.asarray(((0.0, 0.0, 0.0), (0.7 + 0.02 * index, 0.0, 0.0))),
        )
        node_paths.append(path)
    endpoint_a.write_bytes(node_paths[0].read_bytes())
    endpoint_b.write_bytes(node_paths[-1].read_bytes())
    definition = exploration / "combined-sonic-definition.json"
    definition.write_text("{}\n", encoding="utf-8")
    manifest = exploration / "guess-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "scientific_path": "transition_state_search",
                "path_builder": path_builder,
                "common_definition_count": 1,
                "combined_sonic_definition": str(definition),
                "canonical_endpoint_geometries": [str(endpoint_a), str(endpoint_b)],
            }
        ),
        encoding="utf-8",
    )
    tier2_request = freezing / "freezing-string-request.json"
    tier2_request.write_text(json.dumps({"exploration_manifest": str(manifest)}), encoding="utf-8")
    tier2_result = freezing / "freezing-string-results.json"
    tier2_result.write_text(
        json.dumps(
            {
                "schema": TS_GUESS_FREEZING_STRING_RESULT_SCHEMA,
                "status": "TIER3_REQUIRED_MULTISTEP_STRING",
                "request_path": str(tier2_request),
                "nodes": [{"geometry": str(path), "energy_hartree": -1.0} for path in node_paths],
            }
        ),
        encoding="utf-8",
    )

    prepared = prepare_transition_state_complete_string(
        tier2_result,
        maximum_sweeps=4,
        concurrent_jobs=2,
    )
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert request["string_contract"] == TIER3_STRING_CONTRACT
    assert request["path_builder"] == path_builder
    assert request["common_coordinate_count"] == 1
    assert request["node_count"] == 5
    assert request["internal_node_count"] == 3
    assert request["maximum_node_optimization_steps"] == maximum_steps
    assert request["maximum_trial_attempts_per_node"] == attempts
    assert request["minimum_trial_trust_radius_angstrom"] == pytest.approx(1.0e-3)
    assert request["maximum_energy_evaluations"] == maximum_evaluations
    assert request["maximum_gradient_evaluations"] == maximum_evaluations
    assert request["optimization_steps_per_node_per_sweep"] == steps_per_node
    assert request["resources"]["concurrent_jobs"] == 2
    assert request["resources"]["maximum_threads"] == 2
    assert prepared.launch_plan.backend == "KEYMAKER/surface.complete_string.v1/xtb"
    assert not (freezing / "complete-string" / "complete-string-results.json").exists()


def test_prepare_complete_string_accepts_audited_tier2_exploitation_exhaustion(tmp_path):
    exploration = tmp_path / "exploration"
    freezing = exploration / "freezing-string"
    freezing.mkdir(parents=True)
    endpoint_a = exploration / "minimum-a.xyz"
    endpoint_b = exploration / "minimum-b.xyz"
    node_paths = []
    for index in range(5):
        path = freezing / f"node-{index:03d}.xyz"
        write_xyz(
            path,
            ("H", "H"),
            np.asarray(((0.0, 0.0, 0.0), (0.7 + 0.02 * index, 0.0, 0.0))),
        )
        node_paths.append(path)
    endpoint_a.write_bytes(node_paths[0].read_bytes())
    endpoint_b.write_bytes(node_paths[-1].read_bytes())
    definition = exploration / "combined-sonic-definition.json"
    definition.write_text("{}\n", encoding="utf-8")
    manifest = exploration / "guess-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "scientific_path": "transition_state_search",
                "path_builder": "MIXED_INTRAFRAGMENT_SONIC_QUATERNION_PATH",
                "common_definition_count": 1,
                "combined_sonic_definition": str(definition),
                "canonical_endpoint_geometries": [str(endpoint_a), str(endpoint_b)],
            }
        ),
        encoding="utf-8",
    )
    tier2_request = freezing / "freezing-string-request.json"
    tier2_request.write_text(json.dumps({"exploration_manifest": str(manifest)}), encoding="utf-8")
    tier2_result = freezing / "freezing-string-results.json"
    tier2_result.write_text(
        json.dumps(
            {
                "schema": TS_GUESS_FREEZING_STRING_RESULT_SCHEMA,
                "status": "TIER2_COMPLETE_BRACKETED_MAXIMUM",
                "request_path": str(tier2_request),
                "nodes": [{"geometry": str(path), "energy_hartree": -1.0} for path in node_paths],
            }
        ),
        encoding="utf-8",
    )
    exploitation = freezing / "standard-ts-exploitation"
    (exploitation / "link").mkdir(parents=True)
    exploitation_request = exploitation / "exploitation-request.json"
    exploitation_request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.ts_guess_exploitation_request.v1",
                "selection_authorization": "AUTOMATIC_BRACKETED_TIER2_MAXIMUM",
                "freezing_string_result": str(tier2_result),
                "maximum_steps": 50,
            }
        ),
        encoding="utf-8",
    )
    failure = exploitation / "exploitation-failure.json"
    failure.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.ts_guess_exploitation_failure.v1",
                "request_path": str(exploitation_request),
                "message": "standard TS exploitation did not converge: max_steps",
            }
        ),
        encoding="utf-8",
    )
    (exploitation / "link" / "optimizer_summary.json").write_text(
        json.dumps({"status": "max_steps", "iterations": [{}] * 50}),
        encoding="utf-8",
    )

    prepared = prepare_transition_state_complete_string(
        tier2_result,
        tier2_exploitation_failure=failure,
        maximum_sweeps=2,
        concurrent_jobs=2,
    )
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert request["tier3_escalation"]["reason"] == (
        "TIER2_BRACKETED_MAXIMUM_EXPLOITATION_MAX_STEPS"
    )
    assert request["tier3_escalation"]["maximum_steps"] == 50


def test_prepare_complete_string_continuation_preserves_contract_and_lineage(tmp_path, monkeypatch):
    exploration = tmp_path / "exploration"
    freezing = exploration / "freezing-string"
    freezing.mkdir(parents=True)
    endpoint_a = exploration / "minimum-a.xyz"
    endpoint_b = exploration / "minimum-b.xyz"
    node_paths = []
    for index in range(5):
        path = freezing / f"node-{index:03d}.xyz"
        write_xyz(
            path,
            ("H", "H"),
            np.asarray(((0.0, 0.0, 0.0), (0.7 + 0.02 * index, 0.0, 0.0))),
        )
        node_paths.append(path)
    endpoint_a.write_bytes(node_paths[0].read_bytes())
    endpoint_b.write_bytes(node_paths[-1].read_bytes())
    definition = exploration / "combined-sonic-definition.json"
    definition.write_text("{}\n", encoding="utf-8")
    manifest = exploration / "guess-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "scientific_path": "transition_state_search",
                "path_builder": "MIXED_INTRAFRAGMENT_SONIC_QUATERNION_PATH",
                "common_definition_count": 1,
                "combined_sonic_definition": str(definition),
                "canonical_endpoint_geometries": [str(endpoint_a), str(endpoint_b)],
            }
        ),
        encoding="utf-8",
    )
    tier2_request = freezing / "freezing-string-request.json"
    tier2_request.write_text(json.dumps({"exploration_manifest": str(manifest)}), encoding="utf-8")
    tier2_result = freezing / "freezing-string-results.json"
    tier2_result.write_text(
        json.dumps(
            {
                "schema": TS_GUESS_FREEZING_STRING_RESULT_SCHEMA,
                "status": "TIER3_REQUIRED_MULTISTEP_STRING",
                "request_path": str(tier2_request),
                "nodes": [{"geometry": str(path), "energy_hartree": -1.0} for path in node_paths],
            }
        ),
        encoding="utf-8",
    )
    prepared = prepare_transition_state_complete_string(
        tier2_result,
        maximum_sweeps=2,
        concurrent_jobs=2,
    )
    complete_root = Path(prepared.request_path).parent
    for sweep in (1, 2):
        sweep_root = complete_root / f"sweep-{sweep:03d}"
        sweep_root.mkdir()
        for index, node in enumerate(node_paths):
            (sweep_root / f"reparameterized-{index:03d}.xyz").write_bytes(node.read_bytes())
    result_path = complete_root / "complete-string-results.json"
    result_path.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.ts_guess_complete_string_result.v1",
                "status": "TIER3_INCOMPLETE_AT_SAFETY_BOUND",
                "request_path": prepared.request_path,
                "sweeps": [
                    {
                        "sweep": 1,
                        "converged": False,
                        "nodes": [{"energy_hartree": -0.9}] * 3,
                    },
                    {
                        "sweep": 2,
                        "converged": False,
                        "nodes": [{"energy_hartree": -0.9}] * 3,
                    },
                ],
                "energy_evaluations": 12,
                "gradient_evaluations": 12,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        complete_string_module,
        "gic_definition_from_dict",
        lambda payload: object(),
    )
    continued = prepare_transition_state_complete_string_continuation(result_path)
    request = json.loads(Path(continued.request_path).read_text(encoding="utf-8"))

    assert Path(continued.request_path).parent == complete_root / "continuation-001"
    assert continued.launch_plan.backend == ("KEYMAKER/surface.complete_string.continuation.v1/xtb")
    assert request["maximum_sweeps"] == 2
    assert request["transverse_gradient_tolerance"] == pytest.approx(1.0e-3)
    assert request["continuation"]["previous_result"] == str(result_path)
    assert request["continuation"]["sweep_index_offset"] == 2
    assert len(request["continuation"]["starting_node_geometries"]) == 5
    assert not (Path(continued.request_path).parent / "complete-string-results.json").exists()

    def fake_relax(root, *, sweep, coordinates, atoms, definition, request, node_energies):
        records = []
        for index, value in enumerate(coordinates[1:-1], start=1):
            geometry = root / f"relaxed-{index:03d}.xyz"
            write_xyz(geometry, atoms, value)
            records.append(
                {
                    "index": index,
                    "sweep": sweep,
                    "geometry": str(geometry),
                    "energy_hartree": -0.9 + 0.01 * index,
                    "energy_evaluations": 2,
                    "gradient_evaluations": 2,
                    "transverse_gradient_norm": 5.0e-4,
                }
            )
        return records

    monkeypatch.setattr(
        complete_string_module,
        "_relax_complete_string_sweep",
        fake_relax,
    )
    monkeypatch.setattr(
        complete_string_module,
        "_reparameterize_complete_string",
        lambda definition, atoms, coordinates, **kwargs: coordinates,
    )
    monkeypatch.setattr(
        complete_string_module,
        "classify_transition_state_string_profile",
        lambda *args, **kwargs: (
            "TIER2_COMPLETE_BRACKETED_MAXIMUM",
            {"geometry": str(node_paths[2])},
        ),
    )

    result = complete_string_module.run_transition_state_complete_string(continued.request_path)

    assert result["status"] == "TIER3_COMPLETE_BRACKETED_MAXIMUM"
    assert [sweep["sweep"] for sweep in result["sweeps"]] == [1, 2, 3]
    assert result["energy_evaluations"] == 18
    assert result["gradient_evaluations"] == 18


def _write_local_qualification_case(
    root: Path,
    *,
    neighbour_gradient: float = 8.0e-4,
    previous_maximum_index: int = 1,
) -> Path:
    freezing = root / "freezing-string"
    complete = freezing / "complete-string"
    complete.mkdir(parents=True)
    node_paths = []
    for index, distance in enumerate((0.70, 0.72, 0.74, 0.76, 0.78)):
        path = freezing / f"node-{index:03d}.xyz"
        write_xyz(
            path,
            ("H", "H"),
            np.asarray(((0.0, 0.0, 0.0), (distance, 0.0, 0.0))),
            precision=16,
        )
        node_paths.append(path)
    tier2 = freezing / "freezing-string-results.json"
    tier2.write_text(
        json.dumps(
            {
                "schema": TS_GUESS_FREEZING_STRING_RESULT_SCHEMA,
                "status": "TIER3_REQUIRED_MULTISTEP_STRING",
                "nodes": [
                    {"geometry": str(path), "energy_hartree": energy}
                    for path, energy in zip(
                        node_paths,
                        (-10.0, -9.8, -9.9, -10.2, -10.3),
                        strict=True,
                    )
                ],
            }
        ),
        encoding="utf-8",
    )
    request = complete / "complete-string-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.ts_guess_complete_string_request.v1",
                "tier2_result": str(tier2),
                "node_count": 5,
                "internal_node_count": 3,
                "transverse_gradient_tolerance": 1.0e-3,
                "reparameterization_displacement_tolerance_angstrom": 1.8e-3,
            }
        ),
        encoding="utf-8",
    )

    def sweep(number: int, energies: tuple[float, float, float]) -> dict[str, object]:
        sweep_root = complete / f"sweep-{number:03d}"
        sweep_root.mkdir()
        records = []
        for index in range(1, 4):
            relaxed = sweep_root / f"node-{index:03d}.xyz"
            relaxed.write_bytes(node_paths[index].read_bytes())
            reparameterized = sweep_root / f"reparameterized-{index:03d}.xyz"
            coordinates = np.asarray(((0.0, 0.0, 0.0), (0.70 + 0.02 * index, 0.0, 0.0)))
            if index == 3:
                coordinates[1, 0] += 0.02
            else:
                coordinates[1, 0] += 1.0e-4
            write_xyz(reparameterized, ("H", "H"), coordinates, precision=16)
            gradient = 7.0e-4 if index == 1 else neighbour_gradient if index == 2 else 2.0e-2
            records.append(
                {
                    "geometry": str(relaxed),
                    "energy_hartree": energies[index - 1],
                    "transverse_gradient_norm": gradient,
                }
            )
        for index in (0, 4):
            (sweep_root / f"reparameterized-{index:03d}.xyz").write_bytes(
                node_paths[index].read_bytes()
            )
        return {
            "sweep": number,
            "nodes": records,
            "maximum_transverse_gradient_norm": 2.0e-2,
            "maximum_reparameterization_displacement_angstrom": 2.0e-2,
            "converged": False,
        }

    previous_energies = (-9.8, -9.9, -10.2) if previous_maximum_index == 1 else (-9.9, -9.8, -10.2)
    result = complete / "complete-string-results.json"
    result.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.ts_guess_complete_string_result.v1",
                "status": "TIER3_INCOMPLETE_AT_SAFETY_BOUND",
                "request_path": str(request),
                "sweeps": [
                    sweep(5, previous_energies),
                    sweep(6, (-9.8, -9.9, -10.2)),
                ],
            }
        ),
        encoding="utf-8",
    )
    return result


def test_local_string_qualification_ignores_unconverged_distant_nodes(tmp_path):
    result = _write_local_qualification_case(tmp_path)

    qualification = qualify_transition_state_complete_string_local_maxima(result)

    assert qualification["status"] == "ONE_LOCALLY_QUALIFIED_MAXIMUM"
    assert qualification["global_string_converged"] is False
    assert qualification["global_metrics"]["maximum_transverse_gradient_norm"] == pytest.approx(
        2.0e-2
    )
    candidate = qualification["candidates"][0]
    assert candidate["maximum_index"] == 1
    assert candidate["bracket_indices"] == [0, 1, 2]
    assert candidate["qualified"] is True
    assert all(candidate["checks"].values())
    assert candidate["maximum_local_transverse_gradient_norm"] == pytest.approx(8.0e-4)


def test_local_string_qualification_accepts_adaptively_refined_node_count(tmp_path):
    result = _write_local_qualification_case(tmp_path)
    result_payload = json.loads(result.read_text(encoding="utf-8"))
    request_path = Path(result_payload["request_path"])
    request_payload = json.loads(request_path.read_text(encoding="utf-8"))
    request_payload["node_count"] = 6
    request_payload["internal_node_count"] = 4
    request_path.write_text(json.dumps(request_payload), encoding="utf-8")
    for sweep in result_payload["sweeps"]:
        sweep["nodes"].append(
            {
                "geometry": sweep["nodes"][-1]["geometry"],
                "energy_hartree": -10.25,
                "transverse_gradient_norm": 2.0e-2,
            }
        )
    result.write_text(json.dumps(result_payload), encoding="utf-8")

    qualification = qualify_transition_state_complete_string_local_maxima(result)

    assert qualification["status"] == "ONE_LOCALLY_QUALIFIED_MAXIMUM"
    assert qualification["candidates"][0]["maximum_index"] == 1


def test_local_string_qualification_rejects_an_unconverged_neighbour(tmp_path):
    result = _write_local_qualification_case(tmp_path, neighbour_gradient=2.0e-3)

    qualification = qualify_transition_state_complete_string_local_maxima(result)

    assert qualification["status"] == "NO_LOCALLY_QUALIFIED_MAXIMUM"
    candidate = qualification["candidates"][0]
    assert candidate["qualified"] is False
    assert candidate["checks"]["local_transverse_gradients_converged"] is False


def test_local_string_qualification_rejects_a_nonpersistent_maximum(tmp_path):
    result = _write_local_qualification_case(tmp_path, previous_maximum_index=2)

    qualification = qualify_transition_state_complete_string_local_maxima(result)

    assert qualification["status"] == "NO_LOCALLY_QUALIFIED_MAXIMUM"
    candidate = qualification["candidates"][0]
    assert candidate["qualified"] is False
    assert candidate["checks"]["same_discrete_maximum_in_penultimate_sweep"] is False
