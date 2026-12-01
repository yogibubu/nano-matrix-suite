from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_chem import write_xyz
import matrix_gui.ts_guess_freezing_string as freezing_string
from matrix_gui.ts_guess_freezing_string import (
    TIER2_STRING_CONTRACT,
    _path_realization_contract,
    _strict_local_maximum_indices,
    _validate_monotone_endpoint_progress,
    prepare_transition_state_freezing_string,
    select_freezing_string_frontiers,
)


def _write_tier2_inputs(
    root: Path,
    *,
    path_builder: str = "MIXED_INTRAFRAGMENT_SONIC_QUATERNION_PATH",
    tier1_status: str = "TIER1_OPTIMIZATION_INCOMPLETE",
    tier0_status: str = "TIER1_ORTHOGONAL_RELAXATION_REQUIRED",
) -> tuple[Path, Path, Path]:
    root.mkdir()
    endpoint_a = root / "minimum-a.xyz"
    endpoint_b = root / "minimum-b.xyz"
    write_xyz(endpoint_a, ("H", "H"), np.asarray(((0.0, 0.0, 0.0), (0.7, 0.0, 0.0))))
    write_xyz(endpoint_b, ("H", "H"), np.asarray(((0.0, 0.0, 0.0), (0.8, 0.0, 0.0))))
    definition = root / "combined-sonic-definition.json"
    definition.write_text("{}\n", encoding="utf-8")
    manifest = root / "guess-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "scientific_path": "transition_state_search",
                "path_builder": path_builder,
                "combined_sonic_definition": str(definition),
                "canonical_endpoint_geometries": [str(endpoint_a), str(endpoint_b)],
                "image_paths": [str(endpoint_a), str(endpoint_a), str(endpoint_b)],
            }
        ),
        encoding="utf-8",
    )
    tier1 = root / "tier1-result.json"
    tier1.write_text(json.dumps({"status": tier1_status}), encoding="utf-8")
    tier0 = root / "tier0-result.json"
    tier0.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.ts_guess_energy_scan_result.v1",
                "status": tier0_status,
                "energies_hartree": [-1.0, -0.9],
            }
        ),
        encoding="utf-8",
    )
    return manifest, tier1, tier0


def test_freezing_string_profile_detects_multiple_elementary_barriers():
    energies = (-10.0, -9.0, -9.5, -8.8, -9.7, -10.0)

    assert _strict_local_maximum_indices(energies) == (1, 3)


def test_persistent_endpoint_progress_rejects_real_reversal_but_accepts_roundoff():
    reactant = [
        {},
        {"endpoint_progress": 0.2},
        {"endpoint_progress": 0.2 - 4.0e-8},
    ]
    _validate_monotone_endpoint_progress(
        reactant, side="reactant", enabled=True
    )
    reactant.append({"endpoint_progress": 0.15})
    with pytest.raises(RuntimeError, match="progress reversed"):
        _validate_monotone_endpoint_progress(
            reactant, side="reactant", enabled=True
        )

    product = [{}, {"endpoint_progress": 0.8}, {"endpoint_progress": 0.7}]
    _validate_monotone_endpoint_progress(product, side="product", enabled=True)


def test_freezing_string_frontiers_follow_cartesian_arc_from_both_ends():
    path = tuple(
        np.asarray(((0.0, 0.0, 0.0), (float(index), 0.0, 0.0)))
        for index in range(11)
    )

    selected = select_freezing_string_frontiers(path, np.sqrt(2.0))

    assert selected.reactant_index == 2
    assert selected.product_index == 8
    assert selected.remaining_arc_angstrom == pytest.approx(10.0 / np.sqrt(2.0))
    assert selected.reactant_step_angstrom == pytest.approx(np.sqrt(2.0))
    assert selected.product_step_angstrom == pytest.approx(np.sqrt(2.0))


def test_freezing_string_uses_one_center_node_when_frontiers_nearly_meet():
    path = tuple(
        np.asarray(((0.0, 0.0, 0.0), (0.5 * float(index), 0.0, 0.0)))
        for index in range(7)
    )

    selected = select_freezing_string_frontiers(path, 1.2)

    assert selected.reactant_index > 0
    assert selected.product_index is None


def test_general_sonic_frontiers_are_realized_independently(monkeypatch):
    reactant = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    product = np.asarray(((0.0, 0.0, 0.0), (4.0, 0.0, 0.0)))
    calls: list[tuple[np.ndarray, np.ndarray]] = []

    def independent_path(
        _definition,
        _atom_symbols,
        start,
        end,
        *,
        images,
        scalar_progress,
    ):
        assert images == 11
        assert scalar_progress is False
        calls.append((np.asarray(start), np.asarray(end)))
        return tuple(
            (1.0 - fraction) * np.asarray(start) + fraction * np.asarray(end)
            for fraction in np.linspace(0.0, 1.0, images)
        )

    monkeypatch.setattr(freezing_string, "_realize_one_sided_sonic_path", independent_path)
    monkeypatch.setattr(
        freezing_string,
        "_local_sonic_tangent",
        lambda _definition, _path, _index: np.asarray((1.0,)),
    )
    monkeypatch.setattr(
        freezing_string,
        "evaluate_gic_values",
        lambda _definition, *, coordinates_angstrom: np.asarray(
            (coordinates_angstrom[1, 0],)
        ),
    )
    monkeypatch.setattr(
        freezing_string,
        "sonic_endpoint_displacement",
        lambda _definition, start, end: np.asarray(end) - np.asarray(start),
    )
    monkeypatch.setattr(
        freezing_string,
        "realize_mixed_sonic_rigid_pose_endpoint_path",
        lambda *_args, **_kwargs: pytest.fail("general SONIC must not use a shared path"),
    )

    proposal = freezing_string._build_frontier_proposal(
        object(),
        ("H", "H"),
        reactant,
        product,
        path_builder="DUAL_ATTACHMENT_CHART",
        images=11,
        step_size_angstrom=1.0,
    )

    assert proposal is not None
    assert proposal.product_seed is not None
    assert len(calls) == 2
    assert np.array_equal(calls[0][0], reactant)
    assert np.array_equal(calls[0][1], product)
    assert np.array_equal(calls[1][0], product)
    assert np.array_equal(calls[1][1], reactant)


def test_reaction_kernel_frontiers_share_one_absolute_endpoint_gauge(monkeypatch):
    endpoint_start = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    endpoint_end = np.asarray(((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    reactant = np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)))
    product = np.asarray(((0.0, 0.0, 0.0), (4.0, 0.0, 0.0)))
    calls: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def absolute_path(
        _definition,
        _atom_symbols,
        global_start,
        global_end,
        current,
        target,
        *,
        images,
        required_arc_angstrom,
    ):
        assert images == 11
        assert required_arc_angstrom == 1.0
        calls.append(
            tuple(
                np.asarray(value)
                for value in (global_start, global_end, current, target)
            )
        )
        return tuple(
            (1.0 - fraction) * np.asarray(current) + fraction * np.asarray(target)
            for fraction in np.linspace(0.0, 1.0, images)
        )

    monkeypatch.setattr(
        freezing_string, "_realize_one_sided_absolute_scalar_path", absolute_path
    )
    monkeypatch.setattr(
        freezing_string,
        "_local_sonic_tangent",
        lambda _definition, _path, _index: np.asarray((1.0,)),
    )
    monkeypatch.setattr(
        freezing_string,
        "evaluate_gic_values",
        lambda _definition, *, coordinates_angstrom: np.asarray(
            (coordinates_angstrom[1, 0],)
        ),
    )
    monkeypatch.setattr(
        freezing_string,
        "sonic_endpoint_displacement",
        lambda _definition, start, end: np.asarray(end) - np.asarray(start),
    )

    proposal = freezing_string._build_frontier_proposal(
        object(),
        ("H", "H"),
        reactant,
        product,
        path_builder="REACTION_KERNEL_CHART",
        images=11,
        step_size_angstrom=0.5,
        endpoint_start_coordinates_angstrom=endpoint_start,
        endpoint_end_coordinates_angstrom=endpoint_end,
    )

    assert proposal is not None
    assert len(calls) == 2
    for call in calls:
        assert np.array_equal(call[0], endpoint_start)
        assert np.array_equal(call[1], endpoint_end)
    assert np.array_equal(calls[0][2], reactant)
    assert np.array_equal(calls[0][3], product)
    assert np.array_equal(calls[1][2], product)
    assert np.array_equal(calls[1][3], reactant)


def test_absolute_scalar_path_accepts_sufficient_local_prefix(monkeypatch):
    endpoint_start = np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    endpoint_end = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))

    monkeypatch.setattr(
        freezing_string,
        "evaluate_gic_values",
        lambda _definition, *, coordinates_angstrom: np.asarray(
            (coordinates_angstrom[1, 0],)
        ),
    )
    monkeypatch.setattr(
        freezing_string,
        "sonic_endpoint_displacement",
        lambda _definition, start, end: np.asarray(end) - np.asarray(start),
    )

    def realize(_definition, _symbols, _start, _end, _seed, fraction):
        if fraction >= 0.4:
            raise RuntimeError("remote part of path is not realizable")
        coordinates = endpoint_start.copy()
        coordinates[1, 0] = fraction
        return SimpleNamespace(coordinates_angstrom=coordinates)

    monkeypatch.setattr(
        freezing_string, "realize_sonic_endpoint_scalar_progress_from_seed", realize
    )

    path = freezing_string._realize_one_sided_absolute_scalar_path(
        object(),
        ("H", "H"),
        endpoint_start,
        endpoint_end,
        endpoint_start,
        endpoint_end,
        images=11,
        required_arc_angstrom=0.2,
    )

    assert len(path) == 4
    assert np.isclose(path[-1][1, 0], 0.3)


def test_crossed_scalar_frontiers_collapse_to_one_midpoint_node(monkeypatch):
    endpoint_start = np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    endpoint_end = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    reactant = endpoint_start.copy()
    reactant[1, 0] = 0.4
    product = endpoint_start.copy()
    product[1, 0] = 0.6
    crossed_reactant = endpoint_start.copy()
    crossed_reactant[1, 0] = 0.55
    crossed_product = endpoint_start.copy()
    crossed_product[1, 0] = 0.45

    monkeypatch.setattr(
        freezing_string,
        "_realize_one_sided_absolute_scalar_path",
        lambda *_args, **_kwargs: (reactant, product),
    )
    monkeypatch.setattr(
        freezing_string,
        "_proposal_from_independent_paths",
        lambda *_args, **_kwargs: freezing_string.FreezingStringFrontierProposal(
            reactant_seed=crossed_reactant,
            product_seed=crossed_product,
            reactant_tangent_sonic=np.asarray((1.0,)),
            product_tangent_sonic=np.asarray((1.0,)),
            remaining_arc_angstrom=1.0,
            reactant_step_angstrom=0.5,
            product_step_angstrom=0.5,
        ),
    )
    monkeypatch.setattr(
        freezing_string,
        "evaluate_gic_values",
        lambda _definition, *, coordinates_angstrom: np.asarray(
            (coordinates_angstrom[1, 0],)
        ),
    )
    monkeypatch.setattr(
        freezing_string,
        "sonic_endpoint_displacement",
        lambda _definition, start, end: np.asarray(end) - np.asarray(start),
    )

    def realize_midpoint(_definition, _symbols, _start, _end, _seed, fraction):
        assert np.isclose(fraction, 0.5)
        coordinates = endpoint_start.copy()
        coordinates[1, 0] = fraction
        return SimpleNamespace(coordinates_angstrom=coordinates)

    monkeypatch.setattr(
        freezing_string,
        "realize_sonic_endpoint_scalar_progress_from_seed",
        realize_midpoint,
    )

    proposal = freezing_string._build_frontier_proposal(
        object(),
        ("H", "H"),
        reactant,
        product,
        path_builder="REACTION_KERNEL_CHART",
        images=11,
        step_size_angstrom=0.2,
        endpoint_start_coordinates_angstrom=endpoint_start,
        endpoint_end_coordinates_angstrom=endpoint_end,
    )

    assert proposal is not None
    assert proposal.product_seed is None
    assert np.isclose(proposal.reactant_seed[1, 0], 0.5)


def test_prepare_freezing_string_freezes_one_step_protocol_without_launch(tmp_path):
    exploration = tmp_path / "exploration"
    manifest, tier1, tier0 = _write_tier2_inputs(exploration)

    prepared = prepare_transition_state_freezing_string(
        manifest,
        tier1_result=tier1,
        tier0_energy_result=tier0,
    )
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert request["string_contract"] == TIER2_STRING_CONTRACT
    assert request["path_builder"] == "MIXED_INTRAFRAGMENT_SONIC_QUATERNION_PATH"
    assert request["path_realization_contract"] == (
        "SHARED_MIXED_SONIC_QUATERNION_CONTINUATION"
    )
    assert request["tier2_escalation"]["reason"] == "TIER1_OPTIMIZATION_INCOMPLETE"
    assert request["endpoint_energy_source"]["kind"] == "TIER0_ENERGY_SCAN"
    assert request["nominal_nodes"] == 9
    assert request["interpolation_images"] == 101
    assert request["optimization_steps_per_node"] == 1
    assert request["frontier_concurrency"] == 2
    assert request["resources"]["concurrent_jobs"] == 2
    assert request["resources"]["maximum_threads"] == 2
    assert any(
        Path(item["path"]).name == "TS_PRELIMINARY_EXPLORATION_PROTOCOL.md"
        for item in request["protected_inputs"]
    )
    assert prepared.launch_plan.backend == "KEYMAKER/surface.freezing_string.v1/xtb"
    assert prepared.launch_plan.host == "local"
    assert not (exploration / "freezing-string" / "freezing-string-results.json").exists()


def test_prepare_freezing_string_accepts_general_sonic_branch_disagreement(tmp_path):
    exploration = tmp_path / "exploration"
    manifest, tier1, tier0 = _write_tier2_inputs(
        exploration,
        path_builder="DUAL_ATTACHMENT_CHART",
        tier1_status="TIER2_REQUIRED_BRANCH_DISAGREEMENT",
        tier0_status="READY_FOR_STANDARD_EXPLOITATION",
    )

    prepared = prepare_transition_state_freezing_string(
        manifest,
        tier1_result=tier1,
        tier0_energy_result=tier0,
    )
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert request["path_realization_contract"] == (
        "INDEPENDENT_ONE_SIDED_FULL_SONIC_PROGRESS"
    )
    assert request["tier2_escalation"]["reason"] == (
        "TIER2_REQUIRED_BRANCH_DISAGREEMENT"
    )


def test_prepare_freezing_string_requires_exact_hessian_evidence_after_complete_tier1(
    tmp_path,
):
    exploration = tmp_path / "exploration"
    manifest, tier1, tier0 = _write_tier2_inputs(
        exploration,
        path_builder="COMMON_PERIODIC_SONIC_PATH",
        tier1_status="TIER1_COMPLETE",
    )

    with pytest.raises(ValueError, match="exact-Hessian exploitation"):
        prepare_transition_state_freezing_string(
            manifest,
            tier1_result=tier1,
            tier0_energy_result=tier0,
        )


def test_prepare_freezing_string_accepts_certified_minimum_endpoint_energies(tmp_path):
    exploration = tmp_path / "exploration"
    manifest, tier1, _tier0 = _write_tier2_inputs(
        exploration,
        path_builder="REACTION_KERNEL_CHART",
    )
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    summary_paths = []
    for index, (endpoint_path, energy) in enumerate(
        zip(manifest_payload["canonical_endpoint_geometries"], (-1.0, -0.9), strict=True)
    ):
        endpoint = freezing_string.read_xyz(Path(endpoint_path))
        summary = exploration / f"minimum-{index}-summary.json"
        summary.write_text(
            json.dumps(
                {
                    "converged": True,
                    "stationary_point": "minimum",
                    "exact_final_hessian": True,
                    "final_hessian_index": 0,
                    "final_energy_hartree": energy,
                    "final_coordinates_angstrom": endpoint.coordinates_angstrom.tolist(),
                }
            ),
            encoding="utf-8",
        )
        summary_paths.append(summary)

    prepared = prepare_transition_state_freezing_string(
        manifest,
        tier1_result=tier1,
        endpoint_optimizer_summaries=summary_paths,
    )
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert request["tier0_energy_result"] is None
    assert request["endpoint_energies_hartree"] == [-1.0, -0.9]
    assert request["endpoint_energy_source"]["kind"] == (
        "CERTIFIED_EXACT_INDEX_ZERO_MINIMA"
    )
    assert request["path_realization_contract"] == (
        "INDEPENDENT_ONE_SIDED_ABSOLUTE_ENDPOINT_SCALAR_SONIC_PROGRESS"
    )


def test_prepare_freezing_string_accepts_documented_exact_hessian_index_mismatch(
    tmp_path,
):
    exploration = tmp_path / "exploration"
    manifest, tier1, tier0 = _write_tier2_inputs(
        exploration,
        path_builder="COMMON_PERIODIC_SONIC_PATH",
        tier1_status="TIER1_COMPLETE",
    )
    exploitation = tmp_path / "standard-link"
    exploitation.joinpath("link").mkdir(parents=True)
    request_path = exploitation / "exploitation-request.json"
    request_path.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.ts_guess_exploitation_request.v1",
                "exact_final_hessian_required": True,
                "required_final_hessian_index": 1,
            }
        ),
        encoding="utf-8",
    )
    hessian_path = exploitation / "link" / "final_cartesian_hessian.json"
    hessian_path.write_text(
        json.dumps(
            {
                "schema": "matrix.link.final_cartesian_hessian.v1",
                "atoms": ["H", "H"],
                "hessian": np.eye(6).tolist(),
            }
        ),
        encoding="utf-8",
    )
    failure_path = exploitation / "exploitation-failure.json"
    failure_path.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.ts_guess_exploitation_failure.v1",
                "request_path": str(request_path),
                "message": (
                    "exact IRC initiation requires one negative optimizer-Hessian "
                    "mode; found 3"
                ),
            }
        ),
        encoding="utf-8",
    )

    prepared = prepare_transition_state_freezing_string(
        manifest,
        tier1_result=tier1,
        tier0_energy_result=tier0,
        tier1_exploitation_failure=failure_path,
    )
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert request["tier2_escalation"]["observed_hessian_index"] == 3
    assert request["tier2_escalation"]["required_hessian_index"] == 1
    assert request["path_realization_contract"] == _path_realization_contract(
        "COMMON_PERIODIC_SONIC_PATH"
    )


def test_prepare_freezing_string_rejects_more_node_optimization_steps(tmp_path):
    manifest = tmp_path / "guess-manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    tier1 = tmp_path / "tier1.json"
    tier1.write_text("{}", encoding="utf-8")
    tier0 = tmp_path / "tier0.json"
    tier0.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError):
        prepare_transition_state_freezing_string(
            manifest,
            tier1_result=tier1,
            tier0_energy_result=tier0,
            optimization_steps_per_node=2,
        )
