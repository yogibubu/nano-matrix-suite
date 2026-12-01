from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_link import (
    ModeSymmetryAnalysis,
    TransitionStateBranchPlan,
    TransitionStateBranchSeed,
    TransitionStateBranchingSettings,
    branch_transition_state,
    classify_transition_state_modes,
)


ROOT = Path(__file__).resolve().parents[1]


def _analysis(*, total: bool) -> ModeSymmetryAnalysis:
    return ModeSymmetryAnalysis(
        parent_point_group="Cs",
        preserving_operation_labels=("E", "sigma_xy") if total else ("E",),
        branch_exchanging_operation_labels=() if total else ("sigma_xy",),
        broken_operation_labels=(),
        relative_residuals=(),
        tolerance=1.0e-5,
    )


def test_index_two_classifier_distinguishes_reaction_and_transverse_modes() -> None:
    reaction, transverse = classify_transition_state_modes(
        (-900.0, -40.0, 500.0),
        {0: _analysis(total=True), 1: _analysis(total=False)},
    )

    assert reaction == 0
    assert transverse == 1


def test_near_degenerate_imaginary_pair_is_resolved_by_group_projector() -> None:
    import matrix_link.transition_state_branching as branching_module
    from matrix_chem import MolecularSymmetry, SymmetryOperation

    identity = SymmetryOperation(
        label="E",
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        permutation=(1,),
        max_deviation=0.0,
    )
    reflection = SymmetryOperation(
        label="sigma_xy",
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        permutation=(1,),
        max_deviation=0.0,
    )
    symmetry = MolecularSymmetry(
        point_group="Cs",
        operations=(identity, reflection),
        atom_classes=((1,),),
        max_deviation=0.0,
        mean_deviation=0.0,
    )
    root2 = np.sqrt(2.0)
    modes = SimpleNamespace(
        mass_weighted_modes=np.asarray(
            (((1.0 / root2, 0.0, 1.0 / root2),), ((1.0 / root2, 0.0, -1.0 / root2),))
        ),
        eigenvalues=np.asarray((-0.0300, -0.0301)),
    )

    reaction, transverse, *_rest, analysis, audit = (
        branching_module._resolve_imaginary_mode_subspace(
            ("H",), modes, np.asarray((0, 1)), symmetry, tolerance=1.0e-8
        )
    )

    assert abs(reaction[2]) < 1.0e-12
    assert abs(transverse[0]) < 1.0e-12
    assert not analysis.is_totally_symmetric
    assert audit["policy"] == "group_projector_in_mass_weighted_index_two_subspace"


@pytest.mark.parametrize("case_id", (20, 22))
def test_baker_20_and_22_qualify_for_symmetry_lowered_ts_branching(case_id: int) -> None:
    payload = json.loads(
        (
            ROOT / "benchmarks/smith/baker_ts/link_final_reference/exact_frequency_validation.json"
        ).read_text(encoding="utf-8")
    )
    case = next(item for item in payload["cases"] if item["case_id"] == case_id)
    imaginary = [
        (frequency, irrep)
        for frequency, irrep in zip(case["frequencies_cm-1"], case["mode_irreps"], strict=True)
        if frequency < -1.0e-6
    ]
    analyses = {
        index: _analysis(total=irrep == case["totally_symmetric_irrep"])
        for index, (_frequency, irrep) in enumerate(imaginary)
    }

    reaction, transverse = classify_transition_state_modes(
        [item[0] for item in imaginary], analyses
    )

    assert case["final_point_group"] == "CS"
    assert case["full_space_hessian_index"] == 2
    assert imaginary[reaction][1] == "A'"
    assert imaginary[transverse][1] == "A''"
    assert analyses[transverse].preserving_operation_labels == ("E",)


def test_branch_driver_preserves_kernel_uses_subgroup_and_selects_certified_branch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matrix_chem
    import matrix_link.optimizer as optimizer_module
    import matrix_link.transition_state_branching as branching_module
    import matrix_oracle
    import matrix_smith
    from matrix_chem import MolecularSymmetry, SymmetryOperation

    identity = SymmetryOperation(
        label="E",
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        permutation=(1, 2),
        max_deviation=0.0,
    )
    c1 = MolecularSymmetry(
        point_group="C1",
        operations=(identity,),
        atom_classes=((1,), (2,)),
        max_deviation=0.0,
        mean_deviation=0.0,
    )
    source = tmp_path / "source.xyzin"
    source.write_text("2\nTS\nH -0.4 0 0\nH 0.4 0 0\n", encoding="utf-8")
    coordinates = np.asarray(((-0.4, 0.0, 0.0), (0.4, 0.0, 0.0)))
    reaction = np.asarray((-1.0, 0.0, 0.0, 1.0, 0.0, 0.0))
    transverse = np.asarray((0.0, 0.0, -1.0, 0.0, 0.0, 1.0))
    seeds = tuple(
        TransitionStateBranchSeed(
            atoms=("H", "H"),
            source_coordinates_angstrom=coordinates,
            coordinates_angstrom=coordinates + direction * 0.01 * transverse.reshape((2, 3)),
            direction=direction,
            reaction_mode_index=1,
            reaction_frequency_cm=-900.0,
            reaction_cartesian_mode=reaction / np.linalg.norm(reaction),
            distortion_mode_index=2,
            distortion_frequency_cm=-40.0,
            distortion_cartesian_mode=transverse,
            mode_symmetry=_analysis(total=False),
        )
        for direction in (-1, 1)
    )
    plan = TransitionStateBranchPlan(
        source_hessian=np.eye(6),
        source_gradient=np.zeros(6),
        seeds=seeds,
        parent_point_group="Cs",
    )

    @dataclass(frozen=True)
    class FakeSettings:
        stationary_point: str = "transition_state"
        compute_final_hessian: bool = True
        require_exact_final_hessian: bool = True
        transition_mode_overlap_threshold: float = 0.5
        resume: bool = False

    source_result = SimpleNamespace(
        settings=FakeSettings(),
        summary_path=tmp_path / "source-summary.json",
        final_cartesian_hessian_path=tmp_path / "source-hessian.json",
        final_hessian_index=2,
    )
    source_result.summary_path.write_text("{}\n", encoding="utf-8")
    source_result.final_cartesian_hessian_path.write_text("{}\n", encoding="utf-8")
    kernel = (SimpleNamespace(atoms=(1, 2), role="FORMING"),)
    captured_sycart_paths: list[Path] = []
    captured_references: list[np.ndarray] = []
    captured_model_kwargs: list[dict[str, object]] = []
    captured_resume: list[bool] = []
    failure = {"optimize_plus": False, "topology_plus": False}

    def fake_materialize(_source, target, *_args, **_kwargs):
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    def fake_optimize(xyzin, **kwargs):
        direction = -1 if "branch-minus" in str(xyzin) else 1
        if direction > 0 and failure["optimize_plus"]:
            raise RuntimeError("synthetic plus-branch failure")
        captured_references.append(np.asarray(kwargs["initial_transition_mode_cartesian"]))
        captured_resume.append(bool(kwargs["settings"].resume))
        optimization_root = Path(kwargs["run_dir"])
        optimization_root.mkdir(parents=True, exist_ok=True)
        summary = optimization_root / "summary.json"
        cache = optimization_root / "optimizer_cache.jsonl"
        contract = optimization_root / "optimizer_cache_contract.json"
        hessian = optimization_root / "final_cartesian_hessian.json"
        for path in (summary, cache, hessian):
            path.write_text("{}\n", encoding="utf-8")
        contract.write_text('{"schema": "cache-contract"}\n', encoding="utf-8")
        return SimpleNamespace(
            converged=True,
            exact_final_hessian=True,
            final_hessian_index=1,
            final_energy_hartree=-2.0 if direction < 0 else -1.9,
            summary_path=summary,
            cache_path=cache,
            final_cartesian_hessian_path=hessian,
            atoms=("H", "H"),
            final_coordinates_angstrom=coordinates,
        )

    monkeypatch.setattr(branching_module, "plan_transition_state_branches", lambda *_a, **_k: plan)
    monkeypatch.setattr(branching_module, "_parent_symmetry", lambda *_a, **_k: c1)
    monkeypatch.setattr(branching_module, "_reaction_mode_overlap", lambda *_a, **_k: 0.99)
    monkeypatch.setattr(matrix_oracle, "materialize_optimization_chart_artifact", fake_materialize)
    monkeypatch.setattr(
        matrix_chem,
        "read_oracle_transition_state_geometry_contract",
        lambda *_a, **_k: SimpleNamespace(reaction_kernel=kernel),
    )
    monkeypatch.setattr(matrix_chem, "read_molecular_symmetry", lambda *_a, **_k: c1)

    def fake_topology(path, **_kwargs):
        changed = failure["topology_plus"] and "branch-plus" in str(path)
        return {"topology_sha256": "changed-topology" if changed else "same-topology"}

    monkeypatch.setattr(matrix_chem, "topology_snapshot_from_xyzin", fake_topology)

    def fake_sycart(path):
        resolved = Path(path)
        captured_sycart_paths.append(resolved)
        scale = 2.0 if "branch-plus" in str(resolved) else 1.0
        return SimpleNamespace(
            point_group="Cs",
            vectors=((scale, 0.0), (0.0, 1.0)),
            irreps=("A'", 'A"'),
        )

    monkeypatch.setattr(matrix_smith, "write_sycart_build_section", fake_sycart)

    def fake_coordinate_model(*_args, **kwargs):
        captured_model_kwargs.append(kwargs)
        return object()

    monkeypatch.setattr(optimizer_module, "coordinate_model_from_xyzin", fake_coordinate_model)
    monkeypatch.setattr(
        optimizer_module,
        "optimizer_hessian_from_cartesian",
        lambda *_a, **_k: np.eye(2),
    )
    monkeypatch.setattr(optimizer_module, "optimize_geometry", fake_optimize)
    monkeypatch.setattr(
        optimizer_module,
        "optimizer_result_to_json",
        lambda result: {"energy": result.final_energy_hartree},
    )

    result = branch_transition_state(
        source,
        source_result,
        run_dir=tmp_path / "branches",
        settings=TransitionStateBranchingSettings(
            enabled=True,
            allow_symmetry_lowering=True,
        ),
    )

    assert result.certified
    assert result.selected_attempt is not None
    assert result.selected_attempt.seed.direction == -1
    assert [path.parent.name for path in captured_sycart_paths] == [
        "branch-minus",
        "branch-plus",
    ]
    assert all(kwargs["kind"] == "sycart" for kwargs in captured_model_kwargs)
    assert all(kwargs["coordinates"] == ("SYC001", "SYC002") for kwargs in captured_model_kwargs)
    assert all(kwargs["task_regime"] == "TRANSITION_STATE" for kwargs in captured_model_kwargs)
    assert all("symmetry_group" not in kwargs for kwargs in captured_model_kwargs)
    assert len(captured_references) == 2
    payload = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "matrix.link.transition_state_branching.v2"
    assert payload["branch_coordinate_kind"] == "sycart"
    assert all(
        attempt["provenance"]["optimizer_cache_contract"]["sha256"]
        for attempt in payload["attempts"]
    )
    assert (
        payload["attempts"][0]["provenance"]["sycart_chart_sha256"]
        != payload["attempts"][1]["provenance"]["sycart_chart_sha256"]
    )

    failure["optimize_plus"] = True
    partial = branch_transition_state(
        source,
        source_result,
        run_dir=tmp_path / "partial",
        settings=TransitionStateBranchingSettings(
            enabled=True,
            allow_symmetry_lowering=True,
        ),
    )
    assert partial.certified
    assert partial.selected_attempt is not None
    assert partial.selected_attempt.seed.direction == -1
    assert partial.attempts[1].error == "RuntimeError: synthetic plus-branch failure"

    failure["optimize_plus"] = False
    failure["topology_plus"] = True
    connectivity = branch_transition_state(
        source,
        source_result,
        run_dir=tmp_path / "connectivity",
        settings=TransitionStateBranchingSettings(
            enabled=True,
            allow_symmetry_lowering=True,
        ),
    )
    assert connectivity.certified
    assert connectivity.attempts[1].error is not None
    assert "connectivity" in connectivity.attempts[1].error

    failure["topology_plus"] = False
    resumed = branch_transition_state(
        source,
        source_result,
        run_dir=tmp_path / "branches",
        settings=TransitionStateBranchingSettings(
            enabled=True,
            allow_symmetry_lowering=True,
            resume=True,
        ),
    )
    assert resumed.certified
    assert captured_resume[-2:] == [True, True]
    resumed_payload = json.loads(resumed.summary_path.read_text(encoding="utf-8"))
    assert resumed_payload["resumed_from_checkpoint"] is True

    source_result.summary_path.write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="checkpoint identity changed"):
        branch_transition_state(
            source,
            source_result,
            run_dir=tmp_path / "branches",
            settings=TransitionStateBranchingSettings(
                enabled=True,
                allow_symmetry_lowering=True,
                resume=True,
            ),
        )
    np.testing.assert_allclose(captured_references[0], reaction / np.linalg.norm(reaction))
    payload = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert payload["branch_coordinate_kind"] == "sycart"


def test_exact_index_two_ts_is_returned_for_branching_instead_of_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matrix_link.optimizer as optimizer_module
    from matrix_link import OptimizerSettings

    coordinates = np.asarray(((0.0, 0.0, 0.0),))
    exact = SimpleNamespace(
        coordinates_angstrom=coordinates,
        gradient_hartree_per_bohr=None,
        result=SimpleNamespace(hessian_hartree_per_bohr2=np.eye(3)),
    )
    modes = SimpleNamespace(
        frequencies_cm=(-100.0, -20.0, 50.0),
        cartesian_directions=np.eye(3),
    )
    monkeypatch.setattr(
        optimizer_module,
        "_evaluate_final_cartesian_hessian",
        lambda *_a, **_k: exact,
    )
    monkeypatch.setattr(
        optimizer_module,
        "optimizer_hessian_from_cartesian",
        lambda *_a, **_k: np.eye(3),
    )
    monkeypatch.setattr(
        optimizer_module,
        "_exact_cartesian_normal_modes",
        lambda *_a, **_k: modes,
    )

    result = optimizer_module._validate_final_transition_state(
        SimpleNamespace(atoms=("H",)),
        SimpleNamespace(coordinates_angstrom=coordinates),
        np.zeros(3),
        SimpleNamespace(kind="cartesian"),
        np.eye(3),
        OptimizerSettings(
            stationary_point="transition_state",
            compute_final_hessian=True,
            require_exact_final_hessian=True,
            verify_irc=True,
        ),
        None,
        tmp_path,
    )

    assert result[1] is True
    assert result[3] == (-100.0, -20.0, 50.0)
    assert result[-1]["exact_hessian"] is True
    assert result[-1]["one_imaginary_frequency"] is False
    assert result[-1]["exact_mode_overlap"] is False
