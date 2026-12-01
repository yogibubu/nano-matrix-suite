from __future__ import annotations

import json
from pathlib import Path

import pytest

from matrix_gui.actions import link_optimize_action
from matrix_architect import resolve_initial_geometry_provider
from matrix_gui.project import open_matrix_project
from matrix_link import OptimizerSettings, QMScanBackend
from matrix_link import (
    InitializationWorkflowRequest,
    initialization_request_from_dict,
    plan_initialization_stages,
)


def test_initialization_request_round_trip_preserves_final_method() -> None:
    request = InitializationWorkflowRequest(
        final_backend=QMScanBackend(
            name="pyscf",
            method="B3LYP",
            basis="6-31G*",
            charge=-1,
            multiplicity=2,
            gradient_mode="numerical",
        ),
        method_class="higher_level",
        source_kind="smiles",
        xtb_available=True,
        hf_sto3g_backend="pyscf",
        optimizer_settings=OptimizerSettings(max_steps=27),
    )

    restored = initialization_request_from_dict(request.to_dict())

    assert restored.final_backend.name == "pyscf"
    assert restored.final_backend.method == "B3LYP"
    assert restored.final_backend.basis == "6-31G*"
    assert restored.final_backend.charge == -1
    assert restored.final_backend.multiplicity == 2
    assert restored.final_backend.gradient_mode == "numerical"
    assert restored.hf_sto3g_backend == "pyscf"
    assert restored.optimizer_settings.max_steps == 27


def test_initialization_protocol_rejects_non_sonic_coordinates() -> None:
    with pytest.raises(ValueError, match="SMITH SONIC"):
        InitializationWorkflowRequest(
            final_backend=QMScanBackend(name="pyscf", method="HF", basis="STO-3G"),
            method_class="higher_level",
            coordinate_kind="cartesian",
        )


def test_available_xtb_higher_level_route_uses_one_cartesian_gfn2_stage() -> None:
    assert plan_initialization_stages(
        geometry_status="PREOPTIMIZE",
        method_class="higher_level",
        xtb_available=True,
    ) == (
        {"provider": "GFN-xTB", "action": "optimize_and_hessian"},
        {"provider": "FINAL", "action": "optimize_with_previous_hessian"},
    )


def test_preoptimization_first_stage_uses_cartesian_model(monkeypatch) -> None:
    import matrix_link.initialization_workflow as workflow
    from types import SimpleNamespace

    request = InitializationWorkflowRequest(
        final_backend=QMScanBackend(name="pyscf", method="B3LYP", basis="6-31G*"),
        method_class="higher_level",
    )
    monkeypatch.setattr(
        workflow,
        "coordinate_model_from_xyzin",
        lambda path, *, kind, coordinates: SimpleNamespace(kind=kind),
    )
    xyzin = Path("water.xyzin")
    cartesian = workflow._coordinate_model(
        xyzin, request, coordinate_kind="cartesian"
    )
    sonic = workflow._coordinate_model(xyzin, request)

    assert cartesian.kind == "cartesian"
    assert sonic.kind == "sonic"


def test_gfn2_provider_is_always_autonomous_matrix_gfn2(monkeypatch) -> None:
    import matrix_link.initialization_workflow as workflow
    import matrix_link.matrix_gfn2_backend as matrix_gfn2_backend

    request = InitializationWorkflowRequest(
        final_backend=QMScanBackend(name="pyscf", method="B3LYP", basis="6-31G*"),
        method_class="higher_level",
        xtb_executable="/forbidden/xtb",
    )
    monkeypatch.setattr(matrix_gfn2_backend, "matrix_gfn2_available", lambda: True)

    backend = workflow._provider_backend("GFN-xTB", request)

    assert backend is not None
    assert backend.name == "matrix_gfn2"
    assert backend.method == "MATRIX-GFN2"
    assert backend.executable is None
    assert backend.route == ""


def test_gfn2_provider_fails_if_matrix_gfn2_is_missing_instead_of_launching_xtb(
    monkeypatch,
) -> None:
    import matrix_link.initialization_workflow as workflow
    import matrix_link.matrix_gfn2_backend as matrix_gfn2_backend

    request = InitializationWorkflowRequest(
        final_backend=QMScanBackend(name="pyscf", method="B3LYP", basis="6-31G*"),
        method_class="higher_level",
        xtb_executable="/forbidden/xtb",
    )
    monkeypatch.setattr(matrix_gfn2_backend, "matrix_gfn2_available", lambda: False)

    with pytest.raises(RuntimeError, match="autonomous MATRIX-GFN2"):
        workflow._provider_backend("GFN-xTB", request)


@pytest.mark.parametrize("xtb_available", [True, False])
def test_preoptimization_always_starts_with_resident_gfn2(
    xtb_available: bool,
) -> None:
    route = plan_initialization_stages(
        geometry_status="PREOPTIMIZE",
        method_class="higher_level",
        xtb_available=xtb_available,
    )

    assert route[0]["provider"] == "GFN-xTB"


def test_architect_resolves_both_canonical_low_layer_providers() -> None:
    gfnff = resolve_initial_geometry_provider("GFN-FF", xtb_executable="/opt/xtb")
    uff = resolve_initial_geometry_provider("UFF")

    assert gfnff.owner == "ARCHITECT"
    assert gfnff.runtime_backend == "xtb"
    assert gfnff.route == "--gfnff"
    assert gfnff.executable == "/opt/xtb"
    assert uff.owner == "ARCHITECT"
    assert uff.runtime_backend == "architect_uff"


def test_keymaker_action_uses_canonical_initialization_request(tmp_path) -> None:
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(
        "3\nwater\nO 0 0 0\nH 0.75 0.58 0\nH -0.75 0.58 0\n"
        "#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    variables = tmp_path / "variables.json"
    variables.write_text("{}\n", encoding="utf-8")
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    run_dir = tmp_path / "run"

    action = link_optimize_action(
        project,
        backend="pyscf",
        run_dir=run_dir,
        optimized_xyzin=tmp_path / "optimized.xyzin",
        method="B3LYP",
        basis="6-31G*",
        variables=variables,
        initialization_protocol=True,
        initial_geometry_source_kind="smiles",
        initial_geometry_quality="requires_preoptimization",
        xtb_available=False,
    )

    assert "initialization-run" in action.request.command
    payload = json.loads((run_dir / "initialization_request.json").read_text())
    assert payload["schema"] == "matrix.link.initialization_workflow_request.v1"
    assert payload["hf_sto3g_backend"] == "auto"
    assert payload["source_kind"] == "smiles"
    assert payload["geometry_quality_override"] == "requires_preoptimization"
    assert payload["variables"] == str(variables)
    assert payload["xtb_available"] is False
    assert payload["optimizer_settings"]["initial_hessian_model"] == (
        "lindh_swart_special"
    )
    assert payload["optimizer_settings"]["convergence_profile"] == "stationary"
    assert action.request.parameters["link_optimizer_protocol_version"] == "2.39.0"


def test_keymaker_enables_owner_chart_lifecycle_for_complete_sonic(tmp_path) -> None:
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(
        "3\nwater\nO 0 0 0\nH 0.75 0.58 0\nH -0.75 0.58 0\n"
        "#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    run_dir = tmp_path / "run"

    action = link_optimize_action(
        project,
        backend="pyscf",
        run_dir=run_dir,
        optimized_xyzin=tmp_path / "optimized.xyzin",
        method="B3LYP",
        basis="6-31G*",
        initialization_protocol=True,
    )

    request = json.loads(
        (run_dir / "initialization_request.json").read_text(encoding="utf-8")
    )
    assert request["chart_lifecycle"] is True
    assert action.request.parameters["chart_lifecycle"] is True


def test_keymaker_limited_memory_uses_frozen_chart_without_dense_seed(tmp_path) -> None:
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(
        "3\nwater\nO 0 0 0\nH 0.75 0.58 0\nH -0.75 0.58 0\n"
        "#GIC\nSCHEMA oracle.xyz.gic.v1\n",
        encoding="utf-8",
    )
    project = open_matrix_project(xyzin, workdir=tmp_path / "workspace")
    run_dir = tmp_path / "run"

    action = link_optimize_action(
        project,
        backend="pyscf",
        run_dir=run_dir,
        optimized_xyzin=tmp_path / "optimized.xyzin",
        method="B3LYP",
        basis="6-31G*",
        initialization_protocol=True,
        step_model="lbfgs",
        fixed_atoms=(1,),
        lbfgs_history=10,
    )

    command = action.request.command
    assert "initialization-run" not in command
    assert command[command.index("--step-model") + 1] == "lbfgs"
    assert command[command.index("--fixed-atom") + 1] == "1"
    assert "--chart-lifecycle" not in command
    assert action.request.parameters["initialization_protocol"] is False
    assert action.request.parameters["chart_lifecycle"] is False
