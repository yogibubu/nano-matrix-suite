from __future__ import annotations

import json

import pytest

from matrix_core import CalculationResources, authorize_calculation_launch
from matrix_gui.calculation_gateway import (
    authorize_gateway_environment,
    prepare_gateway_command,
)
from matrix_gui.keymaker_operations import launch_background_job


def _authorized_gateway(tmp_path, *, threads_per_process=1):
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.menu_request.v1",
                "calculation_protocol": "qm.energy.v1",
            }
        ),
        encoding="utf-8",
    )
    command = ("synthetic-owner", str(request))
    prepared = prepare_gateway_command(
        protocol="qm.energy.v1",
        command=command,
        backend="pytest",
        input_path=request,
        resources=CalculationResources(
            process_count=1,
            threads_per_process=threads_per_process,
            memory_per_job_gb=1.0,
        ),
        host="TEST",
        workdir=tmp_path,
    )
    approval = authorize_calculation_launch(
        prepared.launch_plan,
        approved_plan_sha256=prepared.launch_plan.sha256,
        authorized_by="pytest",
    )
    authorization = authorize_gateway_environment(
        prepared,
        approval,
        bundle_path=tmp_path / "authorization.json",
    )
    return request, command, authorization


def test_background_launch_enforces_authorized_numerical_thread_limit(
    tmp_path, monkeypatch
):
    request, command, authorization = _authorized_gateway(
        tmp_path, threads_per_process=16
    )
    captured = {}

    class Process:
        pid = 424242

    def fake_popen(*args, **kwargs):
        captured["args"] = args
        captured["environment"] = dict(kwargs["env"])
        return Process()

    monkeypatch.setattr(
        "matrix_gui.keymaker_operations.subprocess.Popen", fake_popen
    )
    monkeypatch.setattr(
        "matrix_gui.keymaker_operations.os.sched_getaffinity",
        lambda _pid: set(range(64)),
        raising=False,
    )
    monkeypatch.setattr(
        "matrix_gui.keymaker_operations.shutil.which",
        lambda name: "/usr/bin/taskset" if name == "taskset" else None,
    )

    launch_background_job(request, command, authorization=authorization)

    environment = captured["environment"]
    for key in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "GOTO_NUM_THREADS",
    ):
        assert environment[key] == "16"
    assert environment["MATRIX_AUTHORIZED_THREADS_PER_PROCESS"] == "16"
    assert captured["args"][0][:3] == (
        "/usr/bin/taskset",
        "--cpu-list",
        ",".join(str(value) for value in range(16)),
    )


def test_calculation_background_launch_rejects_gateway_bypass(tmp_path):
    request, command, _authorization = _authorized_gateway(tmp_path)

    with pytest.raises(PermissionError, match="exact gateway authorization"):
        launch_background_job(request, command)


def test_gateway_authorization_cannot_be_reused_for_another_launch(tmp_path):
    request, command, authorization = _authorized_gateway(tmp_path)

    with pytest.raises(ValueError, match="command does not match"):
        launch_background_job(request, (*command, "--changed"), authorization=authorization)

    request.write_text(request.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="content changed"):
        launch_background_job(request, command, authorization=authorization)
