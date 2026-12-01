from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from matrix_core import CalculationLaunchAuthorization, CalculationResources

from matrix_engines import (
    ExternalQMJobStatus,
    ExternalQMProgramSpec,
    ExternalQMRunResult,
    external_qm_job_status,
    run_external_qm_job,
)


MRCC_EXECUTABLE = "dmrcc"
MRCC_SPEC = ExternalQMProgramSpec(
    name="MRCC",
    default_executable=MRCC_EXECUTABLE,
    env_var="MATRIX_MRCC_EXE",
    input_candidates=("MINP",),
    output_suffix=".out",
    normal_markers=("Normal termination",),
    error_markers=("Error termination", "Fatal error"),
    pid_file="mrcc.pid",
    pass_input_path=False,
)


def mrcc_job_status(
    workdir: Path | str,
    *,
    input_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> ExternalQMJobStatus:
    return external_qm_job_status(
        workdir,
        MRCC_SPEC,
        input_path=input_path,
        output_path=output_path,
    )


def run_mrcc_job(
    workdir: Path | str,
    *,
    executable: str | None = None,
    input_path: Path | str | None = None,
    output_path: Path | str | None = None,
    background: bool = False,
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
    extra_args: Sequence[str] = (),
    resources: CalculationResources | None = None,
    launch_authorization: CalculationLaunchAuthorization | None = None,
) -> ExternalQMRunResult:
    return run_external_qm_job(
        workdir,
        MRCC_SPEC,
        executable=executable,
        input_path=input_path,
        output_path=output_path,
        background=background,
        timeout=timeout,
        env=env,
        extra_args=extra_args,
        resources=resources,
        launch_authorization=launch_authorization,
    )
