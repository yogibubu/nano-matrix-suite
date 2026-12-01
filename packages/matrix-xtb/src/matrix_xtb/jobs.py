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


XTB_EXECUTABLE = "xtb"
XTB_SPEC = ExternalQMProgramSpec(
    name="xTB",
    default_executable=XTB_EXECUTABLE,
    env_var="MATRIX_XTB_EXE",
    input_candidates=("xtb.xyz", "input.xyz", "molecule.xyz"),
    output_suffix=".out",
    normal_markers=("normal termination of xtb",),
    error_markers=("abnormal termination of xtb", "[ERROR]"),
    pid_file="xtb.pid",
)


def xtb_job_status(
    workdir: Path | str,
    *,
    input_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> ExternalQMJobStatus:
    return external_qm_job_status(
        workdir,
        XTB_SPEC,
        input_path=input_path,
        output_path=output_path,
    )


def run_xtb_job(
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
        XTB_SPEC,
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
