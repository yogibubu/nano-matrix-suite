from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path

from matrix_core import (
    CalculationLaunchAuthorization,
    CalculationResources,
    authorized_parent_plan_from_environment,
)

from matrix_engines import (
    ExternalQMJobStatus,
    ExternalQMProgramSpec,
    ExternalQMRunResult,
    external_qm_job_status,
    run_external_qm_job,
)


CFOUR_EXECUTABLE = "xcfour"
CFOUR_SPEC = ExternalQMProgramSpec(
    name="CFOUR",
    default_executable=CFOUR_EXECUTABLE,
    env_var="MATRIX_CFOUR_EXE",
    input_candidates=("ZMAT",),
    output_suffix=".out",
    normal_markers=("The final electronic energy", "CFOUR ending normally"),
    error_markers=("CFOUR ending with errors", "Fatal error"),
    pid_file="cfour.pid",
    pass_input_path=False,
)


def _cfour_runtime_environment(
    env: Mapping[str, str] | None,
    resources: CalculationResources | None,
) -> dict[str, str]:
    """Bind CFOUR and its numerical libraries to one authorized CPU budget."""

    supplied = dict(env or {})
    inherited = os.environ.copy()
    inherited.update(supplied)
    effective = resources
    inherited_parent_budget = False
    if effective is None:
        parent = authorized_parent_plan_from_environment(inherited)
        if parent is not None:
            effective = parent.resources
            inherited_parent_budget = True
    if effective is None:
        return supplied

    if inherited_parent_budget:
        # KeyMaker's backend_workers is a total per-job CPU budget expressed
        # by its generic launch plan as N processes x 1 thread.  The packaged
        # CFOUR build is a single-process OpenMP program, so preserve the same
        # total while translating it to 1 process x N threads.
        processes = 1
        openmp_threads = int(effective.threads_per_job)
    else:
        processes = int(effective.process_count)
        openmp_threads = int(effective.threads_per_process)
    supplied.update(
        {
            # CFOUR's driver uses CFOUR_NUM_CORES for MPI-enabled builds and
            # OMP_NUM_THREADS for the threaded modules.  Their product is the
            # authorized per-job CPU envelope.
            "CFOUR_NUM_CORES": str(processes),
            "OMP_NUM_THREADS": str(openmp_threads),
            "OMP_THREAD_LIMIT": str(openmp_threads),
            "OMP_DYNAMIC": "FALSE",
            "OMP_MAX_ACTIVE_LEVELS": "1",
            "OMP_NESTED": "FALSE",
            # The packaged CFOUR 2.00beta build uses Intel MKL for threaded
            # integral work.  Give MKL the same OpenMP budget and keep all
            # alternative BLAS runtimes serial, avoiding competing pools.
            "MKL_NUM_THREADS": str(openmp_threads),
            "MKL_DYNAMIC": "FALSE",
            "OPENBLAS_NUM_THREADS": "1",
            "BLIS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "GOTO_NUM_THREADS": "1",
        }
    )
    return supplied


def cfour_job_status(
    workdir: Path | str,
    *,
    input_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> ExternalQMJobStatus:
    return external_qm_job_status(
        workdir,
        CFOUR_SPEC,
        input_path=input_path,
        output_path=output_path,
    )


def run_cfour_job(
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
    runtime_env = _cfour_runtime_environment(env, resources)
    return run_external_qm_job(
        workdir,
        CFOUR_SPEC,
        executable=executable,
        input_path=input_path,
        output_path=output_path,
        background=background,
        timeout=timeout,
        env=runtime_env,
        extra_args=extra_args,
        resources=resources,
        launch_authorization=launch_authorization,
    )
