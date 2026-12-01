from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_core import CalculationResources
from matrix_et import et_job_status, run_et_job, write_et_point_input
from matrix_gaussian import (
    gaussian_job_status,
    run_gaussian_job,
    write_gaussian_point_input,
)
from matrix_molpro import molpro_job_status, run_molpro_job, write_molpro_point_input
from matrix_mrcc import mrcc_job_status, run_mrcc_job, write_mrcc_point_input
from matrix_orca import orca_job_status, run_orca_job, write_orca_point_input
from matrix_pyscf import (
    pyscf_job_status,
    run_pyscf_job,
    write_pyscf_hessian_input,
    write_pyscf_point_input,
)
from matrix_qm import backend_capability
from matrix_xtb import xtb_job_status, run_xtb_job, write_xtb_point_input


BACKENDS = ("gdv", "orca", "xtb", "molpro", "mrcc", "pyscf", "et")
NORMAL_MARKERS = {
    "gdv": "Normal termination of Gaussian",
    "orca": "ORCA TERMINATED NORMALLY",
    "xtb": "normal termination of xtb",
    "molpro": "Molpro calculation terminated",
    "mrcc": "Normal termination",
    "pyscf": "MATRIX PYSCF TERMINATED NORMALLY",
    "et": "eT terminated successfully!",
}
ERROR_MARKERS = {
    "gdv": "Error termination",
    "orca": "ORCA TERMINATED ABNORMALLY",
    "xtb": "abnormal termination of xtb",
    "molpro": "ERROR EXIT",
    "mrcc": "Fatal error",
    "pyscf": "MATRIX PYSCF FAILED",
    "et": "ERROR",
}
TEST_RESOURCES = CalculationResources(
    process_count=1,
    threads_per_process=1,
    memory_per_job_gb=1.0,
)


def _write_stage_input(workdir: Path, backend: str, stage: str) -> Path:
    atoms = ("H", "H")
    coordinates = np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]])
    if backend == "gdv":
        keyword = "Opt" if stage == "optimization" else "Freq"
        return write_gaussian_point_input(
            workdir / "gauin.gjf",
            atoms,
            coordinates,
            route=f"#p HF/STO-3G {keyword}",
        )
    if backend == "orca":
        keyword = "Opt" if stage == "optimization" else "Freq"
        return write_orca_point_input(
            workdir / "orca.inp",
            atoms,
            coordinates,
            route=f"HF STO-3G {keyword}",
        )
    if backend == "xtb":
        return write_xtb_point_input(workdir / "xtb.xyz", atoms, coordinates)
    if backend == "molpro":
        target = write_molpro_point_input(workdir / "molpro.com", atoms, coordinates)
    elif backend == "mrcc":
        target = write_mrcc_point_input(workdir / "MINP", atoms, coordinates)
    elif backend == "pyscf":
        writer = write_pyscf_hessian_input if stage == "hessian" else write_pyscf_point_input
        return writer(workdir / "pyscf_job.py", atoms, coordinates)
    elif backend == "et":
        target = write_et_point_input(workdir / "et.inp", atoms, coordinates, basis="sto-3g")
    else:  # pragma: no cover - guarded by parametrization
        raise AssertionError(backend)
    target.write_text(
        target.read_text(encoding="utf-8") + f"\n# MATRIX_E2E_STAGE {stage}\n",
        encoding="utf-8",
    )
    return target


def _fake_executable(
    path: Path,
    backend: str,
    stage: str,
    *,
    fail: bool = False,
) -> Path:
    lines = ["#!/bin/sh"]
    markers = [f"MATRIX_E2E_STAGE {stage}"]
    if fail:
        # Deliberately include both markers: an error must always win.
        markers.extend((NORMAL_MARKERS[backend], ERROR_MARKERS[backend]))
    else:
        markers.append(NORMAL_MARKERS[backend])
    if backend == "gdv":
        lines.append("printf '%s\\n' " + " ".join(repr(item) for item in markers) + " > gauin.log")
    else:
        lines.append("printf '%s\\n' " + " ".join(repr(item) for item in markers))
    lines.append(f"exit {9 if fail else 0}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _run_backend(
    backend: str,
    workdir: Path,
    input_path: Path,
    executable: Path,
    stage: str,
):
    if backend == "gdv":
        result = run_gaussian_job(
            workdir,
            executable=str(executable),
            input_path=input_path,
            resources=TEST_RESOURCES,
        )
        return result, gaussian_job_status(workdir), result.log_path
    run, status = {
        "orca": (run_orca_job, orca_job_status),
        "xtb": (run_xtb_job, xtb_job_status),
        "molpro": (run_molpro_job, molpro_job_status),
        "mrcc": (run_mrcc_job, mrcc_job_status),
        "pyscf": (run_pyscf_job, pyscf_job_status),
        "et": (run_et_job, et_job_status),
    }[backend]
    extra_args = ()
    if backend == "xtb":
        extra_args = ("--opt",) if stage == "optimization" else ("--hess",)
    result = run(
        workdir,
        executable=str(executable),
        input_path=input_path,
        extra_args=extra_args,
        resources=TEST_RESOURCES,
    )
    return result, status(workdir), result.output_path


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("stage", ("optimization", "hessian"))
def test_qm_backend_writer_launcher_status_e2e(
    tmp_path,
    backend,
    stage,
    authorized_test_calculation_parent,
):
    del authorized_test_calculation_parent
    workdir = tmp_path / backend / stage
    workdir.mkdir(parents=True)
    input_path = _write_stage_input(workdir, backend, stage)
    executable = _fake_executable(tmp_path / f"fake-{backend}-{stage}.sh", backend, stage)

    result, status, output = _run_backend(backend, workdir, input_path, executable, stage)

    capability = backend_capability(backend)
    assert capability.numerical_gradients or capability.analytic_gradient_families
    assert capability.numerical_hessians or capability.analytic_hessian_families
    assert result.success is True
    assert result.exit_code == 0
    assert status.status == "completed"
    assert status.normal_termination is True
    assert f"MATRIX_E2E_STAGE {stage}" in output.read_text(encoding="utf-8")


@pytest.mark.parametrize("backend", BACKENDS)
def test_qm_backend_controlled_failure_overrides_normal_marker(
    tmp_path,
    backend,
    authorized_test_calculation_parent,
):
    del authorized_test_calculation_parent
    workdir = tmp_path / backend / "failure"
    workdir.mkdir(parents=True)
    input_path = _write_stage_input(workdir, backend, "optimization")
    executable = _fake_executable(
        tmp_path / f"fake-{backend}-failure.sh",
        backend,
        "optimization",
        fail=True,
    )

    result, status, _output = _run_backend(backend, workdir, input_path, executable, "optimization")

    assert result.success is False
    assert result.exit_code == 9
    assert status.status == "failed"
    assert status.error_termination is True
