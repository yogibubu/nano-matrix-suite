from __future__ import annotations

from pathlib import Path
import json
import os
import re
import subprocess
import sys

import pytest

from matrix_engines import (
    RemoteQMMetadata,
    prepare_remote_qm_launch_plan,
    remote_qm_fetch,
    remote_qm_job_status,
    remote_qm_output_completed_normally,
    remote_qm_submit,
)
from matrix_core import (
    CALCULATION_AUTHORIZATION_BUNDLE_ENV,
    CalculationLaunchError,
    CalculationResources,
    authorize_calculation_launch,
    build_calculation_launch_plan,
    build_run_manifest,
    read_basic_section,
    read_sectioned_lines,
    section_content,
    write_calculation_authorization_bundle,
)
from matrix_core.cli import main
from matrix_core.entrypoints import matrix_command
from matrix_cli.parser import build_parser
from matrix_cfour import cfour_job_status, run_cfour_job
from matrix_molpro import molpro_job_status, run_molpro_job
from matrix_mrcc import mrcc_job_status, run_mrcc_job
from matrix_oracle.qm_jobs import OracleQMJobsController
from matrix_orca import orca_job_status, run_orca_job


ROOT = Path(__file__).resolve().parents[1]
QM_LAUNCHERS = ROOT / "tests" / "fixtures" / "qm_launchers"


def _resources() -> CalculationResources:
    return CalculationResources(
        process_count=1,
        threads_per_process=1,
        memory_per_job_gb=1.0,
    )


def _remote_authorization(source, *, engine, host, extra_args=()):
    resources = _resources()
    plan = prepare_remote_qm_launch_plan(
        source,
        engine=engine,
        host=host,
        extra_args=extra_args,
        resources=resources,
    )
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
    )
    return resources, authorization


def _install_parent_authorization(monkeypatch, tmp_path, input_path, *, resources=None):
    resources = resources or _resources()
    plan = build_calculation_launch_plan(
        backend="test-parent",
        input_path=input_path,
        command=("test-parent", str(input_path)),
        resources=resources,
    )
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
    )
    bundle = write_calculation_authorization_bundle(
        tmp_path / "test-calculation-authorization.json",
        plan,
        authorization,
    )
    monkeypatch.setenv(CALCULATION_AUTHORIZATION_BUNDLE_ENV, str(bundle))


def _run_authorized_cli(arguments, capsys):
    preflight = [*arguments, "--memory-per-job-gb", "1"]
    assert main(preflight) == 2
    output = capsys.readouterr().out
    match = re.search(r"Launch plan SHA-256: ([0-9a-f]{64})", output)
    assert match is not None
    return main(
        [
            *preflight,
            "--authorize-launch-plan-sha256",
            match.group(1),
        ]
    )


def test_remote_qm_parser_uses_job_root_not_matrix_checkout(monkeypatch):
    monkeypatch.setenv("MATRIX_REMOTE_ROOT", "~/MATRIX")
    monkeypatch.setenv("MATRIX_REMOTE_QM_ROOT", "~/matrix")

    args = build_parser(repo_root=ROOT).parse_args(["qm", "remote-status"])

    assert args.machine == ""
    assert args.remote_root == ""


def test_qm_launcher_golden_manifest_covers_all_engines(tmp_path):
    manifest = json.loads((QM_LAUNCHERS / "golden_manifest.json").read_text(encoding="utf-8"))
    engines = {case["engine"] for case in manifest["cases"]}

    assert manifest["schema"] == "matrix.qm_launcher_golden.v1"
    assert engines == {
        "gdv32",
        "g16",
        "molpro",
        "orca",
        "mrcc",
        "cfour",
        "xtb",
        "pyscf",
        "et",
    }

    for case in manifest["cases"]:
        input_path = QM_LAUNCHERS / case["input"]
        output_path = tmp_path / f"{case['engine']}{case['native_output_suffix']}"
        output_path.write_text("golden output placeholder\n", encoding="utf-8")
        run_manifest = build_run_manifest(
            workflow=f"qm.launcher.{case['engine']}",
            status="golden",
            run_dir=tmp_path / case["engine"],
            inputs={"input": input_path},
            outputs={"native_output": output_path},
            parameters={"promote_modes": case["promote_modes"]},
            backend={"name": case["engine"], "executable": case["engine"]},
            command=case["local_command"],
        )

        assert input_path.is_file()
        assert run_manifest.framework == "MATRIX"
        assert run_manifest.inputs["input"].endswith(case["input"])
        assert run_manifest.outputs["native_output"].endswith(case["native_output_suffix"])


@pytest.mark.parametrize(
    "case_name",
    (
        "gdv32_h2.gjf",
        "g16_h2.gjf",
        "molpro_h2.com",
        "orca_h2.inp",
        "mrcc_h2.MINP",
        "cfour_h2.ZMAT",
        "xtb_h2.xyz",
        "pyscf_h2.py",
        "et_h2.inp",
    ),
)
def test_qm_launcher_golden_inputs_can_be_remote_submitted(case_name):
    source = QM_LAUNCHERS / case_name
    runner = _FakeRemoteRunner(QM_LAUNCHERS)
    engine = case_name.split("_", maxsplit=1)[0]
    resources, authorization = _remote_authorization(
        source,
        engine=engine,
        host="researcher@oracle.example.invalid",
    )

    result = remote_qm_submit(
        source,
        engine=engine,
        host="researcher@oracle.example.invalid",
        runner=runner,
        resources=resources,
        launch_authorization=authorization,
    )

    assert result.engine == engine
    assert result.job == f"job-{engine}"
    assert result.native_output.endswith(".log" if engine in {"gdv32", "g16"} else ".out")
    assert any(call[0] == "scp" and call[1] == str(source.resolve()) for call in runner.calls)


def test_molpro_launcher_uses_shared_external_qm_runner(tmp_path, monkeypatch):
    (tmp_path / "molpro.com").write_text("***,water\ngeometry={H}\n", encoding="utf-8")
    executable = _fake_executable(
        tmp_path / "fake_molpro.sh",
        "printf 'Molpro calculation terminated\\nVariable memory released\\n'\n",
    )
    _install_parent_authorization(monkeypatch, tmp_path, tmp_path / "molpro.com")

    result = run_molpro_job(tmp_path, executable=str(executable))
    status = molpro_job_status(tmp_path)

    assert result.success is True
    assert result.exit_code == 0
    assert result.output_path == tmp_path / "molpro.out"
    assert status.status == "completed"
    assert status.normal_termination is True
    assert "Variable memory released" in result.output_path.read_text(encoding="utf-8")


def test_molpro_parallel_options_precede_the_input_basename(tmp_path, monkeypatch):
    (tmp_path / "molpro.com").write_text("***,water\ngeometry={H}\n", encoding="utf-8")
    executable = _fake_noarg_executable(
        tmp_path / "fake_molpro_args.sh",
        "printf '%s\\n' \"$@\" > argv.txt\n"
        "printf 'Molpro calculation terminated\\nVariable memory released\\n'\n",
    )
    resources = CalculationResources(
        process_count=4,
        threads_per_process=1,
        memory_per_job_gb=8.0,
    )
    _install_parent_authorization(
        monkeypatch,
        tmp_path,
        tmp_path / "molpro.com",
        resources=resources,
    )

    result = run_molpro_job(
        tmp_path,
        executable=str(executable),
        extra_args=("-n", "4"),
        resources=resources,
    )

    assert result.success is True
    assert (tmp_path / "argv.txt").read_text(encoding="utf-8").splitlines() == [
        "-n",
        "4",
        "molpro.com",
    ]


def test_molpro_timeout_is_retried_once(tmp_path, monkeypatch):
    (tmp_path / "molpro.com").write_text("***,water\ngeometry={H}\n", encoding="utf-8")
    executable = _fake_noarg_executable(
        tmp_path / "fake_molpro_stall_once.sh",
        "if test ! -f attempt.marker; then\n"
        "  : > attempt.marker\n"
        "  sleep 2\n"
        "else\n"
        "  printf 'Molpro calculation terminated\\nVariable memory released\\n'\n"
        "fi\n",
    )
    _install_parent_authorization(monkeypatch, tmp_path, tmp_path / "molpro.com")

    result = run_molpro_job(tmp_path, executable=str(executable), timeout=0.5)

    assert result.success is True
    telemetry = (tmp_path / "matrix_qm_telemetry.jsonl").read_text(encoding="utf-8")
    assert telemetry.count('"phase": "queued"') == 2
    assert telemetry.count('"phase": "failed"') == 1
    assert telemetry.count('"phase": "completed"') == 1


def test_external_qm_runner_prepends_absolute_executable_directory(tmp_path, monkeypatch):
    (tmp_path / "molpro.com").write_text("***,water\ngeometry={H}\n", encoding="utf-8")
    helper = tmp_path / "helper_molpro"
    helper.write_text(
        "#!/bin/sh\nprintf 'Molpro calculation terminated\\nVariable memory released\\n'\n",
        encoding="utf-8",
    )
    helper.chmod(0o755)
    executable = _fake_executable(
        tmp_path / "fake_molpro_with_helper.sh",
        "helper_molpro\n",
    )
    _install_parent_authorization(monkeypatch, tmp_path, tmp_path / "molpro.com")

    result = run_molpro_job(tmp_path, executable=str(executable))

    assert result.success is True
    assert "Variable memory released" in result.output_path.read_text(encoding="utf-8")


def test_orca_launcher_uses_shared_external_qm_runner(tmp_path, monkeypatch):
    (tmp_path / "orca.inp").write_text("! HF STO-3G\n* xyz 0 1\nH 0 0 0\n*\n", encoding="utf-8")
    executable = _fake_executable(
        tmp_path / "fake_orca.sh",
        "printf '****ORCA TERMINATED NORMALLY****\\n'\n",
    )
    _install_parent_authorization(monkeypatch, tmp_path, tmp_path / "orca.inp")

    result = run_orca_job(tmp_path, executable=str(executable))
    status = orca_job_status(tmp_path)

    assert result.success is True
    assert result.exit_code == 0
    assert result.output_path == tmp_path / "orca.out"
    assert status.status == "completed"
    assert status.normal_termination is True


def test_orca_launcher_passes_input_basename_from_workdir(tmp_path, monkeypatch):
    workdir = tmp_path / "a" / "deeply" / "nested" / "orca" / "point"
    workdir.mkdir(parents=True)
    input_path = workdir / "orca.inp"
    input_path.write_text("! HF STO-3G\n* xyz 0 1\nH 0 0 0\n*\n", encoding="utf-8")
    executable = _fake_executable(
        tmp_path / "fake_orca_relative_input.sh",
        "printf 'input=%s\\n' \"$1\"\nprintf 'ORCA TERMINATED NORMALLY\\n'\n",
    )
    _install_parent_authorization(monkeypatch, tmp_path, input_path)

    result = run_orca_job(workdir, executable=str(executable))

    assert result.success is True
    output = result.output_path.read_text(encoding="utf-8")
    assert "input=orca.inp" in output
    assert f"input={input_path}" not in output


def test_shared_external_qm_runner_fails_before_process_without_authorization(tmp_path):
    (tmp_path / "orca.inp").write_text(
        "! SP\n* xyz 0 1\nH 0 0 0\n*\n",
        encoding="utf-8",
    )
    marker = tmp_path / "executed"
    executable = _fake_executable(
        tmp_path / "must_not_run.sh",
        f"touch {marker}\n",
    )

    with pytest.raises(CalculationLaunchError, match="authorization"):
        run_orca_job(
            tmp_path,
            executable=str(executable),
            resources=_resources(),
        )

    assert not marker.exists()


def test_external_qm_runner_emits_only_lifecycle_telemetry(tmp_path, monkeypatch):
    (tmp_path / "orca.inp").write_text("! SP\n* xyz 0 1\nH 0 0 0\n*\n", encoding="utf-8")
    executable = _fake_executable(
        tmp_path / "fake_orca_telemetry.sh",
        "printf 'ORCA TERMINATED NORMALLY\\n'\n",
    )
    _install_parent_authorization(monkeypatch, tmp_path, tmp_path / "orca.inp")

    result = run_orca_job(tmp_path, executable=str(executable))

    assert result.success is True
    telemetry = [
        json.loads(line)
        for line in (tmp_path / "matrix_qm_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [item["phase"] for item in telemetry] == ["queued", "completed"]
    assert all(item["schema"] == "matrix.keymaker.qm_telemetry.v1" for item in telemetry)
    assert all(set(item) >= {"program", "phase", "detail", "emitted_at_utc"} for item in telemetry)
    assert all("energy" not in item and "gradient" not in item for item in telemetry)


def test_mrcc_and_cfour_launchers_use_shared_external_qm_runner(tmp_path, monkeypatch):
    mrcc_dir = tmp_path / "mrcc"
    mrcc_dir.mkdir()
    (mrcc_dir / "MINP").write_text("calc=HF\n", encoding="utf-8")
    mrcc_exe = _fake_noarg_executable(
        tmp_path / "fake_mrcc.sh",
        "printf 'Normal termination\\n'\n",
    )
    _install_parent_authorization(monkeypatch, tmp_path, mrcc_dir / "MINP")

    mrcc_result = run_mrcc_job(mrcc_dir, executable=str(mrcc_exe))
    mrcc_status = mrcc_job_status(mrcc_dir)

    cfour_dir = tmp_path / "cfour"
    cfour_dir.mkdir()
    (cfour_dir / "ZMAT").write_text("H\n\n*CFOUR(CALC=HF)\n", encoding="utf-8")
    cfour_exe = _fake_noarg_executable(
        tmp_path / "fake_cfour.sh",
        "printf 'CFOUR ending normally\\n'\n",
    )
    _install_parent_authorization(monkeypatch, tmp_path, cfour_dir / "ZMAT")

    cfour_result = run_cfour_job(cfour_dir, executable=str(cfour_exe))
    cfour_status = cfour_job_status(cfour_dir)

    assert mrcc_result.success is True
    assert mrcc_result.output_path == mrcc_dir / "MINP.out"
    assert mrcc_status.status == "completed"
    assert cfour_result.success is True
    assert cfour_result.output_path == cfour_dir / "ZMAT.out"
    assert cfour_status.status == "completed"


def test_cfour_launcher_enforces_one_non_nested_thread_budget(tmp_path, monkeypatch):
    cfour_dir = tmp_path / "cfour_threads"
    cfour_dir.mkdir()
    input_path = cfour_dir / "ZMAT"
    input_path.write_text("H\n\n*CFOUR(CALC=HF)\n", encoding="utf-8")
    cfour_exe = _fake_noarg_executable(
        tmp_path / "fake_cfour_threads.sh",
        "env > cfour.env\nprintf 'CFOUR ending normally\\n'\n",
    )
    resources = CalculationResources(
        process_count=2,
        threads_per_process=3,
        memory_per_job_gb=1.0,
    )
    _install_parent_authorization(
        monkeypatch,
        tmp_path,
        input_path,
        resources=resources,
    )
    monkeypatch.setenv("OMP_NUM_THREADS", "99")
    monkeypatch.setenv("MKL_NUM_THREADS", "99")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "99")

    result = run_cfour_job(
        cfour_dir,
        executable=str(cfour_exe),
    )

    assert result.success is True
    environment = dict(
        line.split("=", 1)
        for line in (cfour_dir / "cfour.env").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert environment["CFOUR_NUM_CORES"] == "1"
    assert environment["OMP_NUM_THREADS"] == "6"
    assert environment["OMP_THREAD_LIMIT"] == "6"
    assert environment["OMP_DYNAMIC"] == "FALSE"
    assert environment["OMP_MAX_ACTIVE_LEVELS"] == "1"
    assert environment["OMP_NESTED"] == "FALSE"
    assert environment["MKL_NUM_THREADS"] == "6"
    assert environment["MKL_DYNAMIC"] == "FALSE"
    assert environment["OPENBLAS_NUM_THREADS"] == "1"
    assert environment["BLIS_NUM_THREADS"] == "1"
    assert environment["VECLIB_MAXIMUM_THREADS"] == "1"
    assert environment["NUMEXPR_NUM_THREADS"] == "1"
    assert environment["GOTO_NUM_THREADS"] == "1"


def test_molpro_and_orca_cli_run_commands(tmp_path, capsys):
    molpro_dir = tmp_path / "molpro"
    molpro_dir.mkdir()
    (molpro_dir / "molpro.com").write_text("***,h\ngeometry={H}\n", encoding="utf-8")
    molpro_exe = _fake_executable(
        tmp_path / "fake_molpro.sh",
        "printf 'Molpro calculation terminated\\n'\n",
    )

    assert _run_authorized_cli(
        ["molpro", "run", str(molpro_dir), "--executable", str(molpro_exe)], capsys
    ) == 0
    molpro_output = capsys.readouterr().out
    assert "program: Molpro" in molpro_output
    assert "success: 1" in molpro_output

    orca_dir = tmp_path / "orca"
    orca_dir.mkdir()
    (orca_dir / "orca.inp").write_text("! SP\n* xyz 0 1\nH 0 0 0\n*\n", encoding="utf-8")
    orca_exe = _fake_executable(
        tmp_path / "fake_orca.sh",
        "printf 'ORCA TERMINATED NORMALLY\\n'\n",
    )

    assert _run_authorized_cli(
        ["orca", "run", str(orca_dir), "--executable", str(orca_exe)], capsys
    ) == 0
    orca_output = capsys.readouterr().out
    assert "program: ORCA" in orca_output
    assert "success: 1" in orca_output


def test_mrcc_and_cfour_cli_run_commands(tmp_path, capsys):
    mrcc_dir = tmp_path / "mrcc_cli"
    mrcc_dir.mkdir()
    (mrcc_dir / "MINP").write_text("calc=HF\n", encoding="utf-8")
    mrcc_exe = _fake_noarg_executable(
        tmp_path / "fake_mrcc_cli.sh",
        "printf 'Normal termination\\n'\n",
    )

    assert _run_authorized_cli(
        ["mrcc", "run", str(mrcc_dir), "--executable", str(mrcc_exe)], capsys
    ) == 0
    mrcc_output = capsys.readouterr().out
    assert "program: MRCC" in mrcc_output
    assert "success: 1" in mrcc_output

    cfour_dir = tmp_path / "cfour_cli"
    cfour_dir.mkdir()
    (cfour_dir / "ZMAT").write_text("H\n\n*CFOUR(CALC=HF)\n", encoding="utf-8")
    cfour_exe = _fake_noarg_executable(
        tmp_path / "fake_cfour_cli.sh",
        "printf 'CFOUR ending normally\\n'\n",
    )

    assert _run_authorized_cli(
        ["cfour", "run", str(cfour_dir), "--executable", str(cfour_exe)], capsys
    ) == 0
    cfour_output = capsys.readouterr().out
    assert "program: CFOUR" in cfour_output
    assert "success: 1" in cfour_output


def test_qm_jobs_controller_exposes_molpro_and_orca_launchers(tmp_path):
    controller = OracleQMJobsController(tmp_path / "molecule.xyzin")

    molpro_run = controller.molpro_run_command(
        tmp_path / "molpro",
        executable="molpro",
        input_path="input.com",
        background=True,
    )
    orca_status = controller.orca_status_command(tmp_path / "orca", output_path="orca.out")

    prefix = matrix_command()
    assert molpro_run.argv[: len(prefix) + 1] == (*prefix, "molpro")
    assert "run" in molpro_run.argv
    assert "--background" in molpro_run.argv
    assert orca_status.argv[: len(prefix) + 1] == (*prefix, "orca")
    assert "status" in orca_status.argv
    assert "--output" in orca_status.argv


def test_remote_metadata_parser_uses_native_output_when_present():
    metadata = RemoteQMMetadata.from_text(
        "job=job1\n"
        "engine=molpro\n"
        "pid=123\n"
        "workdir=/example/compute-workspace/matrix/jobs/job1\n"
        "log=/example/compute-workspace/matrix/logs/job1.log\n"
        "native_output=/example/compute-workspace/matrix/jobs/job1/molecule.out\n"
        "input=/example/compute-workspace/matrix/jobs/job1/molecule.com\n"
    )

    assert metadata.job == "job1"
    assert metadata.engine == "molpro"
    assert metadata.native_output.endswith("molecule.out")


def test_remote_submit_uses_ssh_scp_and_parses_submit_output(tmp_path):
    source = tmp_path / "input.gjf"
    source.write_text("#p hf/sto-3g sp\n", encoding="utf-8")
    runner = _FakeRemoteRunner(tmp_path)
    resources, authorization = _remote_authorization(
        source,
        engine="gdv32",
        host="researcher@oracle.example.invalid",
        extra_args=("--flag",),
    )

    result = remote_qm_submit(
        source,
        engine="gdv32",
        host="researcher@oracle.example.invalid",
        extra_args=("--flag",),
        runner=runner,
        resources=resources,
        launch_authorization=authorization,
    )

    assert result.job == "job-gdv32"
    assert result.remote_input == "~/matrix/inputs/input.gjf"
    assert any("matrix-submit" in " ".join(call) for call in runner.calls)
    assert any(call[0] == "scp" for call in runner.calls)
    submit_call = next(call for call in runner.calls if "matrix-submit" in call[-1])
    assert "env MATRIX_QM_NPROC=1 MATRIX_QM_MEM=1GB" in submit_call[-1]


def test_remote_launch_plan_carries_exact_authorized_resources(tmp_path):
    source = tmp_path / "input.gjf"
    source.write_text("#p hf/sto-3g sp\n", encoding="utf-8")
    resources = CalculationResources(
        process_count=2,
        threads_per_process=4,
        memory_per_job_gb=32.5,
    )

    plan = prepare_remote_qm_launch_plan(
        source,
        engine="gdv32",
        host="researcher@oracle.example.invalid",
        resources=resources,
    )

    assert plan.command[:3] == (
        "env",
        "MATRIX_QM_NPROC=8",
        "MATRIX_QM_MEM=32.5GB",
    )
    assert plan.resources == resources


def test_oracle_launcher_enforces_authorized_gaussian_resources(tmp_path):
    home = tmp_path / "home"
    remote_root = tmp_path / "remote"
    home.mkdir()
    (home / ".matrix_env.sh").write_text(
        f"export MATRIX_REMOTE_ROOT={remote_root}\n"
        "export MATRIX_GDV_EXE=/usr/bin/true\n",
        encoding="utf-8",
    )
    source = tmp_path / "input.gjf"
    source.write_text(
        "%NProcShared=64\n"
        "%Mem=256GB\n"
        "%Chk=keep.chk\n"
        "#p hf/sto-3g sp\n\n"
        "resource test\n\n0 1\nH 0 0 0\n\n",
        encoding="utf-8",
    )
    environment = {
        **os.environ,
        "HOME": str(home),
        "MATRIX_QM_NPROC": "8",
        "MATRIX_QM_MEM": "32GB",
        "MATRIX_VALIDATOR_PYTHON": sys.executable,
    }

    subprocess.run(
        [str(ROOT / "scripts" / "remote" / "oracle" / "matrix-submit"), "gdv32", str(source)],
        check=True,
        text=True,
        capture_output=True,
        env=environment,
    )

    submitted = next((remote_root / "jobs").glob("*/input.gjf")).read_text(
        encoding="utf-8"
    )
    assert submitted.count("%NProcShared=") == 1
    assert submitted.count("%Mem=") == 1
    assert submitted.startswith("%NProcShared=8\n%Mem=32GB\n")
    assert "%Chk=keep.chk" in submitted


def test_remote_submit_fails_before_ssh_without_specific_authorization(tmp_path):
    source = tmp_path / "input.gjf"
    source.write_text("#p hf/sto-3g sp\n", encoding="utf-8")
    runner = _FakeRemoteRunner(tmp_path)

    with pytest.raises(CalculationLaunchError, match="authorization"):
        remote_qm_submit(
            source,
            engine="gdv32",
            host="researcher@oracle.example.invalid",
            runner=runner,
            resources=_resources(),
        )

    assert runner.calls == []


def test_remote_single_job_status_and_normal_completion_markers(tmp_path):
    def runner(argv, *, text, capture_output, check):
        del text, capture_output, check
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout=(
                "RUNNING      pid=42       job=job-g16 log=/remote/job-g16.log\n"
                "FINISHED     pid=43       job=job-orca log=/remote/job-orca.log\n"
            ),
            stderr="",
        )

    status = remote_qm_job_status("job-orca", host="oracle", runner=runner)
    gaussian = tmp_path / "g16.log"
    orca = tmp_path / "orca.out"
    xtb = tmp_path / "xtb.out"
    pyscf = tmp_path / "pyscf.out"
    gaussian.write_text("Normal termination of Gaussian 16\n", encoding="utf-8")
    orca.write_text("ORCA TERMINATED NORMALLY\n", encoding="utf-8")
    xtb.write_text("normal termination of xtb\n", encoding="utf-8")
    pyscf.write_text("MATRIX PYSCF TERMINATED NORMALLY\n", encoding="utf-8")

    assert status.state == "FINISHED"
    assert status.pid == "43"
    assert status.canonical_state == "completed"
    assert status.terminal is True
    assert remote_qm_output_completed_normally(gaussian, "g16")
    assert remote_qm_output_completed_normally(orca, "orca")
    assert remote_qm_output_completed_normally(xtb, "xtb")
    assert remote_qm_output_completed_normally(pyscf, "pyscf")


def test_remote_fetch_writes_output_metadata_and_manifest(tmp_path):
    runner = _FakeRemoteRunner(tmp_path)

    result = remote_qm_fetch(
        "job-molpro",
        host="researcher@oracle.example.invalid",
        destination=tmp_path / "fetched",
        promote="none",
        runner=runner,
    )

    assert result.output_path.read_text(encoding="utf-8") == "Molpro calculation terminated\n"
    assert result.metadata_path.exists()
    assert result.manifest_path.exists()
    assert "matrix.remote_qm.fetch.v2" in result.manifest_path.read_text(encoding="utf-8")


def test_remote_fetch_promotes_checksummed_xtb_hessian_bundle(tmp_path):
    from matrix_qm import read_cartesian_hessian_section

    runner = _FakeRemoteRunner(tmp_path)
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nremote xTB\nH 0.0 0.0 0.0\n", encoding="utf-8")

    result = remote_qm_fetch(
        "job-xtb",
        host="researcher@oracle.example.invalid",
        destination=tmp_path / "fetched",
        promote="xtb-hessian",
        xyzin=xyzin,
        runner=runner,
    )
    section = read_cartesian_hessian_section(xyzin)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))

    assert result.promotion is not None
    assert result.promotion.status == "promoted"
    assert set(result.artifacts) == {"xtb_geometry", "xtb_hessian", "xtb_spectrum"}
    assert section.cartesian_hessian.tolist() == [
        [1.0, 0.1, 0.2],
        [0.1, 2.0, 0.3],
        [0.2, 0.3, 3.0],
    ]
    assert section.harmonic_frequencies_cm == ()
    assert section.provenance["PROGRAM_VERSION"] == "6.7.1"
    assert section.provenance["METHOD"] == "GFN2-xTB"
    assert section.provenance["EXPECTED_MODE_COUNT"] == "0"
    assert set(manifest["sha256"]) == {
        "metadata",
        "native_output",
        "xtb_geometry",
        "xtb_hessian",
        "xtb_spectrum",
    }


def test_remote_pyscf_hessian_promotion(tmp_path):
    from matrix_engines.remote_qm import promote_remote_qm_output
    from matrix_qm import read_cartesian_hessian_section

    payload = {
        "schema": "matrix.pyscf.hessian_result.v1",
        "pyscf_version": "2.13.1",
        "atoms": ["H", "H"],
        "coordinates_angstrom": [[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]],
        "charge": 0,
        "multiplicity": 1,
        "method": "HF",
        "basis": "sto-3g",
        "energy_hartree": -1.1,
        "gradient_hartree_per_bohr": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "hessian_hartree_per_bohr2": [
            [1.0 if row == column else 0.0 for column in range(6)] for row in range(6)
        ],
        "harmonic_frequencies_cm": [4400.0],
        "converged": True,
    }
    output = tmp_path / "pyscf.out"
    output.write_text(
        "MATRIX_PYSCF_RESULT " + json.dumps(payload) + "\nMATRIX PYSCF TERMINATED NORMALLY\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("2\nH2\nH 0 0 -0.37\nH 0 0 0.37\n", encoding="utf-8")
    metadata = RemoteQMMetadata(job="job-pyscf", engine="pyscf")

    promotion = promote_remote_qm_output(
        output,
        metadata,
        promote="pyscf-hessian",
        xyzin=xyzin,
    )

    section = read_cartesian_hessian_section(xyzin)
    assert promotion.status == "promoted"
    assert section.harmonic_frequencies_cm == (4400.0,)
    assert section.provenance["PROGRAM"] == "PySCF"
    assert section.provenance["EXPECTED_MODE_COUNT"] == "1"


def test_remote_fetch_can_promote_orca_output(tmp_path):
    runner = _FakeRemoteRunner(tmp_path)
    xyzin = tmp_path / "molecule.xyzin"

    result = remote_qm_fetch(
        "job-orca",
        host="researcher@oracle.example.invalid",
        destination=tmp_path / "fetched",
        promote="auto",
        xyzin=xyzin,
        runner=runner,
    )
    basic = read_basic_section(xyzin)
    lines = read_sectioned_lines(xyzin)

    assert result.engine == "orca"
    assert result.promotion is not None
    assert result.promotion.mode == "orca"
    assert result.promotion.status == "promoted"
    assert basic.charge == 0
    assert section_content(lines, "SOURCE")[2] == "FORMAT orca_output"


def test_qm_jobs_controller_exposes_remote_qm_commands(tmp_path):
    controller = OracleQMJobsController(tmp_path / "molecule.xyzin")

    submit = controller.remote_submit_command(tmp_path / "job.gjf", engine="gdv32")
    status = controller.remote_status_command(host="researcher@oracle.example.invalid")
    fetch = controller.remote_fetch_command("job-gdv32", promote="gaussian-log-hessian")

    prefix = matrix_command()
    assert submit.argv[: len(prefix) + 2] == (*prefix, "qm", "remote-submit")
    assert "--engine" in submit.argv
    assert status.argv[: len(prefix) + 2] == (*prefix, "qm", "remote-status")
    assert fetch.argv[: len(prefix) + 2] == (*prefix, "qm", "remote-fetch")
    assert "--xyzin" in fetch.argv


def test_qm_jobs_controller_exposes_orca_promote(tmp_path):
    controller = OracleQMJobsController(tmp_path / "molecule.xyzin")

    summary = controller.orca_summary_command(tmp_path / "orca.out")
    promote = controller.orca_promote_command(tmp_path / "orca.out")
    fetch = controller.remote_fetch_command("job-orca", promote="orca")

    prefix = matrix_command()
    assert summary.argv[: len(prefix) + 1] == (*prefix, "orca")
    assert "summary" in summary.argv
    assert promote.argv[: len(prefix) + 1] == (*prefix, "orca")
    assert "promote" in promote.argv
    assert "CARTESIAN_HESSIAN" in promote.produced_sections
    assert "--promote" in fetch.argv
    assert "orca" in fetch.argv


def _fake_executable(path: Path, body: str) -> Path:
    path.write_text(
        "#!/bin/sh\n"
        'test -f "$1" || exit 9\n'
        f"{body}"
        "exit 0\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _fake_noarg_executable(path: Path, body: str) -> Path:
    path.write_text(
        "#!/bin/sh\n"
        f"{body}"
        "exit 0\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


class _FakeRemoteRunner:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.calls: list[list[str]] = []

    def __call__(
        self,
        argv,
        *,
        text: bool,
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del text, capture_output, check
        args = [str(item) for item in argv]
        self.calls.append(args)
        if args[0] == "ssh" and "matrix-submit" in args[-1]:
            engine = next(
                (
                    item
                    for item in (
                        "gdv32", "g16", "molpro", "orca", "mrcc", "cfour", "xtb", "pyscf", "et"
                    )
                    if f" {item} " in args[-1]
                ),
                "gdv32",
            )
            suffix = ".log" if engine in {"gdv32", "g16"} else ".out"
            return subprocess.CompletedProcess(
                args,
                0,
                stdout=(
                    f"Submitted job-{engine}\n"
                    "PID: 123\n"
                    f"Workdir: /example/compute-workspace/matrix/jobs/job-{engine}\n"
                    f"Log: /example/compute-workspace/matrix/logs/job-{engine}.log\n"
                    f"Native output: /example/compute-workspace/matrix/jobs/job-{engine}/input{suffix}\n"
                ),
                stderr="",
            )
        if args[0] == "ssh" and "metadata.txt" in args[-1]:
            if "job-orca" in args[-1]:
                return subprocess.CompletedProcess(
                    args,
                    0,
                    stdout=(
                        "job=job-orca\n"
                        "engine=orca\n"
                        "pid=123\n"
                        "workdir=/example/compute-workspace/matrix/jobs/job-orca\n"
                        "log=/example/compute-workspace/matrix/logs/job-orca.log\n"
                        "native_output=/example/compute-workspace/matrix/jobs/job-orca/orca.out\n"
                        "input=/example/compute-workspace/matrix/jobs/job-orca/orca.inp\n"
                    ),
                    stderr="",
                )
            if "job-xtb" in args[-1]:
                return subprocess.CompletedProcess(
                    args,
                    0,
                    stdout=(
                        "job=job-xtb\n"
                        "engine=xtb\n"
                        "pid=123\n"
                        "workdir=/example/compute-workspace/matrix/jobs/job-xtb\n"
                        "log=/example/compute-workspace/matrix/logs/job-xtb.log\n"
                        "native_output=/example/compute-workspace/matrix/jobs/job-xtb/input.out\n"
                        "input=/example/compute-workspace/matrix/jobs/job-xtb/input.xyz\n"
                    ),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                args,
                0,
                stdout=(
                    "job=job-molpro\n"
                    "engine=molpro\n"
                    "pid=123\n"
                    "workdir=/example/compute-workspace/matrix/jobs/job-molpro\n"
                    "log=/example/compute-workspace/matrix/logs/job-molpro.log\n"
                    "native_output=/example/compute-workspace/matrix/jobs/job-molpro/molecule.out\n"
                    "input=/example/compute-workspace/matrix/jobs/job-molpro/molecule.com\n"
                ),
                stderr="",
            )
        if args[0] == "ssh":
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "scp" and args[1].endswith("molecule.out"):
            Path(args[2]).write_text("Molpro calculation terminated\n", encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "scp" and args[1].endswith("orca.out"):
            Path(args[2]).write_text(
                "\n".join(
                    [
                        "Program ORCA",
                        "* xyz 0 1",
                        "Total Charge           Charge    ....    0",
                        "Multiplicity           Mult      ....    1",
                        "FINAL SINGLE POINT ENERGY     -1.000000000000",
                        "CARTESIAN COORDINATES (ANGSTROEM)",
                        "---------------------------------",
                        "H       0.00000000     0.00000000     0.00000000",
                        "H       0.00000000     0.00000000     0.74000000",
                        "",
                        "****ORCA TERMINATED NORMALLY****",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "scp" and args[1].endswith("job-xtb/input.out"):
            Path(args[2]).write_text(
                "* xtb version 6.7.1\n"
                "Hamiltonian GFN2-xTB\n"
                "| TOTAL ENERGY -0.5 Eh |\nnormal termination of xtb\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "scp" and args[1].endswith("job-xtb/hessian"):
            Path(args[2]).write_text(
                "$hessian\n1.0 0.1 0.2\n0.1 2.0 0.3\n0.2 0.3 3.0\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "scp" and args[1].endswith("job-xtb/vibspectrum"):
            Path(args[2]).write_text(
                "$vibrational spectrum\n1 -0.00 0.0 -\n$end\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "scp" and args[1].endswith("job-xtb/input.xyz"):
            Path(args[2]).write_text("1\nremote xTB\nH 0.0 0.0 0.0\n", encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "scp":
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="unexpected command")
