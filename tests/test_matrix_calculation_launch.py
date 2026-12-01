from __future__ import annotations

import pytest

from matrix_core import (
    CALCULATION_AUTHORIZATION_BUNDLE_ENV,
    CalculationLaunchError,
    CalculationResources,
    authorize_calculation_launch,
    authorized_parent_plan_from_environment,
    build_calculation_launch_plan,
    calculation_launch_plan_lines,
    estimate_concurrent_jobs,
    read_calculation_authorization_bundle,
    require_calculation_launch_authorization,
    require_calculation_launch_or_parent_authorization,
    write_calculation_authorization_bundle,
    write_delegated_calculation_authorization_bundle,
)


def test_concurrent_job_estimate_uses_tightest_resource_bound():
    estimate = estimate_concurrent_jobs(
        independent_calculations=14,
        threads_per_calculation=4,
        memory_per_calculation_gb=12.0,
        assigned_threads=32,
        assigned_memory_gb=48.0,
        assigned_job_limit=6,
    )

    assert estimate.workers == 4
    assert estimate.cpu_cap == 8
    assert estimate.memory_cap == 4
    assert estimate.job_cap == 6
    assert estimate.limiting_factors == ("memory",)


def test_concurrent_job_estimate_honors_manual_ceiling_and_available_work():
    manually_limited = estimate_concurrent_jobs(
        independent_calculations=10,
        threads_per_calculation=2,
        memory_per_calculation_gb=4.0,
        assigned_threads=32,
        assigned_memory_gb=128.0,
        assigned_job_limit=16,
        requested_cap=3,
    )
    work_limited = estimate_concurrent_jobs(
        independent_calculations=2,
        threads_per_calculation=2,
        memory_per_calculation_gb=4.0,
        assigned_threads=32,
        assigned_memory_gb=128.0,
        assigned_job_limit=16,
    )

    assert manually_limited.workers == 3
    assert manually_limited.limiting_factors == ("requested_cap",)
    assert work_limited.workers == 2
    assert work_limited.limiting_factors == ("independent_calculations",)


def test_concurrent_job_estimate_rejects_an_energy_job_larger_than_assignment():
    with pytest.raises(ValueError, match="CPU threads"):
        estimate_concurrent_jobs(
            independent_calculations=3,
            threads_per_calculation=9,
            memory_per_calculation_gb=1.0,
            assigned_threads=8,
            assigned_memory_gb=16.0,
            assigned_job_limit=4,
        )


def _plan(tmp_path, *, command=("qm", "input.inp"), memory=8.0):
    input_path = tmp_path / "input.inp"
    if not input_path.exists():
        input_path.write_text("method basis\n", encoding="utf-8")
    return build_calculation_launch_plan(
        backend="test-qm",
        host="TEST-HOST",
        workdir=tmp_path,
        input_path=input_path,
        command=command,
        resources=CalculationResources(
            process_count=2,
            threads_per_process=4,
            memory_per_job_gb=memory,
            concurrent_jobs=3,
        ),
    )


def test_calculation_launch_plan_displays_complete_resource_envelope(tmp_path):
    plan = _plan(tmp_path)

    assert plan.resources.threads_per_job == 8
    assert plan.resources.maximum_processes == 6
    assert plan.resources.maximum_threads == 24
    assert plan.resources.maximum_memory_gb == 24.0
    lines = calculation_launch_plan_lines(plan)
    assert lines[:6] == (
        "Backend: test-qm",
        "Host: TEST-HOST",
        f"Work directory: {tmp_path.resolve()}",
        f"Input: {(tmp_path / 'input.inp').resolve()}",
        f"Input SHA-256: {plan.input_sha256}",
        "Command: qm input.inp",
    )
    assert lines[6:] == (
        "Processes per job: 2",
        "Threads per process: 4",
        "Threads per job: 8",
        "Concurrent jobs: 3",
        "Maximum processes: 6",
        "Maximum CPU threads: 24",
        "Maximum memory per job: 8 GB",
        "Maximum aggregate memory: 24 GB",
        f"Launch plan SHA-256: {plan.sha256}",
    )


def test_calculation_launch_authorization_is_required_and_plan_bound(tmp_path):
    plan = _plan(tmp_path)

    with pytest.raises(CalculationLaunchError, match="specific user authorization"):
        require_calculation_launch_authorization(plan, None)
    with pytest.raises(CalculationLaunchError, match="exact displayed"):
        authorize_calculation_launch(plan, approved_plan_sha256="0" * 64)

    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
        approved_at_utc="2026-08-19T12:00:00+00:00",
    )
    require_calculation_launch_authorization(plan, authorization)

    changed_command = _plan(tmp_path, command=("qm", "--different", "input.inp"))
    with pytest.raises(CalculationLaunchError, match="exact launch plan"):
        require_calculation_launch_authorization(changed_command, authorization)


def test_calculation_launch_authorization_becomes_stale_if_input_changes(tmp_path):
    plan = _plan(tmp_path)
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
    )
    (tmp_path / "input.inp").write_text("changed method\n", encoding="utf-8")

    with pytest.raises(CalculationLaunchError, match="input changed"):
        require_calculation_launch_authorization(plan, authorization)


def test_authorized_parent_bundle_allows_only_resource_bounded_descendants(tmp_path):
    parent = _plan(tmp_path)
    authorization = authorize_calculation_launch(
        parent,
        approved_plan_sha256=parent.sha256,
    )
    bundle = write_calculation_authorization_bundle(
        tmp_path / "authorization.json",
        parent,
        authorization,
    )
    loaded_plan, loaded_authorization = read_calculation_authorization_bundle(bundle)
    assert loaded_plan.sha256 == parent.sha256
    assert loaded_authorization.plan_sha256 == parent.sha256

    child_input = tmp_path / "child.inp"
    child_input.write_text("child\n", encoding="utf-8")
    child = build_calculation_launch_plan(
        backend="child-qm",
        host=parent.host,
        input_path=child_input,
        command=("child-qm", str(child_input)),
        resources=CalculationResources(
            process_count=1,
            threads_per_process=2,
            memory_per_job_gb=2.0,
        ),
    )
    environment = {CALCULATION_AUTHORIZATION_BUNDLE_ENV: str(bundle)}
    require_calculation_launch_or_parent_authorization(
        child,
        None,
        environment=environment,
    )

    oversized = build_calculation_launch_plan(
        backend="child-qm",
        host=parent.host,
        input_path=child_input,
        command=("child-qm", str(child_input)),
        resources=CalculationResources(
            process_count=1,
            threads_per_process=25,
            memory_per_job_gb=2.0,
        ),
    )
    with pytest.raises(CalculationLaunchError, match="CPU-thread limit"):
        require_calculation_launch_or_parent_authorization(
            oversized,
            None,
            environment=environment,
        )


def test_delegated_bundle_accepts_only_identical_input_on_authorized_host(tmp_path):
    parent = _plan(tmp_path)
    authorization = authorize_calculation_launch(
        parent,
        approved_plan_sha256=parent.sha256,
    )
    bundle = write_calculation_authorization_bundle(
        tmp_path / "authorization.json",
        parent,
        authorization,
    )
    remote_input = tmp_path / "remote" / "input.inp"
    remote_input.parent.mkdir()
    remote_input.write_bytes((tmp_path / "input.inp").read_bytes())
    delegated = write_delegated_calculation_authorization_bundle(
        tmp_path / "delegated.json",
        bundle,
        delegated_host=parent.host,
        delegated_input_path=remote_input,
    )

    loaded = authorized_parent_plan_from_environment(
        {CALCULATION_AUTHORIZATION_BUNDLE_ENV: str(delegated)}
    )
    assert loaded is not None
    assert loaded.host == parent.host
    assert loaded.input_path == str(remote_input.resolve())
    assert loaded.resources == parent.resources

    remote_input.write_text("changed remotely\n", encoding="utf-8")
    with pytest.raises(CalculationLaunchError, match="missing or differs"):
        authorized_parent_plan_from_environment(
            {CALCULATION_AUTHORIZATION_BUNDLE_ENV: str(delegated)}
        )


def test_delegated_bundle_rejects_host_change(tmp_path):
    parent = _plan(tmp_path)
    authorization = authorize_calculation_launch(
        parent,
        approved_plan_sha256=parent.sha256,
    )
    bundle = write_calculation_authorization_bundle(
        tmp_path / "authorization.json",
        parent,
        authorization,
    )

    with pytest.raises(CalculationLaunchError, match="host differs"):
        write_delegated_calculation_authorization_bundle(
            tmp_path / "delegated.json",
            bundle,
            delegated_host="OTHER-HOST",
            delegated_input_path="/remote/input.inp",
        )


@pytest.mark.parametrize(
    "resources",
    (
        dict(process_count=0, threads_per_process=1, memory_per_job_gb=1.0),
        dict(process_count=1, threads_per_process=0, memory_per_job_gb=1.0),
        dict(process_count=1, threads_per_process=1, memory_per_job_gb=0.0),
        dict(
            process_count=1,
            threads_per_process=1,
            memory_per_job_gb=1.0,
            concurrent_jobs=0,
        ),
    ),
)
def test_calculation_resources_reject_invalid_limits(resources):
    with pytest.raises(ValueError):
        CalculationResources(**resources)
