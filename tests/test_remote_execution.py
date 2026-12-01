from types import SimpleNamespace

import pytest

from tools.release.remote_execution import (
    RemoteCommandError,
    RemoteInfrastructureError,
    run_ssh,
)


def test_ssh_retries_infrastructure_failure_then_succeeds() -> None:
    results = iter(
        (
            SimpleNamespace(returncode=255, stdout="", stderr="DNS failure"),
            SimpleNamespace(returncode=0, stdout="ready", stderr=""),
        )
    )
    sleeps = []

    result = run_ssh(
        "host",
        "true",
        runner=lambda *args, **kwargs: next(results),
        sleeper=sleeps.append,
    )

    assert result.stdout == "ready"
    assert sleeps == [1]


def test_ssh_does_not_retry_remote_command_failure() -> None:
    calls = 0

    def runner(*args, **kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(returncode=2, stdout="", stderr="scientific failure")

    with pytest.raises(RemoteCommandError, match="scientific failure"):
        run_ssh("host", "false", runner=runner, sleeper=lambda _: None)
    assert calls == 1


def test_ssh_reports_exhausted_infrastructure_retries() -> None:
    result = SimpleNamespace(returncode=255, stdout="", stderr="unreachable")
    with pytest.raises(RemoteInfrastructureError, match="after 2 attempts"):
        run_ssh(
            "host",
            "true",
            runner=lambda *args, **kwargs: result,
            attempts=2,
            sleeper=lambda _: None,
        )
