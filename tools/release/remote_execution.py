"""Classified, retryable SSH execution for MATRIX release operations."""

from __future__ import annotations

import shlex
import subprocess
import time
from typing import Callable


class RemoteExecutionError(RuntimeError):
    """Base class for remote release failures."""


class RemoteInfrastructureError(RemoteExecutionError):
    """DNS, transport, timeout or SSH-session failure that may be retried."""


class RemoteCommandError(RemoteExecutionError):
    """A connected remote command failed and must not be retried implicitly."""


def ssh_command(host: str, script: str, *, connect_timeout: int = 10) -> tuple[str, ...]:
    return (
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        host,
        f"bash -lc {shlex.quote(script)}",
    )


def run_ssh(
    host: str,
    script: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    attempts: int = 3,
    connect_timeout: int = 10,
    command_timeout: int = 900,
    sleeper: Callable[[float], None] = time.sleep,
) -> subprocess.CompletedProcess[str]:
    """Run SSH, retrying infrastructure failures but never remote command failures."""

    if attempts < 1:
        raise ValueError("SSH attempts must be positive")
    command = ssh_command(host, script, connect_timeout=connect_timeout)
    last_detail = ""
    for attempt in range(1, attempts + 1):
        try:
            result = runner(
                command,
                text=True,
                capture_output=True,
                check=False,
                timeout=command_timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            last_detail = str(exc)
            infrastructure_failure = True
        else:
            if result.returncode == 0:
                return result
            last_detail = result.stderr.strip() or result.stdout.strip()
            infrastructure_failure = result.returncode == 255
            if not infrastructure_failure:
                raise RemoteCommandError(
                    f"remote command failed on {host}: {last_detail or result.returncode}"
                )
        if attempt < attempts:
            sleeper(min(2 ** (attempt - 1), 5))
            continue
        raise RemoteInfrastructureError(
            f"remote infrastructure unavailable on {host} after {attempts} attempts: "
            f"{last_detail or 'SSH transport failure'}"
        )
    raise AssertionError("unreachable")
