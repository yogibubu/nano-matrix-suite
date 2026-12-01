"""Shared subprocess primitives for MATRIX command families."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Mapping, Sequence, TextIO


def run_command(
    command: Sequence[str | os.PathLike[str]],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one external command with MATRIX's stable text-output policy."""

    return subprocess.run(
        [os.fspath(item) for item in command],
        cwd=Path(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=timeout,
    )


def spawn_background(
    command: Sequence[str | os.PathLike[str]],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    stdout: int | TextIO | None = None,
) -> subprocess.Popen[bytes]:
    """Start a detached-compatible command without changing its argv contract."""

    return subprocess.Popen(
        [os.fspath(item) for item in command],
        cwd=Path(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


__all__ = ["run_command", "spawn_background"]
