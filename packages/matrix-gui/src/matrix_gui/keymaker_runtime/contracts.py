"""Presentation-neutral contracts between KEYMAKER and scientific owners."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class RuntimeRequest:
    path: Path
    owner: str
    sampler: str
    execution_target: Mapping[str, Any]


@dataclass(frozen=True)
class OwnerCommand:
    owner: str
    argv: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class RuntimeResult:
    request: Path
    owner: str
    status: str
    output: Path | None = None
    message: str = ""


__all__ = ["OwnerCommand", "RuntimeRequest", "RuntimeResult"]
