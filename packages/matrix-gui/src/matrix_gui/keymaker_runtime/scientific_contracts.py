"""Owner-facing scientific contracts consumed by KEYMAKER orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence


class GeometryEngine(Protocol):
    def configure_keymaker_simulation(
        self, *, request: Mapping[str, Any], boundary: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    def evaluate_batch(
        self,
        points: Any,
        *,
        request: Mapping[str, Any],
        active_variables: Sequence[Mapping[str, Any]],
    ) -> Sequence[Mapping[str, Any]]: ...


class QMScanOwner(Protocol):
    def run(self, request: Path | str) -> Path: ...


def owner_contract(owner: str) -> str:
    normalized = str(owner).strip().upper()
    if normalized == "LINK":
        return "matrix.link.qm-scan.v1"
    if normalized == "ZAFF":
        return "matrix.zaff.energy-gradient.v1"
    raise ValueError(f"unsupported scientific contract owner: {owner}")


__all__ = ["GeometryEngine", "QMScanOwner", "owner_contract"]
