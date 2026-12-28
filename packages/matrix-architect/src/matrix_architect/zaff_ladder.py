"""End-to-end, machine-readable certification summary for a ZAFF ladder."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from matrix_core.keymaker_protocol import validate_zaff_promotion_chain


ZAFF_LADDER_REPORT_SCHEMA = "matrix.architect.zaff_ladder_report.v1"
_LEVELS = ("ZAFF0", "ZAFF1", "ZAFF2", "ZAFF3", "ZAFF4")


@dataclass(frozen=True)
class ZaffLadderReport:
    molecule_id: str
    levels: tuple[Mapping[str, Any], ...]
    promotion_certifications: tuple[Mapping[str, Any], ...]
    provenance: Mapping[str, Any] | None = None
    schema: str = ZAFF_LADDER_REPORT_SCHEMA

    def __post_init__(self) -> None:
        observed = tuple(str(item.get("level", "")) for item in self.levels)
        if observed != _LEVELS[: len(observed)] or not observed:
            raise ValueError("ZAFF ladder levels must be a non-empty ZAFF0-prefix")
        validate_zaff_promotion_chain(observed[-1], self.promotion_certifications)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "molecule_id": self.molecule_id,
            "provenance": dict(self.provenance or {}),
            "levels": [dict(item) for item in self.levels],
            "promotion_certifications": [
                dict(item) for item in self.promotion_certifications
            ],
        }


def load_zaff_ladder_report(path: str | Path) -> ZaffLadderReport:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != ZAFF_LADDER_REPORT_SCHEMA:
        raise ValueError("unsupported ZAFF ladder report schema")
    return ZaffLadderReport(
        molecule_id=str(payload["molecule_id"]),
        levels=tuple(payload["levels"]),
        promotion_certifications=tuple(payload["promotion_certifications"]),
        provenance=dict(payload.get("provenance", {})),
    )


__all__ = [
    "ZAFF_LADDER_REPORT_SCHEMA",
    "ZaffLadderReport",
    "load_zaff_ladder_report",
]
