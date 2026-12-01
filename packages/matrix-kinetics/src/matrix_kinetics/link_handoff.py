"""Validated handoff from LINK transition-state searches to KINETICS."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
import json


LINK_TS_HANDOFF_SCHEMA = "matrix.link.transition_state_handoff.v1"


@dataclass(frozen=True)
class LinkTransitionStateHandoff:
    transition_state_id: str
    reactant_id: str
    product_id: str
    imaginary_frequency_cm1: float
    geometry_path: Path
    hessian_path: Path
    irc_path: Path
    provenance: Mapping[str, object] = field(default_factory=dict)
    schema: str = LINK_TS_HANDOFF_SCHEMA


def read_link_transition_state_handoff(
    path: Path | str,
) -> LinkTransitionStateHandoff:
    """Accept only a first-order saddle and IRC connectivity certified by LINK."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema") != LINK_TS_HANDOFF_SCHEMA:
        raise ValueError("KINETICS requires a versioned LINK transition-state handoff")
    validation = payload.get("validation", {})
    required = (
        "converged",
        "exact_hessian",
        "one_imaginary_frequency",
        "exact_mode_overlap",
        "irc_verified",
        "endpoints_distinct",
    )
    failed = [name for name in required if validation.get(name) is not True]
    if failed:
        raise ValueError("LINK transition-state validation failed: " + ", ".join(failed))
    frequency = float(payload["imaginary_frequency_cm-1"])
    if frequency >= 0.0:
        raise ValueError("LINK transition-state handoff requires a negative frequency")
    paths = {
        name: Path(str(payload[name])).expanduser()
        for name in ("geometry_path", "hessian_path", "irc_path")
    }
    for name, candidate in paths.items():
        if not candidate.is_absolute():
            candidate = (source.parent / candidate).resolve()
            paths[name] = candidate
        if not candidate.is_file():
            raise FileNotFoundError(f"LINK handoff {name} does not exist: {candidate}")
    return LinkTransitionStateHandoff(
        transition_state_id=str(payload["transition_state_id"]),
        reactant_id=str(payload["reactant_id"]),
        product_id=str(payload["product_id"]),
        imaginary_frequency_cm1=frequency,
        geometry_path=paths["geometry_path"],
        hessian_path=paths["hessian_path"],
        irc_path=paths["irc_path"],
        provenance=dict(payload.get("provenance", {})),
    )


__all__ = [
    "LINK_TS_HANDOFF_SCHEMA",
    "LinkTransitionStateHandoff",
    "read_link_transition_state_handoff",
]
