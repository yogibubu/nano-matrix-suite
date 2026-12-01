"""Thin RAMA adapters to the existing SENTINEL and LINK protocols.

RAMA does not implement a second genetic algorithm or optimizer.  It only
assembles the frozen LINK--SENTINEL envelope and publishes LINK's already
certified transition-state result with RAMA provenance.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from matrix_link import OptimizerResult, write_transition_state_handoff
from matrix_sentinel import run_protocol_cycle

from .core import ReactionPathEnsemble


LINK_SENTINEL_REQUEST_SCHEMA = "matrix.link.sentinel.request.v1"
PROTOCOL_VERSION = "1.0"


def _contract_digest(contract: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        contract, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_sentinel_request(
    ensemble: ReactionPathEnsemble,
    points: Sequence[Mapping[str, Any]],
    *,
    cycle: int = 0,
    transaction_id: str | None = None,
    capabilities: Mapping[str, Any] | None = None,
    restart: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Wrap RAMA points in the existing LINK--SENTINEL request contract."""

    if cycle < 0:
        raise ValueError("SENTINEL cycle must be non-negative")
    normalized_points = [dict(point) for point in points]
    if not normalized_points:
        raise ValueError("RAMA must provide at least one SENTINEL point")
    contract = dict(ensemble.coordinate_contract)
    return {
        "schema": LINK_SENTINEL_REQUEST_SCHEMA,
        "protocol_version": PROTOCOL_VERSION,
        "sender": "LINK",
        "receiver": "SENTINEL",
        "run_id": ensemble.run_id,
        "transaction_id": transaction_id or f"{ensemble.run_id}:{cycle:04d}",
        "cycle": int(cycle),
        "coordinate_contract_sha256": _contract_digest(contract),
        "coordinate_contract": contract,
        "restart": dict(restart or {"resumed": False, "attempt": 1}),
        "capabilities": dict(capabilities or {"batch": True, "partial_optimization": True}),
        "points": normalized_points,
    }


def run_sentinel_cycle(
    request_path: Path | str,
    response_path: Path | str,
    config_path: Path | str,
    *,
    state_dir: Path | str | None = None,
    calculator_id: str = "link-default",
) -> dict[str, object]:
    """Delegate one population/GA cycle to SENTINEL's canonical driver."""

    return run_protocol_cycle(
        request_path,
        response_path,
        config_path,
        state_dir=state_dir,
        calculator_id=calculator_id,
    )


def publish_link_transition_state(
    ensemble: ReactionPathEnsemble,
    path_id: str,
    result: OptimizerResult,
    *,
    output_path: Path | str,
    geometry_path: Path | str,
    transition_state_id: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Publish a LINK-certified TS and attach it to a RAMA path."""

    candidate = next((path for path in ensemble.paths if path.path_id == path_id), None)
    if candidate is None:
        raise KeyError(f"unknown RAMA path: {path_id}")
    handoff_provenance = {
        "rama_run_id": ensemble.run_id,
        "rama_path_id": candidate.path_id,
        "rama_schema": ensemble.schema,
        **dict(provenance or {}),
    }
    geometry = Path(geometry_path)
    if geometry.is_file():
        handoff_provenance["geometry_sha256"] = hashlib.sha256(geometry.read_bytes()).hexdigest()
    handoff_provenance["coordinate_contract_sha256"] = _contract_digest(ensemble.coordinate_contract)
    handoff_provenance["path_payload_sha256"] = hashlib.sha256(
        json.dumps(candidate.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return write_transition_state_handoff(
        output_path,
        result,
        transition_state_id=transition_state_id or f"{ensemble.run_id}:{path_id}:ts",
        reactant_id=candidate.start_id,
        product_id=candidate.end_id,
        geometry_path=geometry_path,
        provenance=handoff_provenance,
    )


__all__ = [
    "LINK_SENTINEL_REQUEST_SCHEMA",
    "build_sentinel_request",
    "publish_link_transition_state",
    "run_sentinel_cycle",
]
