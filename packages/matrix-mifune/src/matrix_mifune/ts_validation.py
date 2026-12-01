"""Validation of LINK transition-state optimization results."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class TransitionStateValidation:
    summary_path: Path
    converged: bool
    imaginary_frequencies_cm1: tuple[float, ...]
    first_order_saddle: bool
    irc_verified: bool
    status: str


def validate_transition_state_summary(
    summary_path: str | Path,
    *,
    imaginary_cutoff_cm1: float = -10.0,
) -> TransitionStateValidation:
    """Validate a LINK optimizer summary without accepting near-zero modes."""

    path = Path(summary_path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    frequencies = tuple(float(value) for value in payload.get("final_frequencies_cm-1", ()))
    imaginary = tuple(value for value in frequencies if value < float(imaginary_cutoff_cm1))
    convergence = payload.get("final_convergence", {})
    converged = bool(payload.get("converged", False))
    irc = bool(convergence.get("irc", False)) or bool(payload.get("irc_verification"))
    first_order = len(imaginary) == 1
    if not converged:
        status = "NOT_CONVERGED"
    elif not first_order:
        status = "NOT_FIRST_ORDER_SADDLE"
    elif not irc:
        status = "IRC_NOT_VERIFIED"
    else:
        status = "VALIDATED_TS"
    return TransitionStateValidation(path, converged, imaginary, first_order, irc, status)


__all__ = ["TransitionStateValidation", "validate_transition_state_summary"]
