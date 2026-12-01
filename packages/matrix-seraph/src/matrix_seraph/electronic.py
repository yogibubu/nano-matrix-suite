"""Provider-neutral electronic-structure relaxation contract for SERAPH."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import subprocess
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
from matrix_core import MatrixEnvironment
from matrix_qm import recommend_qm_backend


SERAPH_LINK_BACKEND_SELECTION_SCHEMA = (
    "matrix.seraph.link_backend_selection.v1"
)
SERAPH_LEVEL_METHODS = {
    "l0": "B3LYP",
    "l1": "revDSD-PBEP86",
}


@dataclass(frozen=True)
class ElectronicRelaxationRequest:
    """Code-independent molecular optimization request."""

    provider: str
    level: str
    elements: tuple[str, ...]
    coordinates_angstrom: np.ndarray
    charge: int
    multiplicity: int
    fixed_indices: tuple[int, ...] = ()
    requested_properties: tuple[str, ...] = ("energy", "gradient", "coordinates")
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema: str = "matrix.seraph.electronic.request.v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "provider": self.provider,
            "level": self.level,
            "elements": list(self.elements),
            "coordinates_angstrom": np.asarray(
                self.coordinates_angstrom, dtype=float
            ).tolist(),
            "charge": int(self.charge),
            "multiplicity": int(self.multiplicity),
            "fixed_indices": list(self.fixed_indices),
            "requested_properties": list(self.requested_properties),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ElectronicRelaxationResult:
    """Normalized result returned by every SERAPH electronic backend."""

    coordinates_angstrom: np.ndarray
    energy_hartree: float | None = None
    provider_metadata: Mapping[str, Any] = field(default_factory=dict)
    schema: str = "matrix.seraph.electronic.result.v1"


class ElectronicBackend(Protocol):
    """Minimal adapter implemented by LINK, resident fields, or third parties."""

    def relax(
        self, request: ElectronicRelaxationRequest
    ) -> ElectronicRelaxationResult: ...


def resolve_link_backend_selection(
    environment: MatrixEnvironment,
    *,
    level: str,
    requested_backend: str = "auto",
    derivative: str = "gradient",
) -> dict[str, Any]:
    """Resolve SERAPH electronic work through Keymaker registry for LINK."""

    normalized_level = str(level).strip().casefold()
    if normalized_level not in SERAPH_LEVEL_METHODS:
        raise ValueError("SERAPH electronic level must be L0 or L1")
    method = SERAPH_LEVEL_METHODS[normalized_level]
    recommendation = recommend_qm_backend(
        environment,
        method=method,
        derivative=derivative,
        requested_backend=requested_backend,
        derivative_policy="prefer-analytic",
    )
    return {
        "schema": SERAPH_LINK_BACKEND_SELECTION_SCHEMA,
        "owner": "matrix-qm capability registry",
        "consumer": "LINK",
        "level": normalized_level.upper(),
        "method": method,
        "backend": recommendation.backend,
        "derivative": recommendation.derivative,
        "derivative_support": next(
            (
                item.derivative_support
                for item in recommendation.candidates
                if item.backend == recommendation.backend
            ),
            "unknown",
        ),
        "status": recommendation.status,
        "requires_confirmation": recommendation.requires_confirmation,
        "reason": recommendation.reason,
        "recommendation": recommendation.to_dict(),
    }


@dataclass(frozen=True)
class ExternalCommandBackend:
    """Run a code-specific wrapper through a portable JSON stdin/stdout contract.

    The command is an argument vector and is never evaluated by a shell.
    """

    command: tuple[str, ...]
    timeout_seconds: float = 3600.0

    def __init__(
        self, command: Sequence[str], *, timeout_seconds: float = 3600.0
    ) -> None:
        normalized = tuple(str(item) for item in command)
        if not normalized or not normalized[0]:
            raise ValueError("an external electronic backend needs a command")
        if float(timeout_seconds) <= 0.0:
            raise ValueError("electronic backend timeout must be positive")
        object.__setattr__(self, "command", normalized)
        object.__setattr__(self, "timeout_seconds", float(timeout_seconds))

    def relax(
        self, request: ElectronicRelaxationRequest
    ) -> ElectronicRelaxationResult:
        completed = subprocess.run(
            self.command,
            input=json.dumps(request.to_dict()),
            text=True,
            capture_output=True,
            check=False,
            timeout=self.timeout_seconds,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(
                f"electronic backend exited with status {completed.returncode}: {detail}"
            )
        try:
            payload = json.loads(completed.stdout)
            coordinates = np.asarray(payload["coordinates_angstrom"], dtype=float)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                "electronic backend did not return valid JSON coordinates"
            ) from exc
        energy = payload.get("energy_hartree")
        return ElectronicRelaxationResult(
            coordinates_angstrom=coordinates,
            energy_hartree=None if energy is None else float(energy),
            provider_metadata=dict(payload.get("provider_metadata", {})),
        )
