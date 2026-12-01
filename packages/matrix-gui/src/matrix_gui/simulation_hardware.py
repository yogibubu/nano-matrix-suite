"""Deterministic CPU/GPU/ANE selection for Keymaker simulation jobs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class SimulationHardwareDecision:
    requested: str
    selected: str
    capability: str
    reason: str
    fallback: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def choose_simulation_hardware(
    requested: str = "AUTO",
    *,
    sampler: str = "MOLECULAR_DYNAMICS",
    capabilities: Iterable[str] = (),
) -> SimulationHardwareDecision:
    normalized = str(requested or "AUTO").strip().upper()
    if normalized not in {"AUTO", "CPU", "GPU", "ANE"}:
        raise ValueError("acceleration must be AUTO, CPU, GPU or ANE")
    available = {str(value).strip().upper() for value in capabilities}
    options = {
        "GPU": "GPU_DYNAMICS_ACCELERATION",
        "ANE": "NEURAL_ENGINE_DYNAMICS_ACCELERATION",
    }
    if normalized == "CPU":
        return SimulationHardwareDecision("CPU", "CPU", "", "CPU richiesto esplicitamente.")
    if normalized in options:
        capability = options[normalized]
        if capability not in available:
            raise RuntimeError(f"acceleratore {normalized} non disponibile sul nodo corrente")
        return SimulationHardwareDecision(normalized, normalized, capability, "acceleratore richiesto disponibile")
    # Keep MD/NPT conservative until an owner explicitly certifies an accelerated
    # integrator; MC/GA can use a compatible surrogate when advertised.
    if str(sampler).strip().upper() != "MOLECULAR_DYNAMICS":
        for selected in ("ANE", "GPU"):
            capability = options[selected]
            if capability in available:
                return SimulationHardwareDecision("AUTO", selected, capability, "acceleratore disponibile nel registry")
    return SimulationHardwareDecision("AUTO", "CPU", "", "fallback CPU deterministico")


__all__ = ["SimulationHardwareDecision", "choose_simulation_hardware"]
