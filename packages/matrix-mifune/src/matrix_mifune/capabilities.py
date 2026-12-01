"""Auditable evaluator capabilities and production requirements for MIFUNE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class EvaluatorCapabilities:
    """Capabilities declared by one persistent evaluator instance.

    Absence is represented conservatively: a feature is never inferred from a
    backend name or from system size.
    """

    analytic_gradient: bool = True
    persistent_long_range: bool = False
    dynamic_pair_list: bool = False
    thread_safe: bool = False
    backend: str = "unspecified"


@runtime_checkable
class CapabilityAwareEvaluator(Protocol):
    @property
    def mifune_capabilities(self) -> EvaluatorCapabilities:
        """Return immutable capabilities for this evaluator instance."""


@dataclass(frozen=True)
class DynamicsRequirements:
    """Features that must be present before a trajectory may start."""

    persistent_long_range: bool = False
    dynamic_pair_list: bool = False
    thread_safe: bool = False


def evaluator_capabilities(evaluator: object) -> EvaluatorCapabilities:
    """Read capabilities without optimistically inventing acceleration."""

    declared = getattr(evaluator, "mifune_capabilities", None)
    if declared is None:
        return EvaluatorCapabilities()
    capabilities = declared() if callable(declared) else declared
    if not isinstance(capabilities, EvaluatorCapabilities):
        raise TypeError("mifune_capabilities must be EvaluatorCapabilities")
    return capabilities


def enforce_requirements(
    evaluator: object,
    requirements: DynamicsRequirements,
) -> EvaluatorCapabilities:
    """Reject a production run before its first force evaluation."""

    capabilities = evaluator_capabilities(evaluator)
    if not capabilities.analytic_gradient:
        raise RuntimeError("MIFUNE requires an analytic Cartesian gradient")
    missing = []
    if requirements.persistent_long_range and not capabilities.persistent_long_range:
        missing.append("persistent long-range operator")
    if requirements.dynamic_pair_list and not capabilities.dynamic_pair_list:
        missing.append("dynamic pair list")
    if requirements.thread_safe and not capabilities.thread_safe:
        missing.append("thread-safe evaluator")
    if missing:
        raise RuntimeError(
            f"MIFUNE evaluator {capabilities.backend!r} lacks "
            + ", ".join(missing)
        )
    return capabilities


__all__ = [
    "CapabilityAwareEvaluator",
    "DynamicsRequirements",
    "EvaluatorCapabilities",
    "enforce_requirements",
    "evaluator_capabilities",
]
