"""Portable policy for optional ahead-of-time compiled numerical kernels."""

from __future__ import annotations

from dataclasses import dataclass
import os
import platform
from typing import Any


NATIVE_BACKEND_SCHEMA = "matrix.native.backend.v1"
DEFAULT_NATIVE_MIN_WORK = 2


@dataclass(frozen=True)
class NativeBackend:
    """Resolution of one optional native extension against the Python reference."""

    name: str
    available: bool
    accelerated: bool
    requested: str
    reason: str = ""
    implementation: str = "python"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": NATIVE_BACKEND_SCHEMA,
            "requested": self.requested,
            "backend": self.name,
            "implementation": self.implementation,
            "available": self.available,
            "accelerated": self.accelerated,
            "machine": platform.machine(),
            "system": platform.system(),
            "reason": self.reason,
        }


def resolve_native_backend(
    *,
    extension_available: bool,
    extension_name: str,
    workload_size: int,
    requested: str | None = None,
    minimum_work: int | None = None,
) -> NativeBackend:
    """Choose a compiled kernel or the invariant Python reference.

    The selector is deliberately independent of any particular extension.
    Scientific packages retain ownership of their kernels and pass their
    availability here.  ``auto`` uses native code only above a configurable
    threshold; ``python`` and ``compiled`` make parity tests reproducible.
    """

    choice = (
        requested
        if requested is not None
        else os.environ.get("MATRIX_NUMERICAL_BACKEND", "auto")
    )
    normalized = str(choice).strip().casefold() or "auto"
    normalized = {
        "native": "compiled",
        "serial": "compiled",
        "reference": "python",
        "numpy": "python",
    }.get(normalized, normalized)
    if normalized not in {"auto", "python", "compiled"}:
        raise ValueError(
            "MATRIX numerical backend must be auto, python, or compiled"
        )
    threshold = (
        _positive_env_int("MATRIX_NATIVE_MIN_WORK", DEFAULT_NATIVE_MIN_WORK)
        if minimum_work is None
        else int(minimum_work)
    )
    if threshold < 1:
        raise ValueError("MATRIX native minimum work must be positive")

    if normalized == "python":
        return NativeBackend(
            name="python",
            available=True,
            accelerated=False,
            requested=normalized,
            reason="Python reference explicitly requested",
        )
    if extension_available and (
        normalized == "compiled" or int(workload_size) >= threshold
    ):
        return NativeBackend(
            name=extension_name,
            available=True,
            accelerated=True,
            requested=normalized,
            implementation="compiled",
        )
    if normalized == "compiled" and _truthy_env(
        "MATRIX_NUMERICAL_BACKEND_STRICT", False
    ):
        raise RuntimeError(
            f"requested MATRIX compiled backend {extension_name} is unavailable"
        )
    reason = (
        f"native threshold not reached ({workload_size} < {threshold})"
        if extension_available
        else f"optional extension {extension_name} is unavailable"
    )
    return NativeBackend(
        name="python",
        available=True,
        accelerated=False,
        requested=normalized,
        reason=reason,
    )


def _positive_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return int(default)
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    return value


def _truthy_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().casefold() not in {"", "0", "false", "no", "off"}


__all__ = [
    "CalibratedAction",
    "DEFAULT_NATIVE_MIN_WORK",
    "NATIVE_BACKEND_SCHEMA",
    "NativeBackend",
    "resolve_native_backend",
]


class CalibratedAction:
    """Select one equivalent contraction by checked, matched wall timings.

    This is execution policy only. The reference result is retained whenever
    the candidate disagrees or does not exceed the requested minimum speedup.
    The selected representation stays fixed on all subsequent calls.
    """

    def __init__(self,reference,candidate,*,agreement_tolerance=1e-10,
                 minimum_speedup=1.05,clock=None,on_selection=None):
        import time
        import math
        if (not callable(reference) or not callable(candidate)
                or not math.isfinite(agreement_tolerance) or agreement_tolerance<=0
                or not math.isfinite(minimum_speedup) or minimum_speedup<1):
            raise ValueError('Equivalent actions, a finite positive tolerance and speedup >= 1 required')
        self.reference,self.candidate=reference,candidate
        self.tolerance=agreement_tolerance;self.minimum_speedup=minimum_speedup
        self.clock=time.perf_counter if clock is None else clock
        self.on_selection=on_selection;self.selected=None
        self.diagnostics=dict(schema='matrix.native.calibrated_action.v1',selected=None)

    def __call__(self,value):
        import numpy as np
        if self.selected is not None:
            return self.candidate(value) if self.selected=='candidate' else self.reference(value)
        if not np.any(value):return self.reference(value)
        start=self.clock();reference=np.array(self.reference(value),copy=True);first=self.clock()-start
        start=self.clock();candidate=np.array(self.candidate(value),copy=True);trial=self.clock()-start
        start=self.clock();repeat=np.array(self.reference(value),copy=True);last=self.clock()-start
        if (reference.shape!=repeat.shape or not np.isfinite(reference).all()
                or not np.isfinite(repeat).all()):raise ValueError('Invalid reference action')
        scale=max(float(np.linalg.norm(reference)),np.finfo(float).tiny)
        repeat_error=float(np.linalg.norm(repeat-reference)/scale)
        if repeat_error>self.tolerance:raise RuntimeError('The reference action changed during calibration')
        valid=candidate.shape==reference.shape and np.isfinite(candidate).all()
        error=float(np.linalg.norm(candidate-reference)/scale) if valid else None
        agreement=bool(valid and error<=self.tolerance)
        if min(first,trial,last)<=0:raise ValueError('A strictly increasing timing clock is required')
        self.selected=('candidate' if agreement and min(first,last)/trial>=self.minimum_speedup else 'reference')
        self.diagnostics.update(selected=self.selected,agreement_passed=agreement,
            relative_error=error,reference_repeat_error=repeat_error,
            reference_seconds=[first,last],candidate_seconds=trial,
            minimum_speedup=self.minimum_speedup,measured_speedup=min(first,last)/trial,
            agreement_tolerance=self.tolerance,reused_calibration=False)
        if self.on_selection is not None:self.on_selection(dict(self.diagnostics))
        return candidate if self.selected=='candidate' else repeat
