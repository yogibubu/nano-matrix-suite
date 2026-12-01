"""Deterministic numeric artifact comparison."""
from __future__ import annotations
import numpy as np
from pathlib import Path
from .io import load_array

def compare_arrays(left: str | Path, right: str | Path, *, atol: float = 0.0, rtol: float = 0.0) -> dict[str, object]:
    a = np.asarray(load_array(left), dtype=float); b = np.asarray(load_array(right), dtype=float)
    if a.shape != b.shape:
        return {"schema": "matrix.niobe.artifact_comparison.v1", "equal": False, "shape_left": list(a.shape), "shape_right": list(b.shape), "reason": "shape_mismatch"}
    delta = np.abs(a - b); tolerance = float(atol) + float(rtol) * np.abs(b); mask = delta > tolerance
    return {"schema": "matrix.niobe.artifact_comparison.v1", "equal": not bool(np.any(mask)), "shape": list(a.shape), "different_count": int(np.count_nonzero(mask)), "max_abs_delta": float(np.max(delta)) if delta.size else 0.0, "rms_delta": float(np.sqrt(np.mean((a - b) ** 2))) if delta.size else 0.0, "atol": float(atol), "rtol": float(rtol)}
