"""Calibrated local runtime estimates for KEYMAKER simulations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from .atomic_io import atomic_json_write


COST_MODEL_SCHEMA = "matrix.keymaker.cost_model.v1"
CALIBRATION_SCHEMA = "matrix.keymaker.cost_calibration.v1"
FOREGROUND_LIMIT_SECONDS = 45.0
_BASE_THROUGHPUT = {
    "GENETIC_ALGORITHM": 650_000.0,
    "MONTE_CARLO": 900_000.0,
    "MOLECULAR_DYNAMICS": 600_000.0,
}


@dataclass(frozen=True)
class SimulationCostEstimate:
    schema: str
    sampler: str
    work_units: float
    predicted_seconds: float
    lower_seconds: float
    upper_seconds: float
    foreground_limit_seconds: float
    calibration_samples: int
    calibration_scale: float
    model: str
    features: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_simulation_cost(
    calibration_root: Path | str,
    *,
    sampler: str,
    atom_units: int,
    molecular_units: int,
    preparation_count: int,
    effort: int | float,
    coordinate_count: int = 0,
) -> SimulationCostEstimate:
    normalized = str(sampler).strip().upper()
    if normalized not in _BASE_THROUGHPUT:
        raise ValueError(f"unsupported cost-model sampler: {sampler}")
    atoms = max(1, int(atom_units))
    evaluations = max(1.0, float(effort))
    preparation_factor = 1.0 + 0.45 * max(0, int(preparation_count))
    coordinate_factor = 1.0 + 0.06 * max(0, int(coordinate_count))
    sampler_factor = {
        "GENETIC_ALGORITHM": 1.0,
        "MONTE_CARLO": 0.78,
        "MOLECULAR_DYNAMICS": 1.8,
    }[normalized]
    work_units = (
        float(atoms**2)
        * evaluations
        * preparation_factor
        * coordinate_factor
        * sampler_factor
    )
    ratios = _calibration_ratios(Path(calibration_root), normalized)
    scale = median(ratios) if ratios else 1.0
    baseline = work_units / _BASE_THROUGHPUT[normalized]
    predicted = max(0.05, baseline * scale)
    if len(ratios) >= 3:
        ordered = sorted(ratios)
        low_scale = ordered[max(0, round(0.1 * (len(ordered) - 1)))]
        high_scale = ordered[
            min(len(ordered) - 1, round(0.9 * (len(ordered) - 1)))
        ]
        lower = max(0.05, baseline * min(low_scale, scale))
        upper = max(predicted, baseline * max(high_scale, scale))
        model = "local-robust-median"
    else:
        lower = max(0.05, predicted * 0.5)
        upper = predicted * 2.5
        model = "analytic-prior"
    return SimulationCostEstimate(
        COST_MODEL_SCHEMA,
        normalized,
        work_units,
        predicted,
        lower,
        upper,
        FOREGROUND_LIMIT_SECONDS,
        len(ratios),
        scale,
        model,
        {
            "atom_units": float(atoms),
            "molecular_units": float(max(1, int(molecular_units))),
            "preparation_count": float(max(0, int(preparation_count))),
            "effort": evaluations,
            "coordinate_count": float(max(0, int(coordinate_count))),
            "preparation_factor": preparation_factor,
            "coordinate_factor": coordinate_factor,
            "sampler_factor": sampler_factor,
        },
    )


def record_cost_observation(
    calibration_root: Path | str,
    *,
    request_path: Path | str,
    sampler: str,
    work_units: float,
    elapsed_seconds: float,
) -> Path:
    root = Path(calibration_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "cost-calibration.json"
    payload: dict[str, Any] = {
        "schema": CALIBRATION_SCHEMA,
        "observations": [],
    }
    if target.is_file():
        payload = json.loads(target.read_text(encoding="utf-8"))
        if payload.get("schema") != CALIBRATION_SCHEMA:
            raise ValueError("unsupported KEYMAKER cost calibration")
    observations = payload.get("observations")
    if not isinstance(observations, list):
        raise ValueError("invalid KEYMAKER cost observations")
    request = str(Path(request_path).resolve())
    record = {
        "request": request,
        "sampler": str(sampler).strip().upper(),
        "work_units": float(work_units),
        "elapsed_seconds": float(elapsed_seconds),
    }
    if record["work_units"] <= 0 or record["elapsed_seconds"] <= 0:
        raise ValueError("cost observation must contain positive work and time")
    observations[:] = [
        item
        for item in observations
        if not isinstance(item, Mapping) or str(item.get("request", "")) != request
    ]
    observations.append(record)
    atomic_json_write(target, payload)
    return target


def _calibration_ratios(root: Path, sampler: str) -> list[float]:
    target = root / "cost-calibration.json"
    if not target.is_file():
        return []
    payload = json.loads(target.read_text(encoding="utf-8"))
    if payload.get("schema") != CALIBRATION_SCHEMA:
        return []
    ratios = []
    for item in payload.get("observations", []):
        if not isinstance(item, Mapping) or item.get("sampler") != sampler:
            continue
        work = float(item.get("work_units", 0.0))
        elapsed = float(item.get("elapsed_seconds", 0.0))
        if work > 0 and elapsed > 0:
            ratios.append(elapsed / (work / _BASE_THROUGHPUT[sampler]))
    return ratios


__all__: Sequence[str] = (
    "CALIBRATION_SCHEMA",
    "COST_MODEL_SCHEMA",
    "FOREGROUND_LIMIT_SECONDS",
    "SimulationCostEstimate",
    "estimate_simulation_cost",
    "record_cost_observation",
)
