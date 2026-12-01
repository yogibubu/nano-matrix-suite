"""Core ML bridge for energy-gradient surrogates on Apple Neural Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import platform
from typing import Literal

import numpy as np

from .cartesian import AnalyticEvaluation


ANEComputeUnits = Literal["cpu_and_ne", "cpu_only"]


def _coremltools():
    try:
        import coremltools as ct
    except ImportError as exc:
        raise RuntimeError(
            "Apple Neural Engine acceleration requires coremltools"
        ) from exc
    return ct


def ane_acceleration_info() -> dict[str, object]:
    """Report whether the Core ML CPU+Neural Engine runtime is usable."""

    try:
        ct = _coremltools()
    except RuntimeError:
        return {
            "available": False,
            "backend": None,
            "compute_units": None,
            "precision": None,
        }
    apple_silicon = (
        platform.system() == "Darwin" and platform.machine() == "arm64"
    )
    return {
        "available": apple_silicon,
        "backend": "coreml" if apple_silicon else None,
        "compute_units": "CPU_AND_NE" if apple_silicon else None,
        "precision": "model-defined-surrogate/float64-correction",
        "coremltools_version": str(ct.__version__),
    }


@dataclass
class CoreMLNeuralEnergyGradientSurrogate:
    """Fixed-size Core ML neural surrogate returning energy and analytic forces.

    The supplied model must return both a scalar energy and the corresponding
    gradient for one fixed atom count.  This adapter is deliberately marked
    approximate and is intended for use with :class:`ExactMinusSurrogate` on
    a slower r-RESPA clock.  It never substitutes an uncorrected learned
    Hamiltonian into production dynamics.
    """

    model_path: str | Path
    atom_count: int
    coordinate_input: str
    energy_output: str
    gradient_output: str
    compute_units: ANEComputeUnits = "cpu_and_ne"
    batch_dimension: bool = True
    _model: object = field(init=False, repr=False)
    _cache_coordinates: np.ndarray | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _cache_evaluation: AnalyticEvaluation | None = field(
        init=False,
        default=None,
        repr=False,
    )
    evaluation_count: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        path = Path(self.model_path).expanduser()
        if (
            int(self.atom_count) < 1
            or not path.exists()
            or not self.coordinate_input
            or not self.energy_output
            or not self.gradient_output
            or self.compute_units not in {"cpu_and_ne", "cpu_only"}
        ):
            raise ValueError("Core ML neural-surrogate controls are invalid")
        ct = _coremltools()
        units = (
            ct.ComputeUnit.CPU_AND_NE
            if self.compute_units == "cpu_and_ne"
            else ct.ComputeUnit.CPU_ONLY
        )
        self.model_path = path
        self.atom_count = int(self.atom_count)
        self._model = ct.models.MLModel(str(path), compute_units=units)

    @property
    def approximate(self) -> bool:
        return True

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        if coordinates.shape != (self.atom_count, 3) or np.any(
            ~np.isfinite(coordinates)
        ):
            raise ValueError("Core ML surrogate coordinates are invalid")
        if (
            self._cache_coordinates is not None
            and np.array_equal(coordinates, self._cache_coordinates)
        ):
            assert self._cache_evaluation is not None
            return self._cache_evaluation
        model_input = coordinates.astype(np.float32)
        if self.batch_dimension:
            model_input = model_input[None, :, :]
        result = self._model.predict({self.coordinate_input: model_input})
        energy = np.asarray(result[self.energy_output], dtype=float)
        gradient = np.asarray(result[self.gradient_output], dtype=float)
        if energy.size != 1 or gradient.size != 3 * self.atom_count:
            raise RuntimeError(
                "Core ML model returned an incompatible energy-gradient shape"
            )
        evaluation = AnalyticEvaluation(
            float(energy.reshape(-1)[0]),
            gradient.reshape(self.atom_count, 3),
        )
        self.evaluation_count += 1
        self._cache_coordinates = coordinates.copy()
        self._cache_evaluation = evaluation
        return evaluation


__all__ = [
    "CoreMLNeuralEnergyGradientSurrogate",
    "ane_acceleration_info",
]
