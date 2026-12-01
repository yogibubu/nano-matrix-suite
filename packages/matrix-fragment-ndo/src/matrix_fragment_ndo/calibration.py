"""Small, explicit least-squares calibration utilities for fragment-NDO terms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .model import FragmentNDOError


@dataclass(frozen=True)
class InteractionCalibrationPoint:
    """One GFN2-standard interaction target and its unscaled provider value."""

    identifier: str
    reference_interaction_hartree: float
    provider_interaction_hartree: float
    split: str = "train"


@dataclass(frozen=True)
class InteractionScaleFit:
    scale: float
    training_rmse_hartree: float
    validation_rmse_hartree: float | None
    predictions_hartree: tuple[tuple[str, float, float], ...]


def fit_interaction_scale(
    points: Sequence[InteractionCalibrationPoint],
    *,
    maximum_relative_adjustment: float | None = None,
) -> InteractionScaleFit:
    """Fit one through-origin scale on training points and score held-out data.

    This intentionally narrow fit is a diagnostic: it cannot absorb missing
    physics with an intercept and it reports held-out errors separately.
    """
    if not points or len({point.identifier for point in points}) != len(points):
        raise FragmentNDOError("calibration points must be nonempty with unique identifiers")
    if any(point.split not in {"train", "validation"} for point in points):
        raise FragmentNDOError("calibration split must be train or validation")
    target = np.asarray([point.reference_interaction_hartree for point in points])
    values = np.asarray([point.provider_interaction_hartree for point in points])
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(values)):
        raise FragmentNDOError("calibration energies must be finite")
    train = np.asarray([point.split == "train" for point in points])
    if not np.any(train) or float(values[train] @ values[train]) <= 1.0e-30:
        raise FragmentNDOError("training split requires nonzero provider values")
    scale = float(values[train] @ target[train] / (values[train] @ values[train]))
    if not np.isfinite(scale) or scale <= 0.0:
        raise FragmentNDOError("fitted interaction scale must be finite and positive")
    if maximum_relative_adjustment is not None:
        bound = float(maximum_relative_adjustment)
        if not np.isfinite(bound) or bound < 0.0:
            raise FragmentNDOError("maximum relative adjustment must be nonnegative")
        if abs(scale - 1.0) > bound:
            raise FragmentNDOError(
                f"fitted scale {scale:.8g} exceeds allowed relative adjustment {bound:.8g}"
            )
    residual = target - scale * values
    training_rmse = float(np.sqrt(np.mean(residual[train] ** 2)))
    validation = ~train
    validation_rmse = (
        float(np.sqrt(np.mean(residual[validation] ** 2))) if np.any(validation) else None
    )
    predictions = tuple(
        (point.identifier, float(scale * value), float(reference - scale * value))
        for point, value, reference in zip(points, values, target, strict=True)
    )
    return InteractionScaleFit(scale, training_rmse, validation_rmse, predictions)
