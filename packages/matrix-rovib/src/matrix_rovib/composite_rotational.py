"""Assemble the approved composite molecular rotational tensor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .contracts import DeltaBVibAlphaRow

PROTOCOL_ID = "lock-composite-rotational-input.v1"
EQUILIBRIUM_LEVEL = "BDPCS3"
VIBRATION_ROTATION_LEVEL = "B3LYP/6-31+G(d)"


@dataclass(frozen=True)
class CompositeRotationalInput:
    equilibrium_MHz: NDArray[np.float64]
    passive_delta_vib_MHz: NDArray[np.float64]
    reference_tensor_MHz: NDArray[np.float64]
    explicit_modes: tuple[int, ...]
    protocol_id: str = PROTOCOL_ID


def assemble_composite_rotational_input(
    equilibrium_tensor_MHz: ArrayLike,
    alpha_rows: tuple[DeltaBVibAlphaRow, ...],
    harmonic_frequencies_cm1: tuple[float, ...],
    *,
    equilibrium_level: str,
    vibration_rotation_level: str,
    alpha_axes_in_equilibrium_frame: ArrayLike,
    explicit_modes: tuple[int, ...],
) -> CompositeRotationalInput:
    """Build the molecular tensor before contracting the explicit modes.

    Alpha rows are in their B3LYP principal axes and in MHz. The columns
    of the signed axis map are those three axes in the supplied BL1 frame.
    Mode numbers are one-based and refer to the B3LYP source.
    """
    if equilibrium_level != EQUILIBRIUM_LEVEL:
        raise ValueError("composite rotational input requires BDPCS3 equilibrium data")
    if vibration_rotation_level != VIBRATION_ROTATION_LEVEL:
        raise ValueError("composite rotational input requires B3LYP/6-31+G(d) alpha rows")

    equilibrium = np.asarray(equilibrium_tensor_MHz, dtype=float)
    axes = np.asarray(alpha_axes_in_equilibrium_frame, dtype=float)
    if equilibrium.shape != (3, 3) or not np.allclose(equilibrium, equilibrium.T, atol=1e-9, rtol=0):
        raise ValueError("BDPCS3 equilibrium input must be a symmetric 3-by-3 tensor")
    if axes.shape != (3, 3) or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-8, rtol=0):
        raise ValueError("provide an orthogonal map from the B3LYP principal axes")
    if not np.isfinite(equilibrium).all() or np.min(np.linalg.eigvalsh(equilibrium)) <= 0:
        raise ValueError("the BDPCS3 rotational tensor must be positive definite")

    frequencies = np.asarray(harmonic_frequencies_cm1, dtype=float)
    source_modes = [row.mode for row in alpha_rows]
    explicit = set(explicit_modes)
    if frequencies.ndim != 1 or not len(frequencies) or not np.isfinite(frequencies).all():
        raise ValueError("provide the finite reference harmonic spectrum")
    if any(not isinstance(mode, (int, np.integer)) for mode in source_modes):
        raise ValueError("B3LYP mode indices must be integers")
    if sorted(source_modes) != list(range(1, len(frequencies) + 1)):
        raise ValueError("a complete, unique set of B3LYP vibration–rotation rows is required")
    if not np.isfinite([(row.a_MHz, row.b_MHz, row.c_MHz) for row in alpha_rows]).all():
        raise ValueError("the B3LYP vibration–rotation rows must be finite")
    if len(explicit) != len(explicit_modes) or not explicit.issubset(source_modes):
        raise ValueError("explicit modes must be unique indices in the B3LYP spectrum")
    if any(frequencies[mode - 1] <= 0 for mode in source_modes if mode not in explicit):
        raise ValueError("a nonpositive passive frequency requires a revised molecular model")

    from matrix_gaussian import compute_deltavib_from_alpha

    be_minus_b0 = compute_deltavib_from_alpha(
        alpha_rows, harmonic_frequencies_cm1,
        invert_imaginary_modes=False, exclude_modes=explicit_modes,
    )
    assert be_minus_b0 is not None
    passive = axes @ np.diag(-np.asarray(be_minus_b0)) @ axes.T
    target = equilibrium + passive
    if not np.isfinite(target).all() or np.min(np.linalg.eigvalsh(target)) <= 0:
        raise ValueError("the passive-corrected rotational tensor must be finite and positive definite")
    return CompositeRotationalInput(equilibrium.copy(), passive, target, tuple(sorted(explicit)))
