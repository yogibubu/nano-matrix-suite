"""Audited mixed-precision GPU components for multiple-time-step dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .cartesian import AnalyticEvaluation, EnergyGradientEvaluator


GPUDevice = Literal["auto", "cuda", "mps", "cpu"]


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "GPU acceleration requires the optional PyTorch runtime"
        ) from exc
    return torch


def gpu_acceleration_info() -> dict[str, object]:
    """Report usable Torch accelerators without importing them at package load."""

    try:
        torch = _torch()
    except RuntimeError:
        return {"available": False, "backend": None, "precision": None}
    if bool(torch.cuda.is_available()):
        return {
            "available": True,
            "backend": "cuda",
            "precision": "float32-surrogate/float64-correction",
        }
    if bool(torch.backends.mps.is_available()):
        return {
            "available": True,
            "backend": "mps",
            "precision": "float32-surrogate/float64-correction",
        }
    return {"available": False, "backend": None, "precision": None}


@dataclass
class TorchPairwiseElectrostaticSurrogate:
    """Blockwise GPU Coulomb E+G used only as an r-RESPA surrogate.

    The calculation deliberately uses float32 so it is available on Apple
    Metal as well as CUDA.  It is not a standalone physical evaluator: pair it
    with :class:`ExactMinusSurrogate` on a slower clock so their sum is the
    requested float64 reference Hamiltonian.
    """

    charges_e: np.ndarray
    group_ids: np.ndarray | None = None
    device: GPUDevice = "auto"
    block_size: int = 512

    def __post_init__(self) -> None:
        charges = np.asarray(self.charges_e, dtype=float).reshape(-1)
        groups = (
            np.arange(len(charges), dtype=np.int64)
            if self.group_ids is None
            else np.asarray(self.group_ids, dtype=np.int64).reshape(-1)
        )
        if (
            len(charges) < 2
            or groups.shape != charges.shape
            or np.any(~np.isfinite(charges))
            or int(self.block_size) < 16
            or self.device not in {"auto", "cuda", "mps", "cpu"}
        ):
            raise ValueError("GPU electrostatic surrogate controls are invalid")
        torch = _torch()
        selected = self.device
        if selected == "auto":
            if bool(torch.cuda.is_available()):
                selected = "cuda"
            elif bool(torch.backends.mps.is_available()):
                selected = "mps"
            else:
                selected = "cpu"
        if selected == "cuda" and not bool(torch.cuda.is_available()):
            raise RuntimeError("CUDA was requested but is unavailable")
        if selected == "mps" and not bool(torch.backends.mps.is_available()):
            raise RuntimeError("Metal/MPS was requested but is unavailable")
        self.charges_e = charges.copy()
        self.group_ids = groups.copy()
        self.device = selected
        self.block_size = int(self.block_size)
        self.evaluation_count = 0
        self._cache_coordinates: np.ndarray | None = None
        self._cache_evaluation: AnalyticEvaluation | None = None

    @property
    def approximate(self) -> bool:
        return True

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        torch = _torch()
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        if (
            coordinates.shape != (len(self.charges_e), 3)
            or np.any(~np.isfinite(coordinates))
        ):
            raise ValueError("GPU surrogate coordinates are invalid")
        if (
            self._cache_coordinates is not None
            and np.array_equal(coordinates, self._cache_coordinates)
        ):
            assert self._cache_evaluation is not None
            return self._cache_evaluation
        device = torch.device(str(self.device))
        xyz = torch.as_tensor(coordinates, dtype=torch.float32, device=device)
        charge = torch.as_tensor(
            self.charges_e,
            dtype=torch.float32,
            device=device,
        )
        groups = torch.as_tensor(
            self.group_ids,
            dtype=torch.int64,
            device=device,
        )
        count = len(coordinates)
        all_indices = torch.arange(count, dtype=torch.int64, device=device)
        gradient = torch.zeros_like(xyz)
        energy = torch.zeros((), dtype=torch.float32, device=device)
        for start in range(0, count, self.block_size):
            stop = min(count, start + self.block_size)
            left_indices = all_indices[start:stop]
            displacement = xyz[start:stop, None, :] - xyz[None, :, :]
            distance2 = torch.sum(displacement * displacement, dim=2)
            upper = all_indices[None, :] > left_indices[:, None]
            intergroup = groups[None, :] != groups[start:stop, None]
            active = upper & intergroup
            if bool(torch.any(active & (distance2 <= 1.0e-20)).item()):
                raise ValueError("GPU surrogate contains coincident charge sites")
            safe_distance2 = torch.where(active, distance2, torch.ones_like(distance2))
            inverse_distance = torch.rsqrt(safe_distance2)
            charge_product = charge[start:stop, None] * charge[None, :]
            pair_energy = torch.where(
                active,
                charge_product * inverse_distance,
                torch.zeros_like(distance2),
            )
            pair_gradient = (
                -pair_energy[:, :, None]
                * displacement
                / safe_distance2[:, :, None]
            )
            energy = energy + torch.sum(pair_energy)
            gradient.index_add_(
                0,
                left_indices,
                torch.sum(pair_gradient, dim=1),
            )
            gradient.index_add_(
                0,
                all_indices,
                -torch.sum(pair_gradient, dim=0),
            )
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()
        self.evaluation_count += 1
        evaluation = AnalyticEvaluation(
            float(energy.detach().cpu().item()),
            gradient.detach().cpu().numpy().astype(float, copy=False),
        )
        self._cache_coordinates = coordinates.copy()
        self._cache_evaluation = evaluation
        return evaluation


@dataclass(frozen=True)
class ExactMinusSurrogate:
    """Slow correction whose sum with a surrogate is exactly the reference."""

    exact: EnergyGradientEvaluator
    surrogate: EnergyGradientEvaluator

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        exact = self.exact.energy_gradient(coordinates_bohr)
        approximate = self.surrogate.energy_gradient(coordinates_bohr)
        return AnalyticEvaluation(
            exact.energy_hartree - approximate.energy_hartree,
            (
                exact.gradient_hartree_per_bohr
                - approximate.gradient_hartree_per_bohr
            ),
        )


__all__ = [
    "ExactMinusSurrogate",
    "TorchPairwiseElectrostaticSurrogate",
    "gpu_acceleration_info",
]
