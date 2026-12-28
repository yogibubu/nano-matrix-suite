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


class TorchPointChargeElectrostaticOperator:
    """All-pairs FP32 Coulomb backend for explicitly qualified mixed-precision MD.

    Reuses the existing compiled Torch pair kernel at every force evaluation;
    no force clock, pair exclusion, screening or cutoff is introduced. Users
    must qualify forces and NVE drift against the FP64 reference before MD.
    """

    persistent_fmm = False
    persistent_long_range = True

    def __init__(self, charges_e, *, device="mps", block_size=2048, compiled_metal=True):
        self.kernel = TorchPairwiseElectrostaticSurrogate(
            charges_e, device=device, block_size=block_size,
        )
        self.selected_backend = f"{self.kernel.device}-float32"
        self._metal = None
        self._coordinates = None
        self._evaluation = None
        torch = _torch()
        if self.kernel.device == 'mps' and compiled_metal:
            if not hasattr(torch.mps, 'compile_shader'):
                raise RuntimeError('Compiled Metal requires torch.mps.compile_shader')
            count = len(self.kernel.charges_e)
            # One SIMD group per target. Each lane accumulates a disjoint
            # strided subset of every other source; no cutoff or pair list.
            source = r'''
                #include <metal_stdlib>
                using namespace metal;
                kernel void coulomb(device const float* xyz,
                                    device const float* charge,
                                    device float* result,
                                    uint tid [[thread_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
                    constexpr uint n = WATER_SITE_COUNT;
                    uint i = tid / 32;
                    if (i >= n) return;
                    float3 target = float3(xyz[3*i], xyz[3*i+1], xyz[3*i+2]);
                    float energy=0.; float3 gradient=float3(0.);
                    for (uint j=lane; j<n; j+=32) {
                        if (j==i) continue;
                        float3 delta=target-float3(xyz[3*j],xyz[3*j+1],xyz[3*j+2]);
                        float r2=dot(delta,delta);
                        float pair=charge[i]*charge[j]/sqrt(r2);
                        energy+=pair;
                        gradient-=pair*delta/r2;
                    }
                    energy=simd_sum(energy);
                    gradient=float3(simd_sum(gradient.x),simd_sum(gradient.y),simd_sum(gradient.z));
                    if(lane==0) {
                        result[4*i]=.5*energy;
                        result[4*i+1]=gradient.x;
                        result[4*i+2]=gradient.y;
                        result[4*i+3]=gradient.z;
                    }
                }
            '''.replace('WATER_SITE_COUNT', str(count))
            self._metal = torch.mps.compile_shader(source)
            self._charges = torch.tensor(self.kernel.charges_e, dtype=torch.float32, device='mps')
            self._xyz = torch.empty((count, 3), dtype=torch.float32, device='mps')
            self._output = torch.empty((count, 4), dtype=torch.float32, device='mps')
            self.selected_backend = 'mps-metal-float32'

    def evaluate(self, coordinates_bohr):
        from matrix_zaff.nonbonded import ElectrostaticEnergyGradient

        coordinates = np.asarray(coordinates_bohr, dtype=float)
        if self._metal is None:
            value = self.kernel.energy_gradient(coordinates)
        else:
            torch = _torch()
            if coordinates.shape != (len(self.kernel.charges_e), 3) or not np.isfinite(coordinates).all():
                raise ValueError('Invalid Metal Coulomb coordinates')
            if self._coordinates is not None and np.array_equal(coordinates, self._coordinates):
                return self._evaluation
            self._xyz.copy_(torch.from_numpy(np.asarray(coordinates, dtype=np.float32)))
            self._metal.coulomb(self._xyz, self._charges, self._output,
                                threads=len(coordinates)*32, group_size=256)
            # Only the small final energy reduction needs FP64; pair
            # arithmetic, SIMD reductions and forces execute in FP32 on GPU.
            values = self._output.cpu().numpy().astype(float)
            if not np.isfinite(values).all():
                raise ValueError('Coincident sites or nonfinite Metal Coulomb result')
            value = AnalyticEvaluation(float(np.sum(values[:, 0])), values[:, 1:])
        result = ElectrostaticEnergyGradient(
            value.energy_hartree, value.gradient_hartree_per_bohr.reshape(-1),
            self.selected_backend, float(np.finfo(np.float32).eps), 0,
        )
        self._coordinates = coordinates.copy()
        self._evaluation = result
        return result


__all__ = [
    "ExactMinusSurrogate",
    "TorchPairwiseElectrostaticSurrogate",
    "gpu_acceleration_info",
    "TorchPointChargeElectrostaticOperator",
]
