"""Optional compiled MIFUNE kernels with NumPy reference fallbacks."""

from __future__ import annotations

from typing import Any

import numpy as np

from matrix_numerics import NativeBackend, resolve_native_backend


try:
    from . import _mifune_native
except ImportError:
    _mifune_native = None


NATIVE_EXTENSION_NAME = "matrix_mifune._mifune_native"


def native_mifune_backend(
    workload_size: int,
    requested: str | None = None,
) -> NativeBackend:
    """Resolve the portable MIFUNE extension for one workload."""

    return resolve_native_backend(
        extension_available=_mifune_native is not None,
        extension_name=NATIVE_EXTENSION_NAME,
        workload_size=int(workload_size),
        requested=requested,
    )


def native_mifune_build_info() -> dict[str, Any]:
    """Return architecture metadata without making compilation mandatory."""

    if _mifune_native is None:
        return {
            "implementation": "python",
            "extension": NATIVE_EXTENSION_NAME,
            "available": False,
        }
    return {
        **dict(_mifune_native.build_info()),
        "extension": NATIVE_EXTENSION_NAME,
        "available": True,
    }


def rigid_atomic_coordinates(
    centers_bohr: np.ndarray,
    quaternions: np.ndarray,
    body_coordinates_bohr: np.ndarray,
    body_offsets: np.ndarray,
) -> np.ndarray:
    """Reconstruct atomic coordinates with the compiled rigid-body kernel."""

    if _mifune_native is None:
        raise RuntimeError(f"{NATIVE_EXTENSION_NAME} is unavailable")
    return np.asarray(
        _mifune_native.rigid_atomic_coordinates(
            centers_bohr,
            quaternions,
            body_coordinates_bohr,
            body_offsets,
        ),
        dtype=float,
    )


def rigid_forces_and_torques(
    quaternions: np.ndarray,
    body_coordinates_bohr: np.ndarray,
    body_offsets: np.ndarray,
    gradient_hartree_per_bohr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce atomic gradients to body forces and space-frame torques."""

    if _mifune_native is None:
        raise RuntimeError(f"{NATIVE_EXTENSION_NAME} is unavailable")
    force, torque = _mifune_native.rigid_forces_and_torques(
        quaternions,
        body_coordinates_bohr,
        body_offsets,
        gradient_hartree_per_bohr,
    )
    return np.asarray(force, dtype=float), np.asarray(torque, dtype=float)


def rigid_advance_orientations(quaternions, angular_momenta, inertias, mobile, duration):
    """Batch the existing implicit-midpoint rotation, at its original tolerance."""

    if _mifune_native is None:
        raise RuntimeError(f"{NATIVE_EXTENSION_NAME} is unavailable")
    return np.asarray(_mifune_native.rigid_advance_orientations(
        quaternions, angular_momenta, inertias, mobile, duration,
    ))


def native_rigid_orientation_available() -> bool:
    """Older installed extensions retain the scalar reference path."""

    return _mifune_native is not None and hasattr(
        _mifune_native, "rigid_advance_orientations"
    )


def minimum_site_distance(
    centers_bohr: np.ndarray,
    sites_bohr: np.ndarray,
) -> np.ndarray:
    """Evaluate all minimum center-to-site distances without a large tensor."""

    if _mifune_native is None:
        raise RuntimeError(f"{NATIVE_EXTENSION_NAME} is unavailable")
    return np.asarray(
        _mifune_native.minimum_site_distance(centers_bohr, sites_bohr),
        dtype=float,
    )


__all__ = [
    "NATIVE_EXTENSION_NAME",
    "minimum_site_distance",
    "native_mifune_backend",
    "native_mifune_build_info",
    "rigid_atomic_coordinates",
    "rigid_forces_and_torques",
    "rigid_advance_orientations",
    "native_rigid_orientation_available",
]
