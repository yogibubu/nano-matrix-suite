from __future__ import annotations

import platform

import numpy as np
import pytest

from matrix_mifune import (
    AdaptiveSolventShells,
    RigidBodyState,
    native_mifune_build_info,
)
from matrix_mifune.native_kernels import (
    minimum_site_distance,
    rigid_atomic_coordinates,
    rigid_forces_and_torques,
)


def _require_native() -> None:
    if not native_mifune_build_info()["available"]:
        pytest.skip("optional MIFUNE native extension was not built")


def _rigid_state(seed: int = 20260730) -> RigidBodyState:
    rng = np.random.default_rng(seed)
    geometries = []
    masses = []
    reference = np.asarray(
        ((-0.8, 0.1, 0.0), (0.3, -0.7, 0.2), (0.5, 0.6, -0.2)),
        dtype=float,
    )
    for index in range(40):
        geometries.append(reference + rng.normal(size=3) + index * 0.03)
        masses.append(np.asarray((16.0, 1.0, 1.0)))
    return RigidBodyState.from_body_geometries(geometries, masses)


def test_native_build_reports_real_host_architecture():
    _require_native()
    info = native_mifune_build_info()
    assert info["implementation"] == "cpp"
    assert info["precision"] == "float64"
    assert isinstance(info["openmp"], bool)
    assert int(info["maximum_threads"]) >= 1
    expected = (
        {"arm64", "aarch64"}
        if platform.machine() in {"arm64", "aarch64"}
        else {"x86_64"}
    )
    assert info["architecture"] in expected


def test_native_rigid_coordinates_match_reference(monkeypatch):
    _require_native()
    state = _rigid_state()
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    reference = state.atomic_coordinates_bohr()
    accelerated = rigid_atomic_coordinates(
        state.centers_bohr,
        state.quaternions,
        state.topology._flat_body_coordinates_bohr,
        state.topology._body_offsets,
    )
    np.testing.assert_allclose(accelerated, reference, atol=3.0e-15, rtol=3.0e-15)


def test_native_force_torque_reduction_matches_reference(monkeypatch):
    _require_native()
    from matrix_mifune.rigid import _body_forces_and_torques

    state = _rigid_state()
    rng = np.random.default_rng(91)
    gradient = rng.normal(size=(state.topology.atom_count, 3))
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    reference_force, reference_torque = _body_forces_and_torques(state, gradient)
    accelerated_force, accelerated_torque = rigid_forces_and_torques(
        state.quaternions,
        state.topology._flat_body_coordinates_bohr,
        state.topology._body_offsets,
        gradient,
    )
    np.testing.assert_allclose(accelerated_force, reference_force, atol=2.0e-15)
    np.testing.assert_allclose(accelerated_torque, reference_torque, atol=3.0e-15)


def test_native_per_molecule_parallel_outputs_are_bit_reproducible():
    _require_native()
    state = _rigid_state()
    rng = np.random.default_rng(109)
    gradient = rng.normal(size=(state.topology.atom_count, 3))
    arguments = (
        state.quaternions,
        state.topology._flat_body_coordinates_bohr,
        state.topology._body_offsets,
        gradient,
    )
    reference_force, reference_torque = rigid_forces_and_torques(*arguments)
    for _ in range(4):
        force, torque = rigid_forces_and_torques(*arguments)
        assert np.array_equal(force, reference_force)
        assert np.array_equal(torque, reference_torque)


def test_native_minimum_site_distance_matches_chunked_reference(monkeypatch):
    _require_native()
    rng = np.random.default_rng(17)
    centers = rng.normal(size=(300, 3))
    sites = rng.normal(size=(73, 3))
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    reference = AdaptiveSolventShells._minimum_site_distance(centers, sites)
    accelerated = minimum_site_distance(centers, sites)
    np.testing.assert_allclose(accelerated, reference, atol=2.0e-15)


def test_auto_backend_uses_compiled_kernels_without_changing_results(monkeypatch):
    _require_native()
    state = _rigid_state()
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    reference = state.atomic_coordinates_bohr()
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")
    accelerated = state.atomic_coordinates_bohr()
    np.testing.assert_allclose(accelerated, reference, atol=3.0e-15, rtol=3.0e-15)
