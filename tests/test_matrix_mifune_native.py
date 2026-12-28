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
    rigid_advance_orientations,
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


def test_native_midpoint_retains_scalar_map_and_frozen_bodies():
    _require_native()
    from matrix_mifune.rigid import _advance_orientation

    rng = np.random.default_rng(433)
    q = rng.normal(size=(320, 4))
    momenta = rng.normal(size=(320, 3))
    inertia = rng.uniform(1., 3., size=(320, 3))
    inertia[::3, 0] = 0.  # Linear and monatomic rotation masks are supported.
    inertia[::5] = 0.
    mobile = np.arange(320) % 7 != 0
    result = rigid_advance_orientations(q, momenta, inertia, mobile, .07)
    expected = q.copy()
    for i in np.flatnonzero(mobile):
        expected[i] = _advance_orientation(q[i], momenta[i], inertia[i], .07)
    np.testing.assert_allclose(result, expected, atol=8.e-16, rtol=8.e-16)
    np.testing.assert_array_equal(result[~mobile], q[~mobile])
    np.testing.assert_array_equal(result, rigid_advance_orientations(q, momenta, inertia, mobile, .07))


def test_native_wall_drift_retains_events_and_elastic_impulses(monkeypatch):
    _require_native()
    from matrix_mifune import RigidBodyEllipsoidalReflectingBoundary

    state = _rigid_state()
    centers = np.zeros_like(state.centers_bohr)
    # Start just inside the wall; use a resolved, modest-speed impact.
    for i, body in enumerate(state.topology.body_coordinates_bohr):
        from matrix_mifune import quaternion_rotation_matrix
        relative = body @ quaternion_rotation_matrix(state.quaternions[i]).T
        lo, hi = 0., 6.
        for _ in range(60):
            mid = (lo + hi) / 2
            if np.max(np.linalg.norm((relative + [mid, 0., 0.]) / 6., axis=1)) < .9999:
                lo = mid
            else:
                hi = mid
        centers[i, 0] = lo
    velocities = np.zeros_like(centers)
    velocities[:, 0] = .02
    momenta = np.zeros_like(centers)
    args = (state.topology, centers, state.quaternions, velocities, momenta,
            state.mobile_bodies, 1.)
    monkeypatch.setenv('MATRIX_NUMERICAL_BACKEND', 'python')
    reference_wall = RigidBodyEllipsoidalReflectingBoundary(np.zeros(3), np.array([6., 6., 6.]))
    reference = reference_wall.drift(*args)
    monkeypatch.setenv('MATRIX_NUMERICAL_BACKEND', 'compiled')
    compiled_wall = RigidBodyEllipsoidalReflectingBoundary(np.zeros(3), np.array([6., 6., 6.]))
    result = compiled_wall.drift(*args)
    assert reference_wall.collision_count > 0
    assert compiled_wall.collision_count == reference_wall.collision_count
    for a, b in zip(result, reference):
        np.testing.assert_allclose(a, b, atol=3.e-14, rtol=3.e-14)


def test_rigid_water_forces_do_not_depend_on_neighbor_cache_history():
    _require_native()
    from matrix_mifune.zaff_water import Tip3pFbMifuneEvaluator
    axes=np.array([20.,19.,18.])
    cached=Tip3pFbMifuneEvaluator(9,axes,require_fmm_for_large_systems=False)
    fresh=Tip3pFbMifuneEvaluator(9,axes,require_fmm_for_large_systems=False)
    xyz=np.vstack([cached.reference_geometry_bohr+[x,y,0.]
                   for x in [-6.,-.01,6.] for y in [-6.,0.,6.]])
    cached.energy_gradient(xyz)
    moved=xyz.copy();moved[9:18,0]+=.02
    old=cached.energy_gradient(moved);new=fresh.energy_gradient(moved)
    assert old.energy_hartree==new.energy_hartree
    np.testing.assert_array_equal(old.gradient_hartree_per_bohr,new.gradient_hartree_per_bohr)
