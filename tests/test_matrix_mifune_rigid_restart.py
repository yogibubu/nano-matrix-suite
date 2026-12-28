from __future__ import annotations

import json

import numpy as np
import pytest

from matrix_mifune import (
    AnalyticEvaluation,
    RigidBodyState,
    rigid_body_restart_payload,
    rigid_body_state_from_restart,
    validate_rigid_body_restart,
)


class _HarmonicEvaluator:
    def __init__(self, scale: float = 0.2) -> None:
        self.scale = float(scale)

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        return AnalyticEvaluation(
            0.5 * self.scale * float(np.sum(coordinates**2)),
            self.scale * coordinates,
        )


def _state() -> RigidBodyState:
    geometries = (
        np.asarray(((-0.8, 0.1, 0.0), (0.3, -0.2, 0.4), (0.6, 0.2, -0.1))),
        np.asarray(((2.0, 0.0, 0.0), (2.4, 0.7, -0.2))),
    )
    state = RigidBodyState.from_body_geometries(
        geometries,
        (np.asarray((12.0, 1.0, 2.0)), np.asarray((14.0, 3.0))),
        linear_velocities_bohr_per_atomic_time=np.asarray(
            ((0.01, -0.02, 0.03), (-0.01, 0.04, 0.02))
        ),
        angular_momenta_atomic=np.asarray(
            ((0.2, -0.1, 0.3), (0.1, 0.4, -0.2))
        ),
        rng_state=np.random.default_rng(91).bit_generator.state,
    )
    evaluation = _HarmonicEvaluator().energy_gradient(
        state.atomic_coordinates_bohr()
    )
    return RigidBodyState(
        **{
            **state.__dict__,
            "energy_hartree": evaluation.energy_hartree,
            "atomic_gradient_hartree_per_bohr": (
                evaluation.gradient_hartree_per_bohr
            ),
            "step": 17,
            "time_atomic": 4.5,
        }
    )


def test_portable_rigid_restart_owns_topology_and_coordinate_witness(tmp_path):
    state = _state()
    path = tmp_path / "restart.npz"
    np.savez_compressed(path, **rigid_body_restart_payload(state, prefix="final_"))
    with np.load(path, allow_pickle=False) as archive:
        restored = rigid_body_state_from_restart(archive, prefix="final_")
    np.testing.assert_array_equal(
        restored.atomic_coordinates_bohr(),
        state.atomic_coordinates_bohr(),
    )
    np.testing.assert_array_equal(
        restored.linear_velocities_bohr_per_atomic_time,
        state.linear_velocities_bohr_per_atomic_time,
    )
    assert restored.topology.state_dict() == state.topology.state_dict()
    assert restored.rng_state == state.rng_state


def test_portable_rigid_restart_rejects_quaternion_topology_mismatch():
    state = _state()
    payload = rigid_body_restart_payload(state)
    encoded = json.loads(str(payload["state_json"]))
    encoded["quaternions"][0] = [1.0, 0.0, 0.0, 0.0]
    payload["state_json"] = json.dumps(encoded)
    with pytest.raises(ValueError, match="coordinate witness"):
        rigid_body_state_from_restart(payload)


def test_rigid_restart_validation_rejects_changed_hamiltonian():
    state = _state()
    validated = validate_rigid_body_restart(state, _HarmonicEvaluator())
    assert validated.energy_hartree == state.energy_hartree
    with pytest.raises(ValueError, match="active Hamiltonian"):
        validate_rigid_body_restart(state, _HarmonicEvaluator(scale=0.21))


def test_serialized_canonical_orientations_are_bitwise_idempotent():
    state = _state()
    for _ in range(5):
        restored = RigidBodyState.from_state_dict(json.loads(json.dumps(state.state_dict())))
        np.testing.assert_array_equal(restored.quaternions, state.quaternions)
        np.testing.assert_array_equal(restored.atomic_coordinates_bohr(), state.atomic_coordinates_bohr())
        state = restored
