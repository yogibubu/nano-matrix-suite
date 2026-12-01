from __future__ import annotations

import numpy as np

from matrix_chem import PerceptionNoiseModel, PerceptionNoiseSettings
from matrix_oracle import (
    audit_perception_robustness,
    deterministic_cartesian_perturbations,
    perceive_oracle_state,
)


WATER_NUMBERS = (8, 1, 1)
WATER = np.asarray(
    (
        (0.000000, 0.000000, 0.000000),
        (0.957200, 0.000000, 0.000000),
        (-0.239987, 0.926627, 0.000000),
    ),
    dtype=float,
)


def _settings(amplitude: float = 1.0e-5, count: int = 4) -> PerceptionNoiseSettings:
    return PerceptionNoiseSettings(
        PerceptionNoiseModel(
            category="NUMERICAL",
            representation="BOUND",
            natoms=3,
            amplitude_angstrom=amplitude,
        ),
        perturbation_count=count,
    )


def test_small_declared_noise_is_robust_and_does_not_promote_silently() -> None:
    audit = audit_perception_robustness(
        WATER_NUMBERS,
        WATER,
        _settings(),
        symmetry_decision="RETAIN",
    )
    assert audit.status == "ROBUST"
    assert audit.symmetry_decision == "RETAIN"
    assert all(item.stability_fraction == 1.0 for item in audit.decisions)
    assert "PERSISTENCE_FIELD SINGLE_GEOMETRY_SCORE_UNCHANGED" in audit.diagnostics


def test_state_identity_is_rotation_translation_and_renumbering_invariant() -> None:
    reference = perceive_oracle_state(WATER_NUMBERS, WATER)
    rotation, _remainder = np.linalg.qr(
        np.asarray(((0.2, 0.3, 0.5), (0.7, 0.1, 0.2), (0.1, 0.8, 0.2)))
    )
    rotation[:, 0] *= np.linalg.det(rotation)
    moved = perceive_oracle_state(
        WATER_NUMBERS,
        WATER @ rotation + np.asarray((2.0, -1.0, 0.5)),
    )
    permutation = (2, 0, 1)
    renumbered = perceive_oracle_state(
        tuple(WATER_NUMBERS[index] for index in permutation),
        WATER[list(permutation)],
    )
    assert reference.state_hash == moved.state_hash == renumbered.state_hash
    assert reference.topology_hash == moved.topology_hash == renumbered.topology_hash


def test_symmetric_sigma_points_remove_external_modes_and_respect_frozen_atoms() -> None:
    model = PerceptionNoiseModel(
        category="NUMERICAL",
        representation="SIGMA",
        natoms=3,
        amplitude_angstrom=1.0e-4,
        frozen_atoms=(1,),
    )
    displacements = deterministic_cartesian_perturbations(
        WATER,
        WATER_NUMBERS,
        PerceptionNoiseSettings(model, perturbation_count=6),
    )
    assert len(displacements) == 6
    assert all(np.allclose(item[0], 0.0, atol=1.0e-12) for item in displacements)
    assert all(np.linalg.norm(np.sum(item, axis=0)) < 1.0e-10 for item in displacements)
    assert all(np.allclose(displacements[index], -displacements[index + 3]) for index in range(3))


def test_failed_perturbation_returns_a_diagnostic_certificate() -> None:
    numbers = (1, 1)
    geometry = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0)))
    settings = PerceptionNoiseSettings(
        PerceptionNoiseModel(
            category="NUMERICAL",
            representation="BOUND",
            natoms=2,
            amplitude_angstrom=0.2,
        ),
        perturbation_count=2,
    )
    audit = audit_perception_robustness(
        numbers,
        geometry,
        settings,
        symmetry_decision="RETAIN",
    )
    assert audit.status == "FAILED"
    assert any(item.startswith("FAILED:") for item in audit.sampled_state_hashes)
    assert any(item.startswith("FAILURE ") for item in audit.diagnostics)


def test_parallel_audit_preserves_deterministic_result_order() -> None:
    serial = audit_perception_robustness(
        WATER_NUMBERS,
        WATER,
        _settings(count=6),
        symmetry_decision="RETAIN",
        parallel_workers=1,
    )
    parallel = audit_perception_robustness(
        WATER_NUMBERS,
        WATER,
        _settings(count=6),
        symmetry_decision="RETAIN",
        parallel_workers=2,
    )
    assert serial.status == parallel.status
    assert serial.reference_state_hash == parallel.reference_state_hash
    assert serial.sampled_state_hashes == parallel.sampled_state_hashes
    assert serial.decisions == parallel.decisions
    assert "PARALLEL_WORKERS 2" in parallel.diagnostics
