from __future__ import annotations

import numpy as np
import pytest

from matrix_architect import (
    DynamicCenterPairList,
    DynamicMolecularFMM,
    audit_accelerated_reference,
    audit_incremental_state,
)


def _waters(count: int, seed: int = 81) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-18.0, 18.0, size=(count, 3))
    reference = np.asarray(
        ((0.0, 0.0, 0.0), (0.757, 0.586, 0.0), (-0.757, 0.586, 0.0))
    )
    return centers[:, None, :] + reference, np.asarray((-0.84844, 0.42422, 0.42422))


def _direct_interaction(
    coordinates: np.ndarray,
    charges: np.ndarray,
    molecule: np.ndarray,
    excluded: int,
) -> float:
    other = np.concatenate((coordinates[:excluded], coordinates[excluded + 1 :]))
    distance = np.linalg.norm(
        molecule[:, None, :] - other.reshape(1, -1, 3),
        axis=2,
    )
    return float(
        np.sum(charges[:, None] * np.tile(charges, len(other))[None, :] / distance)
    )


def test_dynamic_fmm_move_differences_match_direct_and_survive_updates():
    coordinates, charges = _waters(320)
    engine = DynamicMolecularFMM(
        coordinates,
        charges,
        expansion_order=4,
        opening_angle=0.18,
        leaf_size=12,
    )
    rng = np.random.default_rng(92)
    coulomb_kcal_angstrom = 332.063713299
    errors = []
    for step in range(80):
        group = step % len(coordinates)
        old = coordinates[group].copy()
        candidate = old + rng.normal(0.0, 0.06, size=(1, 3))
        accelerated_delta = engine.interaction_energy(
            candidate, group
        ) - engine.interaction_energy(old, group)
        direct_delta = _direct_interaction(
            coordinates, charges, candidate, group
        ) - _direct_interaction(coordinates, charges, old, group)
        errors.append(coulomb_kcal_angstrom * (accelerated_delta - direct_delta))
        engine.update_group(group, candidate)
        coordinates[group] = candidate
    assert max(abs(np.asarray(errors))) < 5.0e-3
    assert engine.local_update_count + engine.rebuild_count > 1


def test_dynamic_fmm_gradient_is_analytic_and_matches_direct_reference():
    coordinates, charges = _waters(320, seed=86)
    engine = DynamicMolecularFMM(
        coordinates,
        charges,
        expansion_order=4,
        opening_angle=0.18,
        leaf_size=12,
    )
    group = 73
    molecule = coordinates[group].copy()
    energy, gradient = engine.interaction_energy_gradient(molecule, group)
    direction = np.asarray(
        ((0.03, -0.02, 0.01), (-0.01, 0.02, 0.04), (0.02, 0.01, -0.03))
    )
    step = 2.0e-5
    finite_difference = (
        engine.interaction_energy(molecule + step * direction, group)
        - engine.interaction_energy(molecule - step * direction, group)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        energy,
        engine.interaction_energy(molecule, group),
        atol=3.0e-16,
    )
    np.testing.assert_allclose(
        np.sum(gradient * direction),
        finite_difference,
        atol=2.0e-10,
        rtol=2.0e-8,
    )

    other = np.concatenate((coordinates[:group], coordinates[group + 1 :]))
    displacement = molecule[:, None, :] - other.reshape(1, -1, 3)
    distance = np.linalg.norm(displacement, axis=2)
    direct_gradient = -np.sum(
        charges[:, None, None]
        * np.tile(charges, len(other))[None, :, None]
        * displacement
        / distance[:, :, None] ** 3,
        axis=1,
    )
    np.testing.assert_allclose(gradient, direct_gradient, atol=2.0e-5, rtol=2.0e-3)


def test_dynamic_center_pair_list_never_misses_a_cutoff_neighbor():
    coordinates, _charges = _waters(180, seed=83)
    centers = coordinates[:, 0].copy()
    cutoff = 6.0
    pair_list = DynamicCenterPairList(centers, cutoff=cutoff)
    rng = np.random.default_rng(84)
    for step in range(100):
        group = step % len(centers)
        centers[group] += rng.normal(0.0, 0.8, 3)
        pair_list.update_group(group, centers[group])
        trial = centers[group] + rng.normal(0.0, 0.4, 3)
        candidates = set(
            pair_list.candidates(trial, excluded_group=group).tolist()
        )
        exact = set(
            np.flatnonzero(np.linalg.norm(centers - trial, axis=1) < cutoff).tolist()
        )
        exact.discard(group)
        assert exact <= candidates


def test_shared_acceleration_audit_is_fail_closed_and_reports_timing():
    values = np.arange(12, dtype=float).reshape(4, 3)
    audit = audit_accelerated_reference(
        lambda: values + 1.0e-9,
        lambda: values,
        maximum_error=2.0e-9,
        repeats=2,
        unit="kcal/mol",
    )
    assert audit.sample_count == 12
    assert audit.maximum_absolute_error < 2.0e-9
    assert audit.accelerated_seconds >= 0.0
    assert audit.reference_seconds >= 0.0
    assert audit.as_dict()["unit"] == "kcal/mol"

    with pytest.raises(RuntimeError, match="direct-reference"):
        audit_accelerated_reference(
            lambda: values + 1.0e-3,
            lambda: values,
            maximum_error=1.0e-6,
            repeats=1,
        )


def test_shared_incremental_state_audit_resynchronizes_only_after_validation():
    restored: list[np.ndarray] = []
    audit = audit_incremental_state(
        np.asarray([1.0, 2.0 + 1.0e-13]),
        np.asarray([1.0, 2.0]),
        maximum_relative_error=1.0e-12,
        resynchronize=restored.append,
        unit="modal moment",
    )
    assert audit.resynchronized
    np.testing.assert_array_equal(restored[0], [1.0, 2.0])

    with pytest.raises(RuntimeError, match="relative consistency"):
        audit_incremental_state(
            np.asarray([1.1]),
            np.asarray([1.0]),
            maximum_relative_error=1.0e-3,
        )
