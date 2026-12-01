from __future__ import annotations

import pytest

from matrix_oracle import (
    HysteresisCalibrationTrajectory,
    HysteresisPolicy,
    PerceptionTracker,
    TemporalDecisionEvidence,
    calibrate_hysteresis_policy,
)


def _evidence(score: float) -> TemporalDecisionEvidence:
    return TemporalDecisionEvidence(
        decision_id="AUXILIARY_CONTACT:H1...O4",
        family="AUXILIARY_CONTACT",
        score=score,
        components=(("CONFIDENCE", score), ("RHO_VDW", 0.9)),
        provider="ORACLE_HYDROGEN_BOND_VDW_DIRECTIONAL",
        provider_version="1",
    )


def test_contact_hysteresis_prevents_frame_by_frame_chatter() -> None:
    policy = HysteresisPolicy("AUXILIARY_CONTACT", 0.75, 0.45, 3, 3)
    tracker = PerceptionTracker(
        (policy,),
        initial_states={"AUXILIARY_CONTACT:H1...O4": "ABSENT"},
    )
    emitted = []
    for score in (0.76, 0.70, 0.78, 0.79, 0.80, 0.60, 0.44, 0.50, 0.43, 0.42, 0.41):
        emitted.extend(tracker.update((_evidence(score),)))
    assert [(item.previous_state, item.new_state) for item in emitted] == [
        ("ABSENT", "PRESENT"),
        ("PRESENT", "ABSENT"),
    ]
    assert emitted[0].frame_index == 4
    assert emitted[1].frame_index == 10
    assert tracker.snapshot().active_states == (("AUXILIARY_CONTACT:H1...O4", "ABSENT"),)


def test_missing_contact_must_persist_before_release() -> None:
    tracker = PerceptionTracker(
        (HysteresisPolicy("AUXILIARY_CONTACT", 0.75, 0.45, 2, 2),),
        initial_states={"AUXILIARY_CONTACT:H1...O4": "PRESENT"},
    )
    assert tracker.update(()) == ()
    events = tracker.update(())
    assert len(events) == 1
    assert events[0].reason == "EXIT_PERSISTED"


def test_new_temporal_decision_requires_an_explicit_initial_policy() -> None:
    tracker = PerceptionTracker(
        (HysteresisPolicy("AUXILIARY_CONTACT", 0.75, 0.45, 2, 2),),
        initial_states={},
    )
    with pytest.raises(ValueError, match="explicit initial"):
        tracker.update((_evidence(0.9),))


def test_hysteresis_cannot_use_the_same_entry_and_exit_threshold() -> None:
    with pytest.raises(ValueError, match="must exceed"):
        HysteresisPolicy("AUXILIARY_CONTACT", 0.5, 0.5, 2, 2)


def test_hysteresis_calibration_uses_ordered_trajectories_and_penalizes_chatter() -> None:
    family = "AUXILIARY_CONTACT"
    trajectories = (
        HysteresisCalibrationTrajectory(
            scores=(0.30, 0.82, 0.40, 0.79, 0.35, 0.30),
            expected_states=("ABSENT",) * 6,
            initial_state="ABSENT",
        ),
        HysteresisCalibrationTrajectory(
            scores=(0.30, 0.35, 0.40, 0.82, 0.84, 0.86, 0.88, 0.90),
            expected_states=("ABSENT", "ABSENT", "ABSENT", "PRESENT", "PRESENT", "PRESENT", "PRESENT", "PRESENT"),
            initial_state="ABSENT",
        ),
    )
    candidates = (
        HysteresisPolicy(family, 0.75, 0.45, 1, 1),
        HysteresisPolicy(family, 0.75, 0.45, 3, 3),
    )
    calibration = calibrate_hysteresis_policy(family, trajectories, candidates)
    assert calibration.policy.entry_window == 3
    assert calibration.chatter_rate == 0.0
    assert calibration.trajectory_count == 2
