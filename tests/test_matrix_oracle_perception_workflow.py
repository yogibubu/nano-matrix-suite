from __future__ import annotations

from dataclasses import replace

import numpy as np

from matrix_chem import PerceptionNoiseModel, PerceptionNoiseSettings
from matrix_oracle import (
    PerceptionBasinPolicy,
    PerceptionWorkflow,
    audit_perception_robustness,
    perceive_oracle_state,
)


NUMBERS = (8, 1, 1)
GEOMETRY = np.asarray(
    ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239987, 0.926627, 0.0))
)


def _state_and_audit():
    state = perceive_oracle_state(NUMBERS, GEOMETRY)
    settings = PerceptionNoiseSettings(
        PerceptionNoiseModel(
            "NUMERICAL", "BOUND", 3, amplitude_angstrom=1.0e-5
        ),
        perturbation_count=2,
    )
    audit = audit_perception_robustness(
        NUMBERS, GEOMETRY, settings, symmetry_decision="RETAIN"
    )
    return state, audit


def test_handoff_is_proposed_then_requires_explicit_freeze() -> None:
    state, audit = _state_and_audit()
    workflow = PerceptionWorkflow(PerceptionBasinPolicy(handoff_window=3))
    for _index in range(3):
        snapshot = workflow.observe(state, audit=audit)
    assert snapshot.status == "PROPOSED"
    assert snapshot.exploration_group == "C1"
    assert snapshot.instantaneous_proposed_group == "C2v"
    assert snapshot.frozen_handoff is None
    handoff = workflow.accept_handoff(
        symmetry_decision="RETAIN", contract_hash="c" * 64
    )
    assert handoff.accepted_group == state.strict_group
    assert workflow.snapshot().status == "FROZEN_EXPLOITATION"


def test_transient_change_does_not_stop_a_frozen_basin() -> None:
    state, audit = _state_and_audit()
    workflow = PerceptionWorkflow(
        PerceptionBasinPolicy(handoff_window=2, persistent_change_window=2)
    )
    workflow.observe(state, audit=audit)
    workflow.observe(state, audit=audit)
    workflow.accept_handoff(symmetry_decision="RETAIN", contract_hash="c" * 64)
    changed = replace(
        state,
        topology_hash="changed-once",
        state_hash="changed-state-once",
    )
    assert workflow.observe(changed).status == "FROZEN_EXPLOITATION"
    recovered = workflow.observe(state)
    assert recovered.status == "FROZEN_EXPLOITATION"
    assert recovered.persistent_change_frames == 0


def test_persistent_structural_change_stops_and_returns_explicitly() -> None:
    state, audit = _state_and_audit()
    workflow = PerceptionWorkflow(
        PerceptionBasinPolicy(handoff_window=2, persistent_change_window=2)
    )
    workflow.observe(state, audit=audit)
    workflow.observe(state, audit=audit)
    workflow.accept_handoff(symmetry_decision="RETAIN", contract_hash="c" * 64)
    changed = replace(
        state,
        topology_hash="persistently-changed",
        state_hash="persistently-changed-state",
        fragment_signatures=("NEW_FRAGMENT_PARTITION",),
    )
    workflow.observe(changed)
    stopped = workflow.observe(changed)
    assert stopped.status == "STOP_ON_TOPOLOGY_CHANGE"
    assert stopped.frozen_handoff is not None
    returned = workflow.return_to_exploration()
    assert returned.status == "EXPLORATION"
    assert returned.frozen_handoff is None
