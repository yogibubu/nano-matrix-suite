from __future__ import annotations

import numpy as np
import pytest

from matrix_chem import (
    PerceptionHistory,
    PerceptionNoiseModel,
    PerceptionNoiseSettings,
    PerceptionTransitionEvent,
    perception_contract_sha256,
    perception_history_fingerprint,
)


def test_numerical_noise_cannot_be_mislabeled_as_thermal() -> None:
    numerical = PerceptionNoiseModel(
        category="NUMERICAL",
        representation="SIGMA",
        natoms=3,
        amplitude_angstrom=1.0e-3,
    )
    assert numerical.temperature_kelvin is None
    with pytest.raises(ValueError, match="thermal.*covariance"):
        PerceptionNoiseModel(
            category="THERMAL",
            representation="SIGMA",
            natoms=3,
            amplitude_angstrom=1.0e-3,
            temperature_kelvin=298.15,
            electronic_method="PBE0",
            basis="def2-SVP",
            external_mode_treatment="PROJECTED",
        )


def test_physical_thermal_covariance_requires_complete_provenance() -> None:
    covariance = tuple(tuple(float(value) for value in row) for row in np.eye(6) * 1.0e-6)
    thermal = PerceptionNoiseModel(
        category="THERMAL",
        representation="COVARIANCE",
        natoms=2,
        covariance_angstrom2=covariance,
        covariance_origin="MASS_WEIGHTED_HESSIAN_NORMAL_MODES",
        temperature_kelvin=300.0,
        electronic_method="PBE0-D3BJ",
        basis="def2-SVP",
        external_mode_treatment="TRANSLATIONS_AND_ROTATIONS_REMOVED",
    )
    settings = PerceptionNoiseSettings(thermal, perturbation_count=12)
    assert settings.model.category == "THERMAL"
    assert len(perception_contract_sha256(settings)) == 64


def test_seed_is_mandatory_only_for_pseudorandom_audit() -> None:
    model = PerceptionNoiseModel(
        category="NUMERICAL",
        representation="BOUND",
        natoms=1,
        amplitude_angstrom=2.0e-4,
    )
    PerceptionNoiseSettings(model, scheme="SYMMETRIC_SIGMA_POINTS")
    with pytest.raises(ValueError, match="seed"):
        PerceptionNoiseSettings(model, scheme="SEEDED_PSEUDORANDOM")


def test_history_fingerprint_detects_mutation() -> None:
    event = PerceptionTransitionEvent(
        frame_index=4,
        time_value=None,
        decision_id="CONTACT:1-4",
        family="HYDROGEN_BOND",
        previous_state="ABSENT",
        new_state="PRESENT",
        reason="ENTRY_PERSISTED",
        evidence_score=0.84,
        threshold_name="CONFIDENCE_ENTRY",
        threshold_value=0.75,
        persistence_count=3,
        provider="ORACLE_HYDROGEN_BOND_VDW_DIRECTIONAL",
        provider_version="1",
    )
    active = (("CONTACT:1-4", "PRESENT"),)
    entries = (("CONTACT:1-4", 0),)
    exits = (("CONTACT:1-4", 0),)
    fingerprint = perception_history_fingerprint(5, active, entries, exits, (event,))
    history = PerceptionHistory(5, active, entries, exits, (event,), fingerprint)
    assert history.fingerprint == fingerprint
    with pytest.raises(ValueError, match="fingerprint"):
        PerceptionHistory(6, active, entries, exits, (event,), fingerprint)
