from __future__ import annotations

import numpy as np
import pytest

from matrix_trinity import CurvilinearIsotopologueState, curvilinear_qcent_from_sonic_state


def _sonic_state() -> tuple[np.ndarray, CurvilinearIsotopologueState]:
    xyz = np.array([
        [0.0, 0.0, 0.0], [0.0, 0.74, 0.58], [0.0, -0.74, 0.58],
    ])
    raw = np.zeros((9, 3))
    raw[4, 0] = raw[7, 1] = raw[5, 2] = 1.0
    modes, _ = np.linalg.qr(raw)
    state = CurvilinearIsotopologueState(
        label="water", substitutions={}, masses_amu=np.array([16.0, 1.0, 1.0]),
        frequencies_cm1=np.array([1600.0, 3650.0, 3750.0]),
        modes_mw=modes.T.reshape((3, 3, 3)),
    )
    return xyz, state


def test_sonic_qcent_is_invariant_to_lab_translation_and_rotation() -> None:
    xyz, state = _sonic_state()
    baseline = curvilinear_qcent_from_sonic_state(xyz, state)
    angle = 0.53
    rotation = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotated = CurvilinearIsotopologueState(
        label=state.label, substitutions=state.substitutions,
        masses_amu=state.masses_amu,
        frequencies_cm1=state.frequencies_cm1,
        modes_mw=state.modes_mw @ rotation,
    )
    changed = curvilinear_qcent_from_sonic_state(
        xyz @ rotation + np.array([2.0, -1.0, 0.7]), rotated,
    )
    assert np.linalg.norm(baseline.QA_MHz) > 0
    assert changed.QA_MHz == pytest.approx(baseline.QA_MHz, rel=1e-9, abs=1e-9)
    assert changed.QS_MHz == pytest.approx(baseline.QS_MHz, rel=1e-9, abs=1e-9)


def test_sonic_qcent_rejects_unscaled_gf_modes() -> None:
    xyz, state = _sonic_state()
    invalid = CurvilinearIsotopologueState(
        label=state.label, substitutions={}, masses_amu=state.masses_amu,
        frequencies_cm1=state.frequencies_cm1,
        modes_mw=2 * state.modes_mw,
    )
    with pytest.raises(ValueError, match="orthonormal mass-weighted GF modes"):
        curvilinear_qcent_from_sonic_state(xyz, invalid)
