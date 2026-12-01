from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


_RUNNER_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "zaff_cpcm"
    / "run_tip3p_fb_md.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "matrix_test_tip3p_fb_md", _RUNNER_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_RUNNER = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _RUNNER
_SPEC.loader.exec_module(_RUNNER)


def test_boundary_upgrade_reconstructs_forces_and_restarts_sampling_clock(
    tmp_path: Path,
) -> None:
    waters = np.asarray(
        (
            (
                (0.0, 0.0, 0.0),
                (0.9572, 0.0, 0.0),
                (-0.2399872, 0.927297, 0.0),
            ),
        )
    )
    template = _RUNNER._initialize_state(waters, 298.15, 19)
    stored_state = replace(
        template,
        energy_hartree=-1.25,
        atomic_gradient_hartree_per_bohr=np.ones((3, 3)),
        step=20_000,
        time_atomic=20_000.0,
    )
    stored_configuration = {
        "equilibration_steps": 5_000,
        "production_steps": 20_000,
        "molecular_boundary": _RUNNER.LEGACY_MOLECULAR_BOUNDARY,
        "unchanged_control": 3,
    }
    checkpoint = tmp_path / "replica.npz.partial"
    payload = _RUNNER._checkpoint_payload(
        stored_state,
        [waters],
        [-12.0],
        [298.0],
        [20_000],
        elapsed_seconds=42.0,
        configuration=stored_configuration,
    )
    with checkpoint.open("wb") as stream:
        np.savez(stream, **payload)

    requested_configuration = {
        **stored_configuration,
        "production_steps": 60_000,
        "molecular_boundary": _RUNNER.REFLECTING_MOLECULAR_BOUNDARY,
    }
    with pytest.raises(ValueError, match="configuration differs"):
        _RUNNER._restore_checkpoint(
            checkpoint,
            template,
            requested_configuration,
            allow_production_extension=True,
        )

    state, frames, energies, temperatures, sample_steps, elapsed = (
        _RUNNER._restore_checkpoint(
            checkpoint,
            template,
            requested_configuration,
            allow_production_extension=True,
            allow_reflecting_boundary_upgrade=True,
        )
    )
    np.testing.assert_allclose(state.centers_bohr, stored_state.centers_bohr)
    np.testing.assert_allclose(
        state.linear_velocities_bohr_per_atomic_time,
        stored_state.linear_velocities_bohr_per_atomic_time,
    )
    assert state.energy_hartree is None
    assert state.atomic_gradient_hartree_per_bohr is None
    assert state.step == 0
    assert state.time_atomic == 0.0
    assert frames == []
    assert energies == []
    assert temperatures == []
    assert sample_steps == []
    assert elapsed == 0.0


def test_equilibration_extension_preserves_unpublished_dynamics_state(
    tmp_path: Path,
) -> None:
    waters = np.asarray(
        (
            (
                (0.0, 0.0, 0.0),
                (0.9572, 0.0, 0.0),
                (-0.2399872, 0.927297, 0.0),
            ),
        )
    )
    template = _RUNNER._initialize_state(waters, 298.15, 23)
    stored_state = replace(
        template,
        energy_hartree=-1.5,
        atomic_gradient_hartree_per_bohr=np.full((3, 3), 0.25),
        step=4_000,
        time_atomic=4_000.0,
    )
    stored_configuration = {
        "equilibration_steps": 5_000,
        "production_steps": 60_000,
        "molecular_boundary": _RUNNER.REFLECTING_MOLECULAR_BOUNDARY,
        "unchanged_control": 7,
    }
    checkpoint = tmp_path / "equilibration.npz.partial"
    payload = _RUNNER._checkpoint_payload(
        stored_state,
        [],
        [],
        [],
        [],
        elapsed_seconds=100.0,
        configuration=stored_configuration,
    )
    with checkpoint.open("wb") as stream:
        np.savez(stream, **payload)
    requested = {**stored_configuration, "equilibration_steps": 10_000}

    with pytest.raises(ValueError, match="configuration differs"):
        _RUNNER._restore_checkpoint(checkpoint, template, requested)

    state, frames, energies, temperatures, sample_steps, elapsed = (
        _RUNNER._restore_checkpoint(
            checkpoint,
            template,
            requested,
            allow_equilibration_extension=True,
        )
    )
    assert state.step == 4_000
    assert state.time_atomic == 4_000.0
    assert state.energy_hartree == -1.5
    np.testing.assert_allclose(
        state.atomic_gradient_hartree_per_bohr, 0.25
    )
    assert frames == energies == temperatures == sample_steps == []
    assert elapsed == 100.0


def test_production_truncation_requires_checkpoint_inside_new_endpoint(
    tmp_path: Path,
) -> None:
    waters = np.asarray(
        (
            (
                (0.0, 0.0, 0.0),
                (0.9572, 0.0, 0.0),
                (-0.2399872, 0.927297, 0.0),
            ),
        )
    )
    template = _RUNNER._initialize_state(waters, 298.15, 29)
    stored_state = replace(
        template,
        energy_hartree=-1.75,
        atomic_gradient_hartree_per_bohr=np.zeros((3, 3)),
        step=54_500,
        time_atomic=54_500.0,
    )
    stored_configuration = {
        "equilibration_steps": 10_000,
        "production_steps": 60_000,
        "molecular_boundary": _RUNNER.REFLECTING_MOLECULAR_BOUNDARY,
        "unchanged_control": 11,
    }
    checkpoint = tmp_path / "production.npz.partial"
    payload = _RUNNER._checkpoint_payload(
        stored_state,
        [waters, waters],
        [-12.0, -12.1],
        [298.0, 297.5],
        [54_000, 54_500],
        elapsed_seconds=200.0,
        configuration=stored_configuration,
    )
    with checkpoint.open("wb") as stream:
        np.savez(stream, **payload)
    requested = {**stored_configuration, "production_steps": 50_000}

    with pytest.raises(ValueError, match="configuration differs"):
        _RUNNER._restore_checkpoint(checkpoint, template, requested)

    restored = _RUNNER._restore_checkpoint(
        checkpoint,
        template,
        requested,
        allow_production_truncation=True,
    )
    assert restored[0].step == 54_500
    assert restored[4] == [54_000, 54_500]

    beyond_endpoint = replace(
        stored_state,
        step=60_500,
        time_atomic=60_500.0,
    )
    payload = _RUNNER._checkpoint_payload(
        beyond_endpoint,
        [waters],
        [-12.2],
        [298.2],
        [60_500],
        elapsed_seconds=210.0,
        configuration=stored_configuration,
    )
    with checkpoint.open("wb") as stream:
        np.savez(stream, **payload)
    with pytest.raises(ValueError, match="configuration differs"):
        _RUNNER._restore_checkpoint(
            checkpoint,
            template,
            requested,
            allow_production_truncation=True,
        )
