from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "zaff_cpcm" / "run_tip3p_fb_npt.py"
_SPEC = importlib.util.spec_from_file_location(
    "matrix_test_tip3p_fb_npt",
    _SCRIPT,
)
assert _SPEC is not None and _SPEC.loader is not None
_RUNNER = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _RUNNER
_SPEC.loader.exec_module(_RUNNER)


def test_water_density_uses_full_ellipsoid_volume():
    density = _RUNNER._water_density_gram_per_cm3(1100, 33_426.0)

    assert density == pytest.approx(0.98446, rel=2.0e-5)


def test_atmosphere_conversion_is_in_atomic_pressure_units():
    assert _RUNNER.ATMOSPHERE_TO_HARTREE_PER_BOHR3 == pytest.approx(
        3.44397e-9,
        rel=2.0e-6,
    )


def test_surface_tension_conversion_is_in_atomic_area_units():
    assert _RUNNER.MILLNEWTON_PER_METER_TO_HARTREE_PER_BOHR2 == pytest.approx(
        6.42304856e-7,
        rel=2.0e-9,
    )


def test_variable_cell_restart_selects_axes_matched_to_frame(tmp_path):
    path = tmp_path / "npt.npz"
    frames = np.zeros((2, 3, 3, 3))
    frames[1] = 2.0
    axes = np.asarray(((4.0, 3.0, 2.0), (5.0, 4.0, 3.0)))
    np.savez_compressed(
        path,
        frames_angstrom=frames,
        axes_samples_angstrom=axes,
        sample_volume_move=np.asarray((10, 20)),
    )

    frame, selected_axes, source_move = _RUNNER._load_initial_archive_frame(
        path,
        -1,
    )

    np.testing.assert_allclose(frame, 2.0)
    np.testing.assert_allclose(selected_axes, axes[1])
    assert source_move == 20


def test_terminal_npt_restart_preserves_momenta_and_rng(tmp_path):
    from matrix_mifune import (
        HomotheticEllipsoidState,
        RigidBodyState,
        rigid_body_restart_payload,
    )

    path = tmp_path / "npt.npz"
    state_rng = np.random.default_rng(8).bit_generator.state
    template = RigidBodyState.from_body_geometries(
        (np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))),),
        (np.ones(3),),
        linear_velocities_bohr_per_atomic_time=np.full((1, 3), 0.25),
        angular_momenta_atomic=np.full((1, 3), 0.5),
        rng_state=state_rng,
    )
    cell = HomotheticEllipsoidState.from_axes(np.full(3, 4.0), seed=9)
    np.savez_compressed(
        path,
        **rigid_body_restart_payload(template, prefix="terminal_"),
        terminal_cell_center_bohr=cell.center_bohr,
        terminal_cell_semiaxes_bohr=cell.semiaxes_bohr,
        terminal_cell_rng_json=_RUNNER.json.dumps(cell.rng_state, sort_keys=True),
    )

    restored = _RUNNER._load_terminal_restart(path)

    assert restored is not None
    state, restored_cell = restored
    np.testing.assert_allclose(state.centers_bohr, template.centers_bohr)
    np.testing.assert_allclose(
        state.linear_velocities_bohr_per_atomic_time,
        0.25,
    )
    np.testing.assert_allclose(state.angular_momenta_atomic, 0.5)
    assert state.rng_state == state_rng
    assert restored_cell.rng_state == cell.rng_state


def test_terminal_npt_restart_rejects_legacy_quaternion_without_topology(
    tmp_path,
):
    path = tmp_path / "legacy.npz"
    np.savez_compressed(
        path,
        terminal_centers_bohr=np.asarray(((1.0, 0.0, 0.0),)),
        terminal_quaternions=np.asarray(((1.0, 0.0, 0.0, 0.0),)),
        terminal_cell_center_bohr=np.zeros(3),
        terminal_cell_semiaxes_bohr=np.full(3, 4.0),
        terminal_cell_rng_json=_RUNNER.json.dumps(
            np.random.default_rng(9).bit_generator.state,
            sort_keys=True,
        ),
    )
    with pytest.raises(ValueError, match="body-fixed topology"):
        _RUNNER._load_terminal_restart(path)
