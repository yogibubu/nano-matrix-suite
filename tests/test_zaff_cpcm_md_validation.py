from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "zaff_cpcm"
    / "validate_tip3p_fb_md.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "matrix_test_tip3p_fb_md_validation",
    _SCRIPT,
)
assert _SPEC is not None and _SPEC.loader is not None
_VALIDATOR = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _VALIDATOR
_SPEC.loader.exec_module(_VALIDATOR)


def test_load_archive_frame_resolves_negative_index_and_step(tmp_path: Path):
    frames = np.arange(2 * 4 * 3 * 3, dtype=float).reshape(2, 4, 3, 3)
    archive = tmp_path / "trajectory.npz"
    np.savez(
        archive,
        frames_angstrom=frames,
        axes_angstrom=np.asarray((21.0, 20.0, 19.0)),
        sample_steps=np.asarray((10_050, 10_100)),
    )

    waters, axes, source_step = _VALIDATOR._load_archive_frame(archive, -1)

    np.testing.assert_array_equal(waters, frames[-1])
    np.testing.assert_array_equal(axes, (21.0, 20.0, 19.0))
    assert source_step == 10_100


def test_load_archive_frame_rejects_malformed_coordinates(tmp_path: Path):
    archive = tmp_path / "trajectory.npz"
    np.savez(
        archive,
        frames_angstrom=np.zeros((2, 9, 3)),
        axes_angstrom=np.ones(3),
    )

    with pytest.raises(ValueError, match="shape"):
        _VALIDATOR._load_archive_frame(archive, 0)


def test_temperature_components_separate_translation_and_rotation():
    thermal = 3 * 5 * _VALIDATOR.KB_HARTREE_PER_KELVIN / 2
    translation, rotation = _VALIDATOR._temperature_components(
        np.asarray((thermal, thermal)),
        np.asarray((2 * thermal, 2 * thermal)),
        5,
    )

    assert translation == pytest.approx(1.0)
    assert rotation == pytest.approx(2.0)
