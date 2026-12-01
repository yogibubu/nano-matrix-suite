"""O--O VPT2 elimination in the periodic H2O2 control."""

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/pdvci/molecular"))

from h2o2_oo_vpt2 import curvilinear_vpt2_ground, morse_vpt2_ground, run  # noqa: E402
from matrix_trinity.torsional_dvr import AMU_TO_ELECTRON_MASS  # noqa: E402


def test_quartic_first_and_cubic_second_reproduce_morse_ground_level():
    depth, alpha, metric = 0.2, 1.5, 1.0
    f2 = 2 * depth * alpha**2
    f3 = -6 * depth * alpha**3
    f4 = 14 * depth * alpha**4
    omega = np.sqrt(metric * f2 / AMU_TO_ELECTRON_MASS)
    exact = omega / 2 - omega**2 / (16 * depth)
    np.testing.assert_allclose(morse_vpt2_ground(f2, f3, f4, metric),
                               exact, atol=1e-14, rtol=0)
    np.testing.assert_allclose(curvilinear_vpt2_ground(f2, f3, f4, metric, 0, 0),
                               exact, atol=1e-14, rtol=0)


def test_stretch_elimination_keeps_only_torsion_variational():
    coarse, fine = run(grid_count=64), run(grid_count=128)
    assert coarse["variational_coordinates"] == ["periodic torsion"]
    assert coarse["reflection_residual_cm"] < 1e-6
    assert abs(coarse["splitting_cm"] - fine["splitting_cm"]) < 1e-5
    assert 25.6 < fine["splitting_cm"] < 25.8
