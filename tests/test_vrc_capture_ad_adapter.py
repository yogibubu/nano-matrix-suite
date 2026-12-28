"""The reference field adapter obeys BANE's Cartesian units contract."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip('torch')
path = Path(__file__).resolve().parents[1]/'docs/papers/vrc_tst/revised_marked/trajectories_20261209/ad_capture_field.py'
spec = importlib.util.spec_from_file_location('reference_capture_ad', path)
adapter = importlib.util.module_from_spec(spec); spec.loader.exec_module(adapter)


def test_cartesian_adapter_and_direct_bohr_gradient_use_the_same_chain_rule():
    from scipy.constants import physical_constants
    from matrix_kinetics.vrc_dynamics import recrossing_evaluator
    potential = object.__new__(adapter.AutogradCaptureForces)
    potential.owner = lambda x: (x*x).sum(dim=(1, 2))
    potential.single_geometry_owner = None
    xyz = np.array([[1., 2., 3.], [-2., 1., .5]])
    bohr = physical_constants['Bohr radius'][0]*1.e10
    direct = potential.energy_gradient(xyz)
    bridged = recrossing_evaluator(potential).energy_gradient(xyz)
    np.testing.assert_array_equal(direct.gradient_hartree_per_bohr, bridged.gradient_hartree_per_bohr)
    np.testing.assert_allclose(bridged.gradient_hartree_per_bohr, 2*xyz*bohr**2, rtol=2e-15)
    assert bridged.energy_hartree == pytest.approx(np.sum((xyz*bohr)**2), rel=2e-15)
