import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('energy_fixture',Path(__file__).with_name('test_native_energy_plan.py'))
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan

@pytest.mark.parametrize('workers',[1,2,4])
def test_threaded_point_algebra_is_bitwise_identical(workers):
    plan=CompiledNativeEnergyPlan(fixture._field())
    base=np.array([[0.,0,0],[1.4,0,0],[2.6,.3,0],[3.9,0,.2]])
    xyz=base+np.random.default_rng(91).normal(size=(31,4,3))*.1
    np.testing.assert_array_equal(plan.energies(xyz),plan.energies(xyz,workers=workers))
    np.testing.assert_array_equal(plan.energies(xyz[:1]),plan.energies(xyz[:1],workers=workers))

@pytest.mark.parametrize('workers',[True,0,-1,1.5])
def test_invalid_workers_rejected(workers):
    plan=CompiledNativeEnergyPlan(fixture._field())
    with pytest.raises(ValueError):plan.energies(np.zeros((0,4,3)),workers=workers)
