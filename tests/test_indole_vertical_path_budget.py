import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def load_driver():
    path = Path(__file__).resolve().parents[1]/'examples/indole_mcpdft/run_indole_vertical_path.py'
    spec = importlib.util.spec_from_file_location('indole_vertical_path', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_electronic_budget_survives_restart_and_rejects_unplanned_amplitude(tmp_path):
    module = load_driver()
    class Calculator:
        calls = 0
        def evaluate(self, geometry):
            self.calls += 1
            return SimpleNamespace(energy_hartree=0., gradient_hartree_per_bohr=np.zeros(3))
    calc = Calculator()
    contract = SimpleNamespace(cartesian_direction=[1., 0., 0.],
                               cartesian_masses=[1., 1., 1.], points=[-1., 0., 1.])
    plan = dict(maximum_electronic_gradient_evaluations_per_profile_point=2,
                maximum_electronic_gradient_evaluations_total=3)
    path = tmp_path/'budget.json'
    first = module.BoundedGroundCalculator(calc, np.zeros(3), contract, plan, path)
    first.evaluate([[0., .1, 0.]])
    resumed = module.BoundedGroundCalculator(calc, np.zeros(3), contract, plan, path)
    resumed.evaluate([[0., .2, 0.]])
    with pytest.raises(RuntimeError, match='per-point'):
        resumed.evaluate([[0., .3, 0.]])
    with pytest.raises(ValueError, match='frozen Q'):
        resumed.evaluate([[.5, 0., 0.]])
    resumed.evaluate([[1., 0., 0.]])
    with pytest.raises(RuntimeError, match='total'):
        resumed.evaluate([[-1., 0., 0.]])
    assert calc.calls == 3
