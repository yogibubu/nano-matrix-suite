import json

import numpy as np
import pytest
from scipy.optimize import minimize

from matrix_sentinel import BasinHoppingStrategy, PointEvaluation, strategy_from_config


def _lennard_jones(flat):
    x = flat.reshape(-1, 3)
    d = x[:, None] - x[None, :]
    r2 = (d**2).sum(-1)
    np.fill_diagonal(r2, np.inf)
    inv6 = r2**-3
    energy = 2.0 * np.sum(inv6**2 - inv6)
    gradient = ((-48 * inv6**2 + 24 * inv6) / r2)[:, :, None] * d
    return energy, gradient.sum(1).ravel()


def _relax(proposal):
    result = minimize(_lennard_jones, np.asarray(proposal.values), jac=True, method="L-BFGS-B")
    return PointEvaluation(proposal.point_id, result.fun, active_variable_values=tuple(result.x))


def _run(strategy, cycles):
    for _ in range(cycles):
        strategy.update([_relax(p) for p in strategy.propose()])


def test_finds_the_lennard_jones_icosahedron_and_resumes():
    config = {
        "strategy": "basin-hopping", "steps": 150, "walkers": 2,
        "temperature_hartree": 0.8, "nearest_neighbor_angstrom": 1.12,
        "energy_resolution_hartree": 1e-3, "rmsd_threshold_angstrom": 0.05,
    }
    first = strategy_from_config(config, np.zeros(39))
    assert isinstance(first, BasinHoppingStrategy)
    _run(first, 20)
    resumed = strategy_from_config(config, np.zeros(39))
    resumed.load_state_dict(json.loads(json.dumps(first.state_dict())))
    _run(first, 131)
    _run(resumed, 131)
    assert first.complete and resumed.complete
    energies = [e for e, _ in first.minima]
    assert abs(min(energies) - (-44.326801)) < 1e-3  # Wales and Doye, LJ13
    assert abs(min(e for e, _ in resumed.minima) - min(energies)) < 1e-6


def test_unevaluated_checkpoint_is_strict_json_and_resumes_pending_proposals():
    strategy = BasinHoppingStrategy(np.zeros(9), walkers=2)
    pending = strategy.propose()
    saved = json.loads(json.dumps(strategy.state_dict(), allow_nan=False))
    assert saved["energies"] == [None, None]
    assert saved["best"] == [None, None]
    resumed = BasinHoppingStrategy(np.zeros(9), walkers=2)
    resumed.load_state_dict(saved)
    assert resumed.propose() == ()  # pending work must not be submitted twice
    xyz = (0., 0., 0., 2.9, 0., 0., 1.45, 2.5, 0.)
    evaluations = [PointEvaluation(p.point_id, -1., active_variable_values=xyz) for p in pending]
    strategy.update(evaluations)
    resumed.update(evaluations)
    assert resumed.propose() == strategy.propose()


@pytest.mark.parametrize("controls", [
    {"walkers": 0.5}, {"walkers": True}, {"walkers": "2"},
    {"steps": 0}, {"steps": 1.5}, {"steps": np.inf},
    {"restart_after": -1}, {"restart_after": 1.5}, {"seed": -1},
    {"temperature_hartree": np.nan}, {"temperature_hartree": np.inf},
    {"nearest_neighbor_angstrom": np.nan}, {"nearest_neighbor_angstrom": 0.},
    {"energy_resolution_hartree": -1.}, {"rmsd_threshold_angstrom": 0.},
])
def test_invalid_basin_hopping_controls_are_rejected(controls):
    with pytest.raises(ValueError):
        BasinHoppingStrategy(np.zeros(9), **controls)
