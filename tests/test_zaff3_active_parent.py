"""Zero partition contributions may be skipped without changing E/G/H."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.mark.parametrize('derivative', [0, 1, 2])
def test_parent_is_evaluated_when_any_weight_derivative_is_nonzero(monkeypatch, derivative):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
    from rebuild_zaff3_reactive_surfaces import ActiveParent
    weights = [np.zeros(1), np.zeros((1, 3)), np.zeros((1, 3, 3))]
    weights[derivative].flat[0] = 1.
    jet = SimpleNamespace(values=weights[0], gradients_per_bohr=weights[1], hessians_per_bohr2=weights[2])
    point = object()
    field = ActiveParent(lambda x: point, 0, lambda x: jet)
    assert field(np.zeros((1, 3))) is point


def test_parent_with_zero_complete_two_jet_is_not_evaluated(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
    from rebuild_zaff3_reactive_surfaces import ActiveParent
    def unused(x):
        raise AssertionError('zero-weight parent must not be evaluated')
    jet = SimpleNamespace(values=np.zeros(1), gradients_per_bohr=np.zeros((1, 3)),
                          hessians_per_bohr2=np.zeros((1, 3, 3)))
    point = ActiveParent(unused, 0, lambda x: jet)(np.zeros((1, 3)))
    assert point.energy_hartree == 0.
    np.testing.assert_array_equal(point.gradient_hartree_per_bohr, np.zeros(3))
    np.testing.assert_array_equal(point.hessian_hartree_per_bohr2, np.zeros((3, 3)))
