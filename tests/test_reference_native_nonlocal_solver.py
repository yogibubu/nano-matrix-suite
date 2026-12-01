"""Independent small controls for the conditioned native ZAFF4 protocol."""
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_architect.native_nonlocal_support import (
    equilibrated_minimum_norm_fit, extend_native_nonlocal_support,
)


def test_equilibrated_solution_retains_all_minimum_norm_columns():
    design = np.array([[1., 2., 0.], [0., 0., 3.]])
    target = np.array([4., 6.])
    coefficients, report = equilibrated_minimum_norm_fit(design, target)
    scales = np.linalg.norm(design, axis=0)
    expected = np.linalg.lstsq(design / scales, target, rcond=1e-11)[0] / scales
    np.testing.assert_allclose(coefficients, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(design @ coefficients, target, atol=1e-14, rtol=0)
    assert coefficients[0] != 0 and coefficients[1] != 0
    assert report['resolved_rank'] == 2
    assert report['physical_field_qualified'] is False


def test_added_nonlocal_response_has_zero_reference_four_jet():
    primitives = [SimpleNamespace(kind=k) for k in ('bond', 'angle', 'torsion')]
    terms, report = extend_native_nonlocal_support(primitives, (0, 1, 2), ())
    assert terms and all(sum(f.power for f in term) >= 5 for term in terms)
    assert {f.form for term in terms for f in term} == {'inverse_distance', 'native', 'sin'}
    assert report['reference_four_jet_preserved'] is True
    assert report['local_derivative_observations_added'] == 0


@pytest.mark.parametrize('degrees', [(True,), (4,), (11,)])
def test_nonlocal_catalog_rejects_invalid_orders(degrees):
    with pytest.raises(ValueError):
        extend_native_nonlocal_support([SimpleNamespace(kind='bond')], (0,), (), degrees=degrees)
