"""Positive-force fitting, analytic derivatives, and frozen holdout semantics."""
from dataclasses import asdict

import mpmath
import numpy as np
import pytest

from matrix_architect.radial_fit import fit_signed_radial_surface, radial_potential_from_fit_result
from matrix_zaff.radial import InversePowerStretchPotential
from matrix_zaff.radial_positive import PositiveForceInversePowerPotential
from matrix_zaff.radial_shape import audit_signed_radial_shape


def example():
    # V_y=.4*y*(1-y); hence De=.4/6. All quantities are independent of molecule identity.
    return PositiveForceInversePowerPotential(1.4, .4/6, .4, 2, 1e-6, (1., 0., 0.))


def test_positive_force_analytic_derivatives_and_global_shape():
    model = example()
    mp = mpmath.mp.clone(); mp.dps = 60
    r0 = mp.mpf(model.reference); a = mp.mpf(model.scale)
    def reference(r):
        y = 1-r0/r
        return a*(y*y/2-y**3/3)
    for factor in (.7, 1., 1.7, 2., 2.1, 10.):
        r = model.reference*factor
        for order, actual in enumerate(model.jet(r, 4)):
            assert actual == pytest.approx(float(mp.diff(reference, mp.mpf(r), order)), rel=1e-11, abs=1e-12)
    audit = audit_signed_radial_shape(model)
    assert audit['accepted'] and len(audit['stationary_points']) == 1
    assert not audit_signed_radial_shape(model, required_tail_power=1)['accepted']
    for factor in np.geomspace(.01, 100, 60):
        assert model.derivative(model.reference*factor, 1)*(factor-1) > 0
    assert model.energy(1e10) == pytest.approx(model.asymptote, abs=1e-12)
    assert set(asdict(model)) == {'reference', 'asymptote', 'scale', 'decay', 'epsilon', 'coefficients'}


def problem():
    model = example(); r = model.reference
    parent = InversePowerStretchPotential(model.asymptote, r, 2.).as_signed_inverse_power()
    def rows(distances, tag):
        return [dict(id=f'{tag}_{i}', distance=v, energy=model.energy(v), gradient=model.derivative(v, 1))
                for i, v in enumerate(distances)]
    return dict(schema='matrix.architect.signed_radial_fit.problem.v1', units=dict(energy='hartree', distance='angstrom'),
        parent=asdict(parent), reference_derivatives=list(model.jet(r, 4)),
        training=rows([r-.08, r-.04, r+.04, r+.08], 'training'),
        selection=rows([r-.06, r+.06], 'selection'), holdout=rows([r-.02, r+.02], 'holdout'),
        settings=dict(shape_parameterization='positive_force', maximum_terms=24,
                      energy_tolerance=1e-7, gradient_tolerance=1e-6))


def test_fit_loader_exact_constraints_and_no_retuning_failed_holdout():
    p = problem(); result = fit_signed_radial_surface(p)
    assert result['accepted'], result['summary']
    model = radial_potential_from_fit_result(result)
    np.testing.assert_allclose(model.jet(model.reference, 4), p['reference_derivatives'], atol=1e-12)
    selected = result['selected_candidate']
    p['holdout'][0]['energy'] += .01
    failed = fit_signed_radial_surface(p)
    assert not failed['accepted']
    assert failed['selected_candidate'] == selected
    assert failed['positive_force_evaluation'] == result['positive_force_evaluation']
    with pytest.raises(ValueError, match='promotion'):
        radial_potential_from_fit_result(failed)


@pytest.mark.parametrize('change', [dict(epsilon=0.), dict(decay=0), dict(scale=-1.), dict(asymptote=.5)])
def test_invalid_positive_force_records_rejected(change):
    values = {**asdict(example()), **change}
    with pytest.raises(ValueError):
        PositiveForceInversePowerPotential(**values)
