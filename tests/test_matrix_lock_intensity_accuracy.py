from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_rovib import LAMRotationSurface
from matrix_rovib.adaptive_couplings import NModeCouplingBlock, select_nmode_couplings
from matrix_rovib.lam_accuracy import qualify_lam_accuracy
from matrix_rovib.lam_qualification import LAMBasisQualification
from tests.test_matrix_lock_joint_hierarchy import intensity_problem


def test_selection_automatically_qualifies_native_and_vscf_intensities():
    surface, spec, blocks, request = intensity_problem()
    dipole = np.ones(surface.grid_shape+(3,))
    surface = replace(surface, dipole_au=dipole)
    blocks = [blocks[1], NModeCouplingBlock('dipole', field_increments={'dipole_au': dipole})]
    result = select_nmode_couplings(surface, request, spec, blocks, frequency_budget_MHz=.01,
        observable_budgets={'intensity': 1e-6}, numerical_policy=dict(maximum_vscf_quanta=8,
            native=dict(axes=['lam_states'])))
    report = result.report
    assert report['qualified'] and report['property_basis_convergence_certified']
    assert report['selected_blocks'] == ['dipole']
    comparison = report['observable_comparisons']['intensity']
    assert np.all(np.asarray(comparison['combined_error_estimate']) <= 1e-6)
    for numeric in report['numerical_checks']:
        assert numeric['properties_converged']
        assert numeric['history'][-1]['native']['intensity_converged']
        assert 'vscf_intensity_change' in numeric['history'][-1]


def test_simultaneous_intensity_failure_cannot_hide_behind_converged_frequencies(monkeypatch):
    import matrix_rovib.lam_accuracy as accuracy
    request = dict(variables=[], observations=[dict(uncertainty_MHz=1.,
        lower=dict(J=0,reference_index=0),upper=dict(J=1,reference_index=0))])
    selector = SimpleNamespace(J=0, reference_index=0)
    def evaluate(surface, req, **kwargs):
        return dict(frequency=np.array([10.]), intensity=np.array([2. if req.get('joint') else 1.]),
            solved=None,
            context=dict(observations=[dict(lower=selector,upper=selector)]))
    def converge(surface, req, policy):
        return LAMBasisQualification(surface, req, dict(converged=True,refined=False,history=[
            dict(round=0,status='passed',frequency_changes_MHz=[0.],intensity_changes=[0.])]))
    monkeypatch.setattr(accuracy, '_evaluate', evaluate)
    monkeypatch.setattr(accuracy, 'converge_lam_basis', converge)
    monkeypatch.setattr(accuracy, '_probe', lambda s,r,*a:(s, dict(r,joint=True)))
    surface = SimpleNamespace(grid_shape=(3,))
    result = qualify_lam_accuracy(surface, request, dict(axes=['lam_states'],
        frequency_tolerance_MHz=.1,intensity_budget=.01,maximum_coupled_rounds=1))
    assert not result.report['converged']


def test_intensity_budget_rejects_missing_dipoles_and_invalid_tolerances():
    surface, _, _, request = intensity_problem()
    for value in (-1., 0., np.nan):
        with pytest.raises(ValueError, match='intensity'):
            qualify_lam_accuracy(surface, request, dict(axes=['lam_states'],intensity_budget=value))
    with pytest.raises(ValueError, match='dipole'):
        qualify_lam_accuracy(surface, request, dict(axes=['lam_states'],intensity_budget=.01))


def test_vscf_property_error_is_included_even_if_line_positions_pass():
    from matrix_rovib.nmode_accuracy import evaluate_nmode_accuracy
    from tests.test_matrix_lock_vscf_tensors import tensor_problem
    surface, spec, blocks, request = tensor_problem()
    request = deepcopy(request)
    for i, row in enumerate(request['observations']):
        row['upper']['reference_index'] = i
    spec['one_mode_coefficients_cm'][0][:] = 3.
    # Small explicit bases expose the transverse density error; frequency
    # tolerance is deliberately loose, while strength accuracy is strict.
    spec['maximum_quanta'] = 2
    _, value, report = evaluate_nmode_accuracy(surface, request, spec, [],
        dict(maximum_vscf_quanta=4,native=dict(axes=['lam_states'])), np.full(3,1e6),
        observable_budgets={'intensity':1e-12})
    assert value['intensity'] is not None
    assert not report['properties_converged'] and not report['converged']
    assert np.max(report['history'][-1]['vscf_intensity_change']) > 1e-12
    assert np.all(np.asarray(report['envelope_MHz']) < 1e6)


def test_joint_refinement_of_real_fourier_dipole_produces_intensity_envelope():
    q = np.arange(9)*2*np.pi/9
    surface = LAMRotationSurface(coordinates=(q,),periodic=(True,),potential_MHz=30*(1-np.cos(q)),
        F_MHz=np.full((9,1,1),100.),rho=np.zeros((9,3,1)),
        R_MHz=np.broadcast_to(np.diag([10.,8.,6.]),(9,3,3)),
        dipole_au=np.column_stack((1+.1*np.cos(q),np.ones(9),np.ones(9))))
    request = dict(schema='matrix.lock.lam_spectral_fit.v1',lam_states=5,variables=[],options={},observations=[dict(
        lower=dict(J=0,reference_index=0),upper=dict(J=1,reference_index=0),
        frequency_MHz=0.,uncertainty_MHz=1.)])
    result = qualify_lam_accuracy(surface,request,dict(axes=['lam_states'],
        frequency_tolerance_MHz=.1,intensity_budget=1e-5))
    assert result.report['converged'] and result.report['intensity_converged']
    assert result.report['independent_L1_intensity_estimate'] is not None
    assert result.report['joint_intensity_change'] is not None


def test_blend_component_strengths_have_their_own_budget_dimension():
    surface, spec, blocks, request = intensity_problem()
    surface = replace(surface, dipole_au=np.ones(surface.grid_shape+(3,)))
    components = [dict(lower=row['lower'],upper=row['upper']) for row in request['observations']]
    request['observations'] = [dict(components=components, frequency_MHz=0., uncertainty_MHz=1.)]
    result = select_nmode_couplings(surface, request, spec, blocks, frequency_budget_MHz=1.,
        observable_budgets={'intensity':[1e-5]*3}, numerical_policy=dict(maximum_vscf_quanta=8,
            native=dict(axes=['lam_states'])))
    assert result.report['qualified'] and result.report['property_basis_convergence_certified']
    assert len(result.report['numerical_envelope_MHz']) == 1
    assert len(result.report['observable_comparisons']['intensity']['numerical_envelope']) == 3


def test_exhausted_grid_budget_cannot_certify_property_accuracy():
    surface, spec, blocks, request = intensity_problem()
    surface = replace(surface, dipole_au=np.ones(surface.grid_shape+(3,)))
    result = select_nmode_couplings(surface, request, spec, blocks, frequency_budget_MHz=1.,
        observable_budgets={'intensity':1e-5}, numerical_policy=dict(maximum_vscf_quanta=8,
            native=dict(axes=['grid'],maximum_grid_sizes=list(surface.grid_shape))))
    assert not result.report['qualified'] and not result.report['property_basis_convergence_certified']
    assert result.report['observable_comparisons']['intensity']['numerical_envelope'] == [None]*3


def test_zero_strengths_are_qualified_with_absolute_budgets():
    surface, spec, blocks, request = intensity_problem()
    surface = replace(surface,dipole_au=np.zeros(surface.grid_shape+(3,)))
    result = select_nmode_couplings(surface, request, spec, blocks, frequency_budget_MHz=1.,
        observable_budgets={'intensity':1e-12}, numerical_policy=dict(maximum_vscf_quanta=8,
            native=dict(axes=['lam_states'])))
    assert result.report['qualified'] and result.report['property_basis_convergence_certified']
    assert result.report['observable_comparisons']['intensity']['combined_error_estimate'] == [0.]*3
