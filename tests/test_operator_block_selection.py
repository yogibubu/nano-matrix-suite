"""Operator-block proposals are guides; full-model strengths remain exact."""
import itertools
import numpy as np
import pytest
from matrix_trinity.gaussian_hermite import hermite_coefficients, hermite_recurrence_plan
from matrix_trinity.gaussian_operator_marginals import (gaussian_operator_number_marginal,
    gaussian_operator_number_moments)
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
from matrix_trinity.vibronic_observables import harmonic_operator_spectrum


@pytest.mark.parametrize('ids,caps',[([1],[6]),([2,0],[5,6])])
def test_operator_block_marginal_against_explicit_spectator_sum(ids,caps):
    matrix=np.array([[.13,.04j,.02],[.04j,-.11,.03],[.02,.03,.08]])
    linear=np.array([.2+.05j,-.1,.15j]);constant=np.array([.3+.1j,-.2j])
    h=np.array([[.04,.06j,.02],[.03j,-.02,.05]])
    states=np.array(list(itertools.product(range(17),repeat=3)))
    plan=hermite_recurrence_plan(states,0,10000)
    g=hermite_coefficients(matrix,linear,np.exp(-.6),plan)
    lookup={tuple(row):i for i,row in enumerate(states)}
    amplitudes=g[:,None]*constant[None,:]
    for i,row in enumerate(states):
        for k,n in enumerate(row):
            if n:
                lower=row.copy();lower[k]-=1
                amplitudes[i]+=h[:,k]*np.sqrt(n)*g[lookup[tuple(lower)]]
    weights=np.sum(abs(amplitudes)**2,axis=1)
    moments=gaussian_operator_number_moments(matrix,linear,-.6,constant,h)
    expected_mean=weights@states/weights.sum()
    expected_second=np.einsum('n,ni,nj->ij',weights,states,states)/weights.sum()
    np.testing.assert_allclose(moments['mean'],expected_mean,atol=3e-10)
    np.testing.assert_allclose(moments['covariance'],expected_second-np.outer(expected_mean,expected_mean),atol=3e-9)
    expected=np.zeros(tuple(c+1 for c in caps))
    keep=np.all(states[:,ids]<=caps,axis=1)
    np.add.at(expected,tuple(states[keep][:,ids].T),weights[keep])
    actual=gaussian_operator_number_marginal(matrix,linear,-.6,constant,h,np.array(ids),np.array(caps))
    np.testing.assert_allclose(actual['strengths'],expected,atol=3e-11,rtol=3e-9)


def model():
    angle=.23;j=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    return HarmonicVibronicModel([430.,720.],[510.,680.],j,[.6,-.4],21000.,
        [.2,.1j,.03],[[.04,.03j],[.02j,-.06],[.01,.02]])


@pytest.mark.parametrize('kind',['absorption','emission'])
@pytest.mark.parametrize('temperature',[0.,180.])
def test_block_selected_lines_match_exact_enumeration(kind,temperature):
    controls=dict(kind=kind,temperature_K=temperature,maximum_initial_quanta=3,
        maximum_final_quanta=5,maximum_class=2,maximum_states=3000,
        maximum_transitions=3000,maximum_integrals=30000,workers=1)
    selected=harmonic_vibronic_ti(model(),selection='adaptive',selection_proposal='operator_c2',
        selection_maximum_per_mode_quanta=5,selection_batch_size=7,target_fraction=1.,line_format='columns',**controls)
    exact=harmonic_vibronic_ti(model(),**controls)
    lookup={(tuple(row['initial_quanta']),tuple(row['final_quanta'])):row['weighted_strength_au2'] for row in exact['lines']}
    columns=selected['line_columns']
    for i,(a,b) in enumerate(zip(columns['initial_quanta'],columns['final_quanta'],strict=True)):
        np.testing.assert_allclose(columns['weighted_strength_au2'][i],lookup[(tuple(a),tuple(b))],rtol=1e-12,atol=1e-15)


def test_pure_ht_selection_does_not_prune_zero_fc_parent():
    m=HarmonicVibronicModel([400.,700.,900.],[400.,700.,900.],np.eye(3),np.zeros(3),20000.,
        np.zeros(3),np.eye(3))
    result=harmonic_vibronic_ti(m,selection='adaptive',selection_proposal='operator_c2',
        selection_maximum_per_mode_quanta=5,maximum_transitions=1000,maximum_states=1000,
        maximum_integrals=10000,target_fraction=.99999,line_format='columns',workers=1)
    assert result['diagnostics']['converged']
    assert result['diagnostics']['no_parent_amplitude_pruning']
    assert np.all(result['line_columns']['final_quanta'].sum(axis=1)==1)


def test_block_proposal_restart_and_legacy_identity(tmp_path):
    controls=dict(selection='adaptive',selection_maximum_per_mode_quanta=6,
        maximum_initial_quanta=6,maximum_final_quanta=6,target_fraction=1.,
        maximum_integrals=30000,workers=1,line_format='columns',selection_batch_size=7)
    legacy=tmp_path/'legacy.npz'
    harmonic_vibronic_ti(model(),checkpoint_path=legacy,maximum_states=7,maximum_transitions=7,**controls)
    with pytest.raises(ValueError,match='identity mismatch'):
        harmonic_vibronic_ti(model(),checkpoint_path=legacy,resume=True,selection_proposal='operator_c2',
            maximum_states=5000,maximum_transitions=5000,**controls)
    new=tmp_path/'operator.npz'
    harmonic_vibronic_ti(model(),checkpoint_path=new,selection_proposal='operator_c2',maximum_states=7,maximum_transitions=7,**controls)
    resumed=harmonic_vibronic_ti(model(),checkpoint_path=new,resume=True,selection_proposal='operator_c2',maximum_states=5000,maximum_transitions=5000,**controls)
    full=harmonic_vibronic_ti(model(),selection_proposal='operator_c2',maximum_states=5000,maximum_transitions=5000,**controls)
    for key,value in full['line_columns'].items():
        np.testing.assert_array_equal(resumed['line_columns'][key],value)


def test_signed_operator_bank_uses_positive_block_guide():
    m=model();c=np.array([.2,.1j]);h=np.array([[.03,.04j],[-.02j,.05]])
    forms=np.array([np.diag([1.,-2.]),[[0.,1j],[-1j,0.]]])
    result=harmonic_operator_spectrum(m,c,forms,gradients=h,selection='adaptive',
        selection_proposal='operator_c2',selection_maximum_per_mode_quanta=6,
        maximum_states=2000,maximum_transitions=2000,maximum_integrals=30000,
        maximum_initial_quanta=6,maximum_final_quanta=6,workers=1,target_fraction=.9999)
    assert result['diagnostics']['converged']
    assert result['diagnostics']['selection_proposal']=='operator_c2'


@pytest.mark.parametrize('operator',['FC','HT','FCHT'])
def test_operator_choice_and_zero_bank_remain_well_defined(operator):
    result=harmonic_vibronic_ti(model(),selection='adaptive',selection_proposal='operator_c2',
        operator=operator,selection_maximum_per_mode_quanta=6,maximum_states=2000,
        maximum_transitions=2000,maximum_integrals=20000,target_fraction=.99,workers=1)
    assert result['diagnostics']['converged']
    m=HarmonicVibronicModel([400.],[400.],np.eye(1),[0.],20000.,np.zeros(3),np.zeros((3,1)))
    zero=harmonic_vibronic_ti(m,selection='adaptive',selection_proposal='operator_c2',operator=operator,workers=1)
    assert zero['diagnostics']['converged']
    assert zero['diagnostics']['evaluated_transitions']==0


def test_serializable_esalc_workflow_accepts_block_selection():
    from matrix_trinity.vibronic_workflow import run_esalc_vibronic_workflow
    initial=dict(force_constants_hartree=[[.001]],metric_inverse_amu=[[1.]],
        reference_esalc=[0.],coordinate_identity='native-block-test')
    final=dict(initial,reference_esalc=[.02])
    result=run_esalc_vibronic_workflow(dict(schema='matrix.trinity.esalc_vibronic_request.v1',
        initial=initial,final=final,electronic_gap_cm=20000.,transition_dipole_au=[.2,0.,0.],
        transition_gradient_esalc_au=[[.03],[0.],[0.]],ti=dict(selection='adaptive',
            selection_proposal='operator_c2',selection_maximum_per_mode_quanta=8,
            maximum_states=1000,maximum_transitions=1000,maximum_integrals=10000,workers=1)))
    assert result['time_independent']['diagnostics']['selection_proposal']=='operator_c2'
    assert result['internal_checks']['TI_strength']
