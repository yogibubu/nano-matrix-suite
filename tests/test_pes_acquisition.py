import numpy as np
import pytest
from matrix_architect.pes_acquisition import AcquisitionPolicy, plan_pes_increment


def groups():
    return [dict(id='pair-a',rows=np.array([[1.,0.],[1.,0.]]),points=2,cost=2.),
            dict(id='pair-b',rows=np.array([[0.,1.],[0.,1.]]),points=2,cost=2.)]


def test_increment_covers_unobserved_direction_and_preserves_pairs():
    p=plan_pes_increment(np.array([[2.,0.]]),groups(),policy=AcquisitionPolicy(4,batch_points=2))
    assert p['selected'][0]['id']=='pair-b'
    assert p['new_points']==2 and not p['automatic_launch']


def test_budget_and_independent_control_exclusion_are_hard_limits():
    policy=AcquisitionPolicy(2)
    p=plan_pes_increment(np.eye(2),groups(),policy=policy,spent_new_points=2)
    assert p['status']=='budget_exhausted'
    with pytest.raises(ValueError,match='leakage'):
        plan_pes_increment(np.eye(2),groups(),policy=policy,reserved_ids=['pair-a'])


def test_missing_confirmations_cannot_qualify_and_model_failure_cannot_add_points():
    policy=AcquisitionPolicy(4)
    p=plan_pes_increment(np.eye(2),groups(),policy=policy,
                         diagnostics=dict(development_errors_passed=True,stable_batches=1))
    assert p['status']!='ready_for_independent_test'
    p=plan_pes_increment(np.eye(2),groups(),policy=policy,
                         diagnostics=dict(development_errors_passed=True,stable_batches=2))
    assert p['status']=='ready_for_independent_test'
    p=plan_pes_increment(np.eye(2),groups(),policy=policy,diagnostics=dict(model_inadequate=True))
    assert p['status']=='revise_model' and p['new_points']==0


def test_acquired_catalogue_is_stable_and_no_hessian_is_requested():
    with pytest.raises(ValueError,match='missing'):
        plan_pes_increment(np.eye(2),groups(),policy=AcquisitionPolicy(4),already_acquired=['unknown'])
    bad=groups();bad[0]['kind']='H'
    with pytest.raises(ValueError,match='separately authorized'):
        plan_pes_increment(np.eye(2),bad,policy=AcquisitionPolicy(4))


def test_full_rank_error_plateau_requests_model_revision_not_more_points():
    from matrix_architect.pes_acquisition import assess_pes_progress
    limits={k:dict(rms=1.,maximum=1.) for k in ('energy','gradient')}
    def row(error):
        return dict(training={k:dict(rms=error,maximum=error) for k in limits},
                    calibration={k:dict(rms=error,maximum=error) for k in limits},
                    rank_resolved=True,relative_jet_change=.0001)
    d=assess_pes_progress([row(3.),row(2.99),row(2.98)],error_limits=limits,maximum_jet_change=.001)
    assert d['model_inadequate'] and not d['development_errors_passed']
    d=assess_pes_progress([row(3.),row(2.),row(.5)],error_limits=limits,maximum_jet_change=.001)
    assert not d['model_inadequate'] and d['development_errors_passed']


def test_information_proposal_is_invariant_to_invertible_coefficient_basis():
    rng=np.random.default_rng(15)
    a=rng.normal(size=(3,4))
    gs=[dict(id=str(i),rows=rng.normal(size=(2,4)),points=2,cost=2.) for i in range(5)]
    policy=AcquisitionPolicy(4,batch_points=4)
    first=plan_pes_increment(a,gs,policy=policy)
    transform=np.linalg.qr(rng.normal(size=(4,4)))[0]@np.diag([.5,1.,2.,4.])
    second=plan_pes_increment(a@transform,[dict(g,rows=g['rows']@transform) for g in gs],policy=policy)
    assert [g['id'] for g in first['selected']]==[g['id'] for g in second['selected']]
    np.testing.assert_allclose([g['information_gain'] for g in first['selected']],
                               [g['information_gain'] for g in second['selected']],rtol=1e-5)
