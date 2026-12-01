import numpy as np
import pytest
from matrix_rovib.adaptive_spin_fit import AdaptiveNativeSpinEvaluator,SpinRequalificationRequired
from matrix_rovib.spin_reduced_fit import fit_native_spin_reduced
from matrix_rovib.spin_prediction_uncertainty import spin_fit_information,spin_prediction_uncertainty
from tests.test_matrix_lock_spin_effective_response import native_fit_problem


def test_region_guard_rebuilds_only_at_an_accepted_point_and_preserves_observables():
    *_,models,producer,old,rows=native_fit_problem()
    evaluator=AdaptiveNativeSpinEvaluator(models,producer,order=2,initial_values=[.03,1.],
        residual_budget_MHz=1e-4,frequency_budget_MHz=1e-5,strength_budget=1e-8,maximum_rebuilds=2)
    refs={f:value[1].copy() for f,value in evaluator.references.items()}
    # Deliberately tighten the region test to exercise the outer protocol.
    evaluator.residual_budget=1e-13
    with pytest.raises(SpinRequalificationRequired):evaluator.evaluate([.15,1.1],rows)
    assert evaluator.model_generation==0
    for f in refs:np.testing.assert_array_equal(refs[f],evaluator.references[f][1])
    evaluator.residual_budget=1e-8
    evaluator.requalify([.03,1.],rows,reason='region residual')
    result=evaluator.evaluate([.03,1.],rows)
    assert evaluator.model_history[-1]['accepted_parameters']==[.03,1.]
    np.testing.assert_allclose(result['values'],old.evaluate([.03,1.],rows)['values'],atol=1e-8)
    assert evaluator.model_history[-1]['status']=='requalified'


def test_adaptive_fit_is_bounded_and_returns_covariance_decomposition():
    *_,models,producer,old,rows=native_fit_problem()
    truth=np.array([.045,1.13]);target=old.evaluate(truth,rows)['values']
    observations=[dict(row,value=float(value)) for row,value in zip(rows,target,strict=True)]
    evaluator=AdaptiveNativeSpinEvaluator(models,producer,order=2,initial_values=[.02,1.],
        residual_budget_MHz=1e-10,frequency_budget_MHz=1e-7,strength_budget=1e-9,
        maximum_rebuilds=2,maximum_retained_dimension=4,minimum_external_gap_MHz=1e6)
    result=fit_native_spin_reduced(evaluator,observations,[.02,1.],lower=[-.2,.5],upper=[.2,2.],
        scales=[.1,1.],maximum_evaluations=40,priors=[dict(index=0,mean=.03,sigma=1.)])
    assert result['success']
    np.testing.assert_allclose(result['parameters'],truth,atol=2e-6)
    assert result['model_requalifications']==1
    assert result['model_history'][0]['accepted_parameters']==[.02,1.]
    assert result['prediction_uncertainty']['complete']
    assert result['information']['rank']==2
    info=result['information']
    np.testing.assert_allclose(np.array(info['experimental_covariance'])+info['qm_covariance'],info['covariance'],rtol=1e-10,atol=1e-16)


def test_source_covariances_and_external_qm_cross_terms_match_joint_propagation():
    j=np.array([[2.,.4],[.1,3.]])
    q=np.array([[1.,-.2]])
    info=spin_fit_information(j,q,parameter_scales=[.2,2.])
    c=np.array(info['covariance']);g=np.array([[1.,2.],[-.5,.3]])
    cross=c@np.array([[.1],[.2]]);qc=np.array([[.5]])
    k=np.array([[.3],[-.2]])
    result=spin_prediction_uncertainty([10.,.2],g,info,numerical_comparisons={'reduction':[.01,.001]},
        observable_units=['MHz','D2'],external_qm_jacobian=k,external_qm_covariance=qc,
        parameter_qm_cross_covariance=cross)
    joint=np.block([[c,cross],[cross.T,qc]])
    complete=np.column_stack((g,k))
    np.testing.assert_allclose(result['statistical_covariance'],complete@joint@complete.T,atol=1e-14)
    assert result['complete'] and result['numerical_envelope']==[.01,.001]
    # QM predicates already affect fitted covariance; do not add them again.
    np.testing.assert_allclose(np.array(info['experimental_covariance'])+info['qm_covariance'],c,atol=1e-14)


def test_unidentified_directions_never_receive_false_finite_prediction_intervals():
    info=spin_fit_information([[1.,1.]],np.zeros((0,2)))
    result=spin_prediction_uncertainty([1.,2.],[[1.,1.],[1.,-1.]],info,numerical_comparisons={'reduction':[0.,0.]})
    assert result['identifiable_predictions']==[True,False]
    assert result['standard_uncertainty'][1] is None and result['conditional_95_percent_intervals'][1] is None
    missing=spin_prediction_uncertainty([1.],[[1.,1.]],info)
    assert not missing['complete'] and missing['numerical_envelope'] is None
    # Correlations incompatible with a PSD joint covariance must be rejected.
    with pytest.raises(ValueError,match='positive semidefinite'):
        spin_prediction_uncertainty([1.],[[1.,1.]],info,external_qm_jacobian=[[1.]],
            external_qm_covariance=[[1.]],parameter_qm_cross_covariance=[[100.],[100.]])


def test_nested_strength_comparison_cannot_be_hidden_by_a_frequency_check():
    from matrix_rovib.native_spin_effective import NativeSpinOperatorBlock,reduce_native_spin_operator
    from matrix_rovib import SpinHyperfineModel,api
    assert api.AdaptiveNativeSpinEvaluator is AdaptiveNativeSpinEvaluator
    h=np.array([[0.,0.,1.,.4],[0.,2.,.3,1.],[1.,.3,20.,0.],[.4,1.,0.,30.]])
    block=NativeSpinOperatorBlock(2,tuple(range(4)),h,SpinHyperfineModel())
    model=reduce_native_spin_operator(block,[0,1],maximum_order=2)
    mu=np.array([[0.,1.,.4,.2],[1.,0.,.3,.1],[.4,.3,0.,.5],[.2,.1,.5,0.]])
    def producer(x):return {2:h},{2:np.zeros((1,4,4))},{(2,2):mu},{(2,2):np.zeros((1,4,4))}
    evaluator=AdaptiveNativeSpinEvaluator({2:model},producer,order=2,initial_values=[0.],
        residual_budget_MHz=1.,frequency_budget_MHz=1.,strength_budget=1e-10)
    with pytest.raises(SpinRequalificationRequired,match='strength'):
        evaluator.evaluate([0.],[dict(kind='strength',lower=(2,0),upper=(2,1))])
    evaluator.requalify([0.],[dict(kind='strength',lower=(2,0),upper=(2,1))],reason='strength')
    assert evaluator.model_history[-1]['status']=='requalified'
    evaluator.evaluate([0.],[dict(kind='strength',lower=(2,0),upper=(2,1))])


def test_unqualified_initial_reduction_uses_the_same_outer_anchor_protocol():
    from matrix_rovib.native_spin_effective import NativeSpinOperatorBlock,reduce_native_spin_operator
    from matrix_rovib import SpinHyperfineModel
    h=np.array([[0.,0.,1.,.4],[0.,2.,.3,1.],[1.,.3,20.,0.],[.4,1.,0.,30.]])
    block=NativeSpinOperatorBlock(2,tuple(range(4)),h,SpinHyperfineModel())
    model=reduce_native_spin_operator(block,[0,1],maximum_order=1)
    def producer(x):return {2:h},{2:np.zeros((1,4,4))},{},{}
    evaluator=AdaptiveNativeSpinEvaluator({2:model},producer,order=1,initial_values=[0.],
        residual_budget_MHz=1e-8,frequency_budget_MHz=1e-7,strength_budget=1e-8)
    rows=[dict(lower=(2,0),upper=(2,1))]
    with pytest.raises(SpinRequalificationRequired):evaluator.evaluate([0.],rows)
    evaluator.requalify([0.],rows,reason='initial model')
    result=evaluator.evaluate([0.],rows)
    exact=np.linalg.eigvalsh(h)
    np.testing.assert_allclose(result['values'],[exact[1]-exact[0]],atol=1e-10)
    assert evaluator.model_history[-1]['status']=='requalified'
