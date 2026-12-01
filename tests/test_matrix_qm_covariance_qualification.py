import numpy as np
import pytest
from matrix_rovib import qualify_qm_covariance


def references(scale=1.,n=200):
    rng=np.random.default_rng(113)
    return dict(coefficient_names=['a','b'],coefficient_units=['MHz','MHz'],coefficient_covariance=[[1.,.3],[.3,2.]],
        reference_errors=rng.normal(size=(n,2))*scale,predictive_covariances=np.broadcast_to(np.eye(2),(n,2,2)),
        reference_jacobians=np.broadcast_to(np.linalg.inv(np.linalg.cholesky([[1.,.3],[.3,2.]])),(n,2,2)),
        independent_group_ids=list(range(n)),reference_kind='ab_initio',reference_source_sha256={'reference':'a'*64})


def test_independent_covariance_model_can_pass_statistical_validation():
    result=qualify_qm_covariance(**references())
    assert result['qualified']
    assert result['standardized_rms']==pytest.approx(1.,abs=.1)


@pytest.mark.parametrize('scale',[.01,10.])
def test_under_and_overestimated_variances_are_not_calibrated(scale):
    result=qualify_qm_covariance(**references(scale))
    assert not result['qualified']
    assert 'held-out dispersion incompatible with declared covariance' in result['reasons']


def test_small_or_surrogate_only_dataset_cannot_substantiate_qm_error():
    result=qualify_qm_covariance(**references(n=5))
    assert not result['qualified'] and 'insufficient independent validation groups' in result['reasons']
    args=references();args['reference_kind']='validated_surrogate'
    assert not qualify_qm_covariance(**args)['qualified']


def test_bias_is_not_absorbed_into_a_larger_covariance():
    args=references();args['reference_errors']+=1.
    result=qualify_qm_covariance(**args)
    assert not result['qualified'] and 'held-out bias incompatible with zero-mean QM error' in result['reasons']


def test_repeated_or_leaked_reference_groups_are_rejected():
    args=references();args['training_group_ids']=[0]
    with pytest.raises(ValueError,match='disjoint'):qualify_qm_covariance(**args)
    args=references();args['independent_group_ids'][0]=1
    with pytest.raises(ValueError,match='independent'):qualify_qm_covariance(**args)


def test_predictive_covariance_must_come_from_the_declared_coefficients():
    args=references();args['reference_jacobians']=np.broadcast_to(np.eye(2),(200,2,2))
    with pytest.raises(ValueError,match='derive'):qualify_qm_covariance(**args)


def test_unrelated_covariance_evidence_cannot_qualify_the_native_pipeline():
    from pathlib import Path
    from runpy import run_path
    from matrix_rovib import propagate_nmode_qm_uncertainty
    problem=run_path(str(Path(__file__).with_name('test_matrix_lock_vscf_tensors.py')))['uncertainty_problem']
    surface,spec,_,request,parameters,outputs=problem()
    c=np.array([[.04,-.018],[-.018,.01]])
    report=propagate_nmode_qm_uncertainty(surface,request,spec,[],parameters,c,contracted_outputs=outputs)
    assert report['qualified'] and not report['qm_covariance_calibrated']
    evidence=qualify_qm_covariance(**references())
    with pytest.raises(ValueError,match='does not match'):
        propagate_nmode_qm_uncertainty(surface,request,spec,[],parameters,c,
            contracted_outputs=outputs,qm_covariance_evidence=evidence)
