import numpy as np
import pytest
from matrix_architect.primitive_pes_fit import fit_primitive_pes_hierarchy


def test_direct_egh_and_nested_primitive_support():
    rng=np.random.default_rng(74);n,d,c=30,3,4
    e=rng.normal(size=(n,c));g=rng.normal(size=(n,d,c));h=rng.normal(size=(n,d,d,c));h=(h+h.swapaxes(1,2))/2
    # Independent columns make the fourth-primitive coefficient observable.
    target=np.array([.3,-.1,.4,.2]);y=e@target;dy=g@target;ddy=np.einsum('nijk,k->nij',h,target)
    y[2]=np.nan;dy[3]=np.nan;ddy[4]=np.nan
    kwargs=dict(training_indices=np.arange(20),validation_indices=np.arange(20,30),energy_scale=1.,gradient_scale=1.,hessian_scale=1.)
    a,b=fit_primitive_pes_hierarchy(e,g,h,y,dy,ddy,[(0,),(0,1),(0,1,2),(0,1,2,3)],**kwargs)
    assert a.coefficients[3]==0.
    np.testing.assert_array_equal(a.coefficients[:3],b.coefficients[:3])
    def objective(coefficient):
        return (np.nanmean((e[:20]@coefficient-y[:20])**2)+
                np.nanmean((g[:20]@coefficient-dy[:20])**2)+
                np.nanmean((np.einsum('nijk,k->nij',h[:20],coefficient)-ddy[:20])**2))
    assert objective(b.coefficients)<objective(a.coefficients)
    assert abs(b.coefficients[3])>0.1
    assert a.report['maximum_distinct_primitives']==3
    assert b.report['maximum_distinct_primitives']==4
    assert a.report['errors']['validation']['hessian']['components']==60


def test_exact_reference_constraint_and_missing_observations():
    rng=np.random.default_rng(32);e=rng.normal(size=(12,3));g=rng.normal(size=(12,2,3));h=np.zeros((12,2,2,3))
    coeff=np.array([.25,-.25,.0]);y=e@coeff;dy=g@coeff;ddy=np.full((12,2,2),np.nan)
    levels=fit_primitive_pes_hierarchy(e,g,h,y,dy,ddy,[(0,),(1,),(0,1,2,3)],training_indices=np.arange(8),validation_indices=np.arange(8,12),reference_design=np.array([[1.,1.,0.]]))
    for fit in levels:
        assert abs(sum(fit.coefficients[:2]))<1e-12
        assert 'hessian' not in fit.report['errors']['validation']


def test_no_four_primitive_support_is_an_explicit_empty_stage():
    e=np.arange(1.,11.)[:,None];g=np.ones((10,1,1));h=np.zeros((10,1,1,1))
    a,b=fit_primitive_pes_hierarchy(e,g,h,e[:,0],g[:,:,0],h[:,:,:,0],[(0,)],training_indices=np.arange(6),validation_indices=np.arange(6,10))
    np.testing.assert_array_equal(a.coefficients,b.coefficients)
    assert b.report['stage_candidate_terms']==0
    with pytest.raises(ValueError,match='overlap'):
        fit_primitive_pes_hierarchy(e,g,h,e[:,0],g[:,:,0],h[:,:,:,0],[(0,)],training_indices=np.arange(6),validation_indices=np.arange(5,10))


def test_reference_noise_is_checked_on_the_actual_fitted_field():
    from matrix_architect.primitive_pes_fit import check_primitive_reference_response
    # The owner guarantees analytic zero; rounding is 2e-7 per unit column.
    # Normalizing that row to an exact equality would discard a physical fit
    # direction even though its actual reference response is only 2e-12.
    columns=np.array([[2e-7,0.]])
    assert check_primitive_reference_response(columns,[1e-5,2e-5])==pytest.approx(2e-12)
    with pytest.raises(ValueError,match='changes reference jet'):
        check_primitive_reference_response(columns,[1.,0.])

def test_unobserved_response_roundoff_is_not_normalized_into_a_fit_direction():
    x=np.linspace(-1.,1.,12);e=np.c_[x,1e-30*x*x];g=np.zeros((12,1,2));h=np.zeros((12,1,1,2))
    y=.3*x;dy=np.full((12,1),np.nan);ddy=np.full((12,1,1),np.nan)
    fits=fit_primitive_pes_hierarchy(e,g,h,y,dy,ddy,[(0,),(1,)],training_indices=np.arange(8),validation_indices=np.arange(8,12),energy_scale=1.)
    assert fits[0].report['unobservable_columns']==1
    np.testing.assert_allclose(fits[0].coefficients,[.3,0.])

def test_physical_coefficient_prior_is_reported_separately_from_data():
    e=np.ones((10,1));g=np.zeros((10,1,1));h=np.zeros((10,1,1,1))
    a,b=fit_primitive_pes_hierarchy(e,g,h,np.ones(10),g[:,:,0],h[:,:,:,0],[(0,)],training_indices=np.arange(7),validation_indices=np.arange(7,10),energy_scale=1.,coefficient_prior_scale=.1)
    assert a.report['prior_rows']==1
    assert a.report['training_points']==7
    assert 0<a.coefficients[0]<.1


def test_compensated_reference_roundoff_cannot_remove_physical_fit_directions():
    rng=np.random.default_rng(71)
    e=rng.normal(size=(12,2));g=rng.normal(size=(12,2,2));h=np.zeros((12,2,2,2))
    truth=np.array([1e-5,2e-5]);reference=np.array([[2e-7,0.],[0.,1e-7]])
    fits=fit_primitive_pes_hierarchy(e,g,h,e@truth,g@truth,np.full((12,2,2),np.nan),
        [(0,),(1,)],training_indices=np.arange(8),validation_indices=np.arange(8,12),
        reference_design=reference,reference_preservation='analytic_compensation')
    for fit in fits:
        np.testing.assert_allclose(fit.coefficients,truth,rtol=1e-10)
        assert fit.report['solver'].get('constraint_count',0)==0
        assert fit.report['reference_jet_change']<1e-10
    with pytest.raises(ValueError,match='changes reference jet'):
        fit_primitive_pes_hierarchy(e,g,h,e@truth*1e3,g@truth*1e3,np.full((12,2,2),np.nan),
            [(0,),(1,)],training_indices=np.arange(8),validation_indices=np.arange(8,12),
            reference_design=reference,reference_preservation='analytic_compensation')
