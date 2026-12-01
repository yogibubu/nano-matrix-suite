import numpy as np
import pytest
from matrix_trinity.periodic_sam_force import periodic_force_features,fit_periodic_sam_force


def data():
    q=np.deg2rad([0,60,150,210,300])
    v=20*(1-np.cos(3*q));g=60*np.sin(3*q)
    A,p=periodic_force_features(q,v,g,origin=0.,origin_gradient=0.,origin_curvature=180.,denominator_b=.2)
    reference=np.array([.2,.3]);mixed=np.array([2.,3.]);response=np.array([[.4,.1],[.1,.05]])
    force=reference+p[:,None]*mixed+A@response
    return A,p,force,mixed,response


def test_phase_amplitude_shape_field_recovery():
    A,p,F,mixed,response=data()
    model=fit_periodic_sam_force(A,p,F,reference_mixed_hessian=mixed,training_indices=[0,1,2,4])
    np.testing.assert_allclose(model.amplitude_shape_response,response,atol=1.e-10)
    np.testing.assert_allclose(model.evaluate(A,p),F,atol=1.e-10)


def test_held_out_force_never_changes_fit():
    A,p,F,mixed,response=data();F[3]+=10000
    model=fit_periodic_sam_force(A,p,F,reference_mixed_hessian=mixed,training_indices=[0,1,2,4])
    np.testing.assert_allclose(model.amplitude_shape_response,response,atol=1.e-10)
    assert np.max(abs(model.evaluate(A,p)[3]-F[3]))>9000


def test_zero_reference_curvature_rejected():
    with pytest.raises(ValueError,match='nonzero'):
        periodic_force_features(np.array([0.,1.]),np.zeros(2),np.zeros(2),origin=0.,
            origin_gradient=0.,origin_curvature=0.,denominator_b=0.)
