import numpy as np

from matrix_dvr.periodic_fields import PeriodicVectorField, fit_periodic_vector_field


def test_unrestricted_components_recover_mixed_parity_and_derivatives():
    powers=np.array([[2,0],[1,1],[2,1],[0,2],[1,2],[2,2]])
    coeff=np.array([[.02,-.04],[.06,.01],[-.02,.03],[.01,-.01],[.04,.02],[-.03,.06]])
    anchor_powers=np.array([[0,0],[1,0],[0,1]])
    anchor=np.array([[.3,-.1],[.04,.01],[-.05,.02]])
    lengths=np.array([1.e6,1.e6]); scales=np.array([1.,.24])
    base=PeriodicVectorField(anchor_powers,anchor,np.ones(2),lengths,4,False)
    residual=PeriodicVectorField(powers,coeff,scales,lengths)
    points=np.array([(t,b) for t in (-3.,-1.,1.,2.) for b in (-.24,0.,.24)])
    orders=((0,0),(1,0),(0,1))
    observations=np.array([base.evaluate(points,o)+residual.evaluate(points,o) for o in orders])
    fitted,audit=fit_periodic_vector_field(points,observations,orders=orders,
        powers=powers,scales=scales,tail_lengths_radian=lengths,
        anchor_powers=anchor_powers,anchor_coefficients=anchor,component_parity=[0,0],
        relative_ridge=1.e-14,derivative_weights=[1.,.15,.15])
    controls=np.array([[.3,.12],[-.8,-.11],[1.5,.07]])
    for o in orders:
        np.testing.assert_allclose(fitted.evaluate(controls,o),base.evaluate(controls,o)+residual.evaluate(controls,o),atol=1.e-10,rtol=1.e-10)
    assert audit['component_ranks']==[6]


def test_mixed_and_signed_components_keep_their_distinct_symmetries():
    powers=np.array([[2,0],[1,1],[2,1],[0,2],[1,2],[2,2]])
    coefficients=np.array([[.02,.02,0.],[.03,.03,0.],[.04,0.,.04],[-.02,-.02,0.],[.05,0.,.05],[.01,.01,0.]])
    lengths=np.array([1.e6,1.e6]); scales=np.array([1.,.24])
    truth=PeriodicVectorField(powers,coefficients,scales,lengths)
    points=np.random.default_rng(90).uniform([-3.,-.24],[3.,.24],(32,2))
    observations=truth.evaluate(points)[None]
    fitted,_=fit_periodic_vector_field(points,observations,orders=((0,0),),
        powers=powers,scales=scales,tail_lengths_radian=lengths,
        anchor_powers=np.array([[0,0]]),anchor_coefficients=np.zeros((1,3)),
        component_parity=[0,1,-1],relative_ridge=1.e-14,derivative_weights=[1.])
    check=np.array([[.4,.1],[-1.2,-.09]])
    np.testing.assert_allclose(fitted.evaluate(check),truth.evaluate(check),atol=1.e-10)
    values=fitted.evaluate(check); inverted=fitted.evaluate(-check)
    np.testing.assert_allclose(inverted[:,1],values[:,1],atol=1.e-12)
    np.testing.assert_allclose(inverted[:,2],-values[:,2],atol=1.e-12)
