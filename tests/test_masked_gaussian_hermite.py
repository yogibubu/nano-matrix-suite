"""Measured Hessian anchors supplement sparse energy/gradient observations."""
import numpy as np
import pytest
from matrix_dvr.hermite_features import fit_gaussian_polynomial_field


def test_sparse_quartic_jets_recover_values_and_curvature():
    x=np.array([-2.,-1.,0.,1.,2.])[:,None]
    y=np.full((3,len(x),1),np.nan);observed=np.zeros(y.shape[:2],bool)
    y[0,:,0]=1+2*x[:,0]+3*x[:,0]**2+4*x[:,0]**3+5*x[:,0]**4;observed[0]=True
    y[1,2,0]=2;observed[1,2]=True
    y[2,2,0]=6;observed[2,2]=True
    options=dict(lengthscales=[1.],relative_ridge=1e-24,degree=4,gaussian_envelope=False,observation_mask=observed)
    model,audit=fit_gaussian_polynomial_field(x,[(0,),(1,),(2,)],y,**options)
    query=np.array([[-.7],[.3],[1.3]])
    np.testing.assert_allclose(model.evaluate(query)[:,0],1+2*query[:,0]+3*query[:,0]**2+4*query[:,0]**3+5*query[:,0]**4,atol=1e-10)
    np.testing.assert_allclose(model.evaluate(query,(2,))[:,0],6+24*query[:,0]+60*query[:,0]**2,atol=1e-10)
    assert audit['observed_jet_count']==7
    filled=np.where(observed[:,:,None],y,1e30)
    same,_=fit_gaussian_polynomial_field(x,[(0,),(1,),(2,)],filled,**options)
    np.testing.assert_allclose(same.evaluate(query),model.evaluate(query),atol=1e-12)


def test_mask_rejects_an_unobserved_geometry():
    with pytest.raises(ValueError,match='observe every'):
        fit_gaussian_polynomial_field([[0.],[1.]],[(0,)],np.zeros((1,2,1)),lengthscales=[1.],relative_ridge=1e-12,degree=2,observation_mask=np.array([[True,False]]))
