"""Local two-root interpolation and positive periodic splitting checks."""
import numpy as np
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair,fit_local_adiabatic_pair,PeriodicGapResidualSurface


def model():
    return LocalAdiabaticPair([0.,0.],[.1,.12],[100.,2.,3.,4.,0.,5.],[.03,-.04],[[10000.,2000.],[2000.,20000.]],8.)


def test_energy_gradient_and_hessian():
    m=model();q=np.array([.012,-.023]);step=1e-6
    for root in (0,1):
        e,g,h=m.evaluate(q,root=root)
        for j in range(2):
            d=np.eye(2)[j]*step;ep,gp,_=m.evaluate(q+d,root=root);em,gm,_=m.evaluate(q-d,root=root)
            np.testing.assert_allclose(g[j],(ep-em)/(2*step),rtol=1e-7,atol=1e-7)
            np.testing.assert_allclose(h[:,j],(gp-gm)/(2*step),rtol=1e-7,atol=1e-5)


def test_positive_periodic_completion_and_derivatives():
    m=model();q=np.array([.031,-.024]);gap,g,h=m.periodic_splitting(q);step=1e-6
    for j in range(2):
        d=np.eye(2)[j]*step;ep,gp,_=m.periodic_splitting(q+d);em,gm,_=m.periodic_splitting(q-d)
        np.testing.assert_allclose(g[j],(ep-em)/(2*step),rtol=1e-7)
        np.testing.assert_allclose(h[:,j],(gp-gm)/(2*step),rtol=1e-7,atol=1e-5)
        np.testing.assert_allclose(m.periodic_splitting(q+np.eye(2)[j]*np.pi)[0],gap,atol=1e-11)
    e,g,h=m.periodic_splitting([0.,0.]);e0,g0,h0=m.evaluate([0.,0.],root=0);e1,g1,h1=m.evaluate([0.,0.],root=1)
    np.testing.assert_allclose([e], [e1-e0],atol=1e-12);np.testing.assert_allclose(g,g1-g0,atol=1e-10);np.testing.assert_allclose(h,h1-h0,atol=1e-8)
    assert m.periodic_splitting([np.pi/2,np.pi/2])[0]>m.minimum_gap


def test_finite_source_fit_and_roundtrip():
    m=model();q=np.array([[-.1,0],[.1,0],[0,-.12],[0,.12],[.07,.07],[-.07,-.07]])
    e=np.column_stack([m.evaluate(q,root=r)[0] for r in (0,1)]);g=m.evaluate(q)[1]
    fitted,audit=fit_local_adiabatic_pair(q,e,g,origin=m.origin,scales=m.scales)
    assert audit['nonlinear_jacobian_rank']==6
    assert audit['training_maximum_energy_error']<1e-7
    assert audit['training_maximum_gradient_error']<1e-6
    restored=LocalAdiabaticPair.from_dict(fitted.to_dict())
    np.testing.assert_allclose(restored.evaluate(q)[0],e[:,0],atol=1e-7)


def test_periodic_residual_chain_rule_and_roundtrip():
    from matrix_dvr.periodic_hermite_kernel import PeriodicHermiteKernelField
    gap=model();field=PeriodicHermiteKernelField([[.2,.3]],[[0,0]],[[2.]],[.8,.8],reflection_even=False)
    surface=PeriodicGapResidualSurface(gap,30.,field,field);q=np.array([.031,-.024]);e,g,h=surface.evaluate(q);step=1e-6
    for j in range(2):
        d=np.eye(2)[j]*step;ep,gp,_=surface.evaluate(q+d);em,gm,_=surface.evaluate(q-d)
        np.testing.assert_allclose(g[j],(ep-em)/(2*step),rtol=1e-7,atol=1e-6)
        np.testing.assert_allclose(h[:,j],(gp-gm)/(2*step),rtol=1e-7,atol=1e-5)
        np.testing.assert_allclose(surface.evaluate(q+np.pi*np.eye(2)[j])[0],e,atol=1e-10)
    np.testing.assert_allclose(PeriodicGapResidualSurface.from_dict(surface.to_dict()).evaluate(q)[0],e,atol=1e-12)


def test_fixed_gap_has_five_identified_parameters():
    m=model();q=np.array([[-.1,0],[.1,0],[0,-.12],[0,.12],[0.,0.]])
    e=np.column_stack([m.evaluate(q,root=r)[0] for r in (0,1)]);g=m.evaluate(q)[1]
    fitted,audit=fit_local_adiabatic_pair(q,e,g,origin=m.origin,scales=m.scales,fixed_minimum_gap=m.minimum_gap)
    assert audit['nonlinear_parameters']==5
    assert audit['nonlinear_jacobian_rank']==5
    assert fitted.minimum_gap==m.minimum_gap
    np.testing.assert_allclose(fitted.evaluate(q)[0],e[:,0],atol=1e-7)
