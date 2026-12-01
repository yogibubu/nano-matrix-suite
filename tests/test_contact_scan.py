import numpy as np
import pytest
from matrix_architect.contact_scan import ContactScanResponse


def response(coordinate):
    r=np.array([2.,2.1,2.3,2.5])
    x=r if coordinate=='R' else 1/r
    d=np.ones_like(r) if coordinate=='R' else -1/r**2
    return ContactScanResponse(r,x*x,2*x*d,np.column_stack((x,2*x)),
                               np.array([0,0,1,1]),coordinate=coordinate)


@pytest.mark.parametrize('coordinate',['R','inverse'])
def test_contact_scalar_derivatives_and_serialization(coordinate):
    model=response(coordinate)
    restored=ContactScanResponse.from_dict(model.to_dict())
    z=np.array([[2.17,.03,-.04],[2.36,-.02,.05]])
    e,g,h=model.jets(z[:,0],z[:,1:])
    np.testing.assert_array_equal(model.energy_values(z[:,0],z[:,1:]),e)
    np.testing.assert_array_equal(restored.jets(z[:,0],z[:,1:])[0],e)
    step=1e-5
    for j in range(3):
        delta=np.eye(3)[j]*step
        ep,gp,_=model.jets((z+delta)[:,0],(z+delta)[:,1:])
        em,gm,_=model.jets((z-delta)[:,0],(z-delta)[:,1:])
        np.testing.assert_allclose((ep-em)/(2*step),g[:,j],atol=1e-8)
        np.testing.assert_allclose((gp-gm)/(2*step),h[:,:,j],atol=1e-7)
    np.testing.assert_array_equal(h,h.transpose(0,2,1))


def test_coherence_regions_preserve_c2_and_retained_jets():
    model=response('R')
    r=np.array(model.record['radii']);q=np.zeros((len(r),2))
    e,g,_=model.jets(r,q)
    np.testing.assert_allclose(e,model.record['energies'],atol=1e-14)
    np.testing.assert_allclose(g[:,0],model.record['radial_derivatives'],atol=1e-14)
    np.testing.assert_allclose(g[:,1:],model.record['angular_derivatives'],atol=1e-14)
    # The stencil change affects nodal derivatives, never continuity of H.
    left=model.jets(np.array([2.3-1e-9]),np.array([[.04,-.02]]))
    right=model.jets(np.array([2.3+1e-9]),np.array([[.04,-.02]]))
    for a,b in zip(left,right):np.testing.assert_allclose(a,b,atol=1e-5)
    with pytest.raises(ValueError):model.jets(np.array([1.9]),np.zeros((1,2)))


def test_inactive_boundary_points_do_not_collapse_inner_angular_support():
    from matrix_architect.contact_scan import contact_patch_angular_radius
    poses=np.array([[0.,0.],[.01,0.],[1.,0.]])
    radii=np.array([2.1,2.5,2.2])
    assert contact_patch_angular_radius(poses,radii,np.zeros(2),2.5)==pytest.approx(.45)
    radii[1]=2.3
    assert contact_patch_angular_radius(poses,radii,np.zeros(2),2.5)==pytest.approx(.0045)
