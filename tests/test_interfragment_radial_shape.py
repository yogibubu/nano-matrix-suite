import numpy as np
import pytest
from matrix_zaff.interfragment_radial_shape import ShapePreservingInterfragment


@pytest.mark.parametrize('zero', [-.5, 0., .25])
@pytest.mark.parametrize('degree', [0, 3, 8])
def test_exact_radial_branch_sign_and_limits(zero, degree):
    if zero >= 4/(degree+5):
        pytest.skip('inner-repulsion condition')
    field = ShapePreservingInterfragment(((0,1),),(0,),
        np.arange(1,degree+2)[None]*.01,[zero],1.,'independent radial identity')
    report = field.radial_shape_certificate()
    assert report['passed']
    assert report['groups'][0]['branch'] == ('single_well' if zero > 0 else 'repulsive')
    minimum = 1/zero-1 if zero > 0 else None
    for radius in (.001,.4,1.3,4.,100.):
        e,g,h = field.cartesian_jet(np.array([[0.,0.,0.],[radius,0.,0.]]))
        if minimum is None:
            assert e > 0 and g[3] < 0
        else:
            assert g[3]*(radius-minimum) > 0
    assert field(np.array([[[0.,0.,0.],[1e7,0.,0.]]]))[0] < 1e-25
    if minimum:
        e,g,h = field.cartesian_jet(np.array([[0.,0.,0.],[minimum,0.,0.]]))
        assert e < 0 and abs(g).max() < 1e-14 and h[3,3] > 0


def test_algebraic_derivatives_and_rigid_covariance():
    from scipy.spatial.transform import Rotation
    field = ShapePreservingInterfragment(((0,2),(1,2)),(0,1),
        [[.2,.4,.1,.3],[.1,.2,.3,.1]],[-.3,.2],1.2,'independent Cartesian derivative check')
    xyz = np.array([[0.,0.,0.],[1.,.3,-.2],[2.3,-.4,.7]])
    energy,g,h = field.cartesian_jet(xyz); step = 1e-4
    dx = np.eye(xyz.size)*step; value = lambda d: field((xyz.ravel()+d).reshape(1,-1,3))[0]
    fdg = np.array([(value(d)-value(-d))/(2*step) for d in dx])*.529177210903
    fdh = np.array([(field.cartesian_jet((xyz.ravel()+d).reshape(-1,3))[1]
                    -field.cartesian_jet((xyz.ravel()-d).reshape(-1,3))[1])/(2*step)
                    for d in dx]).T*.529177210903
    np.testing.assert_allclose(g,fdg,atol=2e-12)
    np.testing.assert_allclose(h,fdh,atol=2e-12)
    np.testing.assert_allclose(field.gradient_design(xyz[None])[0]@field.positive_amplitudes_hartree.ravel(),g,atol=1e-16)
    rotation = Rotation.from_rotvec([.3,-.4,.2]).as_matrix()
    moved = xyz@rotation+[2.,-3.,1.]
    e2,g2,h2 = field.cartesian_jet(moved)
    np.testing.assert_allclose(energy,e2,atol=1e-16)
    np.testing.assert_allclose(g2.reshape(-1,3),g.reshape(-1,3)@rotation,atol=1e-16)
    transform = np.kron(np.eye(3),rotation)
    np.testing.assert_allclose(h2,transform.T@h@transform,atol=1e-16)
    restored = ShapePreservingInterfragment.from_dict(field.to_dict())
    assert field.potential_id == restored.potential_id
    np.testing.assert_array_equal(field(xyz[None]),restored(xyz[None]))


def test_invalid_inner_branch_and_negative_amplitudes_are_rejected():
    for a,z in [([[-.1,.1]],[-.2]), ([[.1,.1]],[.9])]:
        with pytest.raises(ValueError,match='inner branch'):
            ShapePreservingInterfragment(((0,1),),(0,),a,z,1.,'invalid shape')
