import numpy as np
import pytest
from matrix_architect.internal_path_progress import InternalPathProgress


def coordinate_jet(x):
    q=np.array([x.flat[0]+.1*x.flat[1]**2,x.flat[1]])
    j=np.zeros((2,x.size));j[0,0]=1.;j[0,1]=.2*x.flat[1];j[1,1]=1.
    h=np.zeros((2,x.size,x.size));h[0,1,1]=.2
    return q,j,h


def test_curved_internal_progress_chain_rule_and_transverse_sections():
    s=np.linspace(-1.,1.,7);q=np.array([s,.2*s*s]).T
    v=np.array([np.ones(len(s)),.4*s]).T;a=v.copy()
    model=InternalPathProgress(s,q,v,a,coordinate_jet)
    x=np.zeros((2,3));x.flat[:2]=[.2,.07];p=model(x);step=1e-5
    assert model.value(x)==pytest.approx(p.value,abs=1e-14)
    for i,e in enumerate(np.eye(6)*step):
        plus=model(x+e.reshape(x.shape));minus=model(x-e.reshape(x.shape))
        assert p.gradient_per_bohr[i]==pytest.approx((plus.value-minus.value)/(2*step),abs=2e-8)
        np.testing.assert_allclose(p.hessian_per_bohr2[:,i],
            (plus.gradient_per_bohr-minus.gradient_per_bohr)/(2*step),atol=2e-8)
    # A line in the frozen internal transverse hyperplane has constant progress.
    anchor=.3;center=model.center(anchor);normal=model.normal(anchor)
    transverse=np.array([-normal[1],normal[0]])
    for delta in [-.1,0.,.1]:
        value=center+delta*transverse;x=np.zeros((2,3))
        x.flat[1]=value[1];x.flat[0]=value[0]-.1*value[1]**2
        assert model(x).value==pytest.approx(anchor,abs=2e-13)
    # The geometry law, not only the partition windows, must be C4.
    for spline in (model.center,model.normal):
        for order in range(5):
            for knot in s[1:-1]:
                np.testing.assert_allclose(spline(knot-1e-10,order),spline(knot+1e-10,order),atol=2e-6)


def test_progress_rejects_reversed_path():
    with pytest.raises(ValueError):
        InternalPathProgress([0,1],[[0,0],[1,0]],[[1,0],[1,0]],[[-1,0],[-1,0]],coordinate_jet)


def test_nearest_oriented_section_is_not_lost_between_equal_sign_knots():
    s=np.array([-1.,0.,1.,2.]);q=np.column_stack((s,s*s))
    v=np.column_stack((np.ones(4),2*s));b=np.array([0.,0.,0.,2.])
    normals=np.column_stack((1-2*s*b,b))
    def jet(x):
        j=np.zeros((2,6));j[:,:2]=np.eye(2)
        return x.ravel()[:2],j,np.zeros((2,6,6))
    p=InternalPathProgress(s,q,v,normals,jet)
    for delta in (-1e-8,0.,1e-8):
        xyz=np.zeros((2,3));xyz.ravel()[:2]=[1.+delta,1.]
        # Both adjacent interval endpoint values are positive for delta>0.
        # The physical root near s=1 still has negative section derivative.
        assert p.value(xyz)==pytest.approx(1.+delta,abs=1e-12)
        assert p(xyz).value==pytest.approx(p.value(xyz),abs=1e-14)
