"""Only observed derivative orders are constrained at IRC Hessian centers."""
import numpy as np
from matrix_architect.irc_hessian_refinement import IRCChartJet,ProtectedIRCCurve,IRCTransverseRefinedZAFF
from matrix_architect.native_pic_field import NativePicPoint
from matrix_architect import ReactionCoordinateJet


class Parent:
    atoms=('H',)
    def __call__(self,x):
        x=np.asarray(x).ravel()
        return NativePicPoint(float(x@x/2),x,np.eye(3))


def test_EGH_anchor_allows_reactive_cubics_from_Hessian_transport():
    positions=np.array([-1.,-.5,0.,.5,1.]);protected=[0,2,4]
    linear=ProtectedIRCCurve(positions,np.zeros((5,1)),protected_indices=protected)
    quadratic=ProtectedIRCCurve(positions,np.array([0.,0.,0.,.3,0.])[:,None,None],protected_indices=protected)
    def chart(x):return IRCChartJet(np.asarray(x).ravel()[:2],np.eye(3)[:2],np.zeros((2,3,3)))
    def support(x):return ReactionCoordinateJet(1.,np.zeros(3),np.zeros((3,3)))
    model=IRCTransverseRefinedZAFF(Parent(),chart,linear,quadratic,support,transverse_radius=1.)
    x=np.array([-.5,0.,0.]);new=model(x);old=Parent()(x)
    assert new.energy_hartree==old.energy_hartree
    np.testing.assert_allclose(new.gradient_hartree_per_bohr,old.gradient_hartree_per_bohr,atol=1e-14)
    np.testing.assert_allclose(new.hessian_hartree_per_bohr2,old.hessian_hartree_per_bohr2,atol=1e-14)
    step=1e-5;d=np.array([step,0.,0.])
    reactive_cubic=(model(x+d).hessian_hartree_per_bohr2[1,1]-model(x-d).hessian_hartree_per_bohr2[1,1])/(2*step)
    assert abs(reactive_cubic)>.01
    np.testing.assert_allclose(reactive_cubic,quadratic(-.5,1)[0,0],atol=1e-7)
    for s in [-1.,0.,1.]:
        for order in range(5):np.testing.assert_allclose(quadratic.spline(s,nu=order),0.,atol=1e-9)
