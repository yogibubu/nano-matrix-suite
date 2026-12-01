import numpy as np
import pytest
from scipy.linalg import null_space
from scipy.spatial.transform import Rotation
from matrix_smith.eckart_alignment import EckartAlignment
from matrix_architect.eckart_invariant_field import EckartInvariantField,EckartInvariantProgress
from matrix_architect.native_pic_field import NativePicPoint
from matrix_chem import BOHR_TO_ANGSTROM
from types import SimpleNamespace


REF=np.array([[0.,0.,0.],[1.,.3,0.],[.1,.8,.4]])
MASS=np.array([12.,1.,16.])


class Field:
    atoms=('C','H','O')
    def __call__(self,xyz):
        x=xyz.ravel();g=np.arange(1,10)*.01+2*x+.4*x**3
        return NativePicPoint(float(np.arange(1,10)@x*.01+x@x+.1*np.sum(x**4)),
            g*BOHR_TO_ANGSTROM,np.diag(2+1.2*x*x)*BOHR_TO_ANGSTROM**2)


def test_eckart_alignment_analytic_twojet_and_translation_nullspace():
    alignment=EckartAlignment(REF,MASS);xyz=REF+np.arange(9).reshape(3,3)*.008
    x,a,b=alignment.jet(xyz);step=1e-5
    for i,e in enumerate(np.eye(9)*step):
        plus,ap,_=alignment.jet(xyz+e.reshape(3,3));minus,am,_=alignment.jet(xyz-e.reshape(3,3))
        np.testing.assert_allclose(a[:,i],((plus-minus)/(2*step)).ravel(),atol=1e-9)
        np.testing.assert_allclose(b[:,:,i],(ap-am)/(2*step),atol=2e-9)
    np.testing.assert_allclose(alignment.rigid@(x-REF).ravel(),0.,atol=1e-14)
    np.testing.assert_allclose(alignment.rigid@a,0.,atol=1e-14)
    np.testing.assert_allclose(a@np.tile(np.eye(3),(3,1)),0.,atol=1e-14)
    np.testing.assert_allclose(b,b.swapaxes(1,2),atol=1e-14)


def test_invariant_field_derivatives_and_finite_rigid_covariance():
    field=EckartInvariantField(Field(),REF,MASS);xyz=REF+np.arange(9).reshape(3,3)*.006
    point=field(xyz);step=1e-5
    for i,e in enumerate(np.eye(9)*step):
        plus=field(xyz+e.reshape(3,3));minus=field(xyz-e.reshape(3,3))
        assert point.gradient_hartree_per_bohr[i]==pytest.approx((plus.energy_hartree-minus.energy_hartree)/(2*step)*BOHR_TO_ANGSTROM,abs=1e-9)
        np.testing.assert_allclose(point.hessian_hartree_per_bohr2[:,i],
            (plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step)*BOHR_TO_ANGSTROM,atol=1e-9)
    rotation=Rotation.from_rotvec([.7,-.5,.3]).as_matrix()
    rotated=field(xyz@rotation+3.7);transform=np.kron(np.eye(3),rotation.T)
    assert rotated.energy_hartree==pytest.approx(point.energy_hartree,abs=1e-13)
    np.testing.assert_allclose(rotated.gradient_hartree_per_bohr,transform@point.gradient_hartree_per_bohr,atol=2e-13)
    np.testing.assert_allclose(rotated.hessian_hartree_per_bohr2,transform@point.hessian_hartree_per_bohr2@transform.T,atol=2e-13)


def test_eckart_slice_retains_all_native_intrinsic_orders():
    field=Field();invariant=EckartInvariantField(field,REF,MASS)
    a=null_space(invariant.alignment.rigid)
    for value in (-.1,-.03,0.,.03,.1):
        xyz=REF+(a@np.array([value,-.7*value,.2*value])).reshape(3,3)
        p=field(xyz);q=invariant(xyz)
        assert p.energy_hartree==pytest.approx(q.energy_hartree,abs=2e-14)
        np.testing.assert_allclose(a.T@p.gradient_hartree_per_bohr,a.T@q.gradient_hartree_per_bohr,atol=2e-14)
        np.testing.assert_allclose(a.T@p.hessian_hartree_per_bohr2@a,a.T@q.hessian_hartree_per_bohr2@a,atol=2e-14)


def test_progress_uses_same_cartesian_chain_and_rejects_singular_rotation():
    class Progress:
        def value(self,x):return Field()(x).energy_hartree
        def __call__(self,x):
            p=Field()(x)
            return SimpleNamespace(value=p.energy_hartree,gradient_per_bohr=p.gradient_hartree_per_bohr,hessian_per_bohr2=p.hessian_hartree_per_bohr2)
    p=EckartInvariantProgress(Progress(),REF,MASS);f=EckartInvariantField(Field(),REF,MASS)
    xyz=REF+np.arange(9).reshape(3,3)*.006;a=p(xyz);b=f(xyz)
    assert a.value==pytest.approx(b.energy_hartree)
    np.testing.assert_allclose(a.gradient_per_bohr,b.gradient_hartree_per_bohr)
    np.testing.assert_allclose(a.hessian_per_bohr2,b.hessian_hartree_per_bohr2)
    with pytest.raises(ValueError,match='singular'):
        EckartAlignment(np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]]),MASS).jet(np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]]))


def test_invariant_native_kernel_second_derivative_in_angstrom_units():
    from matrix_architect.eckart_invariant_field import EckartInvariantKernel
    class Kernel:
        def value(self,xyz):
            x=xyz.ravel();u=np.array([x[0]+.1*x[3]**2,x[4]])
            j=np.zeros((9,2));j[0,0]=j[4,1]=1.;j[3,0]=.2*x[3]
            h=np.zeros((9,9,2));h[3,3,0]=.2
            return u,j,h
    kernel=EckartInvariantKernel(Kernel(),REF,MASS);xyz=REF+np.arange(9).reshape(3,3)*.006
    u,j,h=kernel.value(xyz);step=1e-5
    for i,e in enumerate(np.eye(9)*step):
        up,jp,_=kernel.value(xyz+e.reshape(3,3));um,jm,_=kernel.value(xyz-e.reshape(3,3))
        np.testing.assert_allclose(j[i],(up-um)/(2*step),atol=1e-9)
        np.testing.assert_allclose(h[:,i,:],(jp-jm)/(2*step),atol=2e-9)
    r=Rotation.from_rotvec([.7,-.5,.3]).as_matrix()
    np.testing.assert_allclose(kernel.value(xyz@r+3.7)[0],u,atol=2e-14)
