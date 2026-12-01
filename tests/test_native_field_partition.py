import numpy as np
import pytest
from types import SimpleNamespace
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_architect.native_pic_field import NativePicPoint
from matrix_architect.native_exchange_partition import NativeFieldPartition
from matrix_architect.native_local_field import NativeLocalField


class PolynomialField:
    atoms=('H','H')
    def __init__(self,coeff):self.f=np.polynomial.Polynomial(coeff)
    def __call__(self,xyz):
        x=xyz.flat[0];g=np.zeros(xyz.size);h=np.zeros((xyz.size,xyz.size))
        g[0]=self.f.deriv(1)(x)*BOHR_TO_ANGSTROM;h[0,0]=self.f.deriv(2)(x)*BOHR_TO_ANGSTROM**2
        return NativePicPoint(float(self.f(x)),g,h)


def progress(xyz):
    g=np.zeros(xyz.size);g[0]=BOHR_TO_ANGSTROM
    return SimpleNamespace(value=float(xyz.flat[0]),gradient_per_bohr=g,hessian_per_bohr2=np.zeros((xyz.size,xyz.size)))


def test_compact_native_partition_positivity_locality_and_anchor_fourjets():
    fields=[PolynomialField([1.,2.,3.,4.,5.]),PolynomialField([2.,-.1,.7,-.2]),PolynomialField([-.5,.3,.8])]
    model=NativeFieldPartition(fields,[-1.,0.,2.],progress)
    for x in np.r_[np.linspace(-1.,2.,101),-1.+1e-10,-1e-10,1e-10,2.-1e-10]:
        w,g,h=model.weights(x)
        assert np.all(w>=0) and np.all(w<=1)
        assert sum(w)==pytest.approx(1.,abs=1e-15)
        assert sum(g)==pytest.approx(0.,abs=1e-15)
        assert sum(h)==pytest.approx(0.,abs=1e-15)
        assert np.count_nonzero(w)<=2
    for i,x in enumerate((-1.,0.,2.)):
        xyz=np.zeros((2,3));xyz.flat[0]=x;p=model(xyz);ref=fields[i](xyz)
        assert p.energy_hartree==pytest.approx(ref.energy_hartree)
        np.testing.assert_allclose(p.gradient_hartree_per_bohr,ref.gradient_hartree_per_bohr)
        np.testing.assert_allclose(p.hessian_hartree_per_bohr2,ref.hessian_hartree_per_bohr2)
    for order in range(1,5):
        assert model.rise.deriv(order)(0.)==pytest.approx(0.,abs=1e-12)
        assert model.rise.deriv(order)(1.)==pytest.approx(0.,abs=1e-12)
    np.testing.assert_array_equal(model.weights(-20.)[0],[1.,0.,0.])
    np.testing.assert_array_equal(model.weights(20.)[0],[0.,0.,1.])


def test_native_partition_cartesian_derivatives_and_source_free_runtime():
    model=NativeFieldPartition([PolynomialField([1.,2.,3.]),PolynomialField([-.5,.3,.8])],[-1.,2.],progress)
    xyz=np.zeros((2,3));xyz.flat[0]=.3;p=model(xyz);step=1e-5
    for i,e in enumerate(np.eye(6)*step):
        plus=model(xyz+e.reshape(2,3));minus=model(xyz-e.reshape(2,3))
        assert p.gradient_hartree_per_bohr[i]==pytest.approx((plus.energy_hartree-minus.energy_hartree)/(2*step)*BOHR_TO_ANGSTROM,abs=1e-8)
        np.testing.assert_allclose(p.hessian_hartree_per_bohr2[:,i],(plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step)*BOHR_TO_ANGSTROM,atol=1e-7)
    assert model.energy(xyz)==pytest.approx(p.energy_hartree)
    with pytest.raises(ValueError):NativeFieldPartition(model.fields,[0.,0.],progress)


def test_general_native_local_field_recovers_cartesian_jet():
    class Kernel:
        def value(self,xyz):
            x,y=xyz.flat[:2];u=np.array([1-1/(1+x),np.sin(y)])
            j=np.zeros((xyz.size,2));j[0,0]=1/(1+x)**2;j[1,1]=np.cos(y)
            h=np.zeros((xyz.size,xyz.size,2));h[0,0,0]=-2/(1+x)**3;h[1,1,1]=-np.sin(y)
            return u,j,h
    kernel=Kernel();xyz=np.zeros((2,3))
    original=NativeLocalField(('H','H'),kernel,1.2,[.2,-.3],[[2.,.1],[.1,3.]])
    p=original(xyz)
    fitted=NativeLocalField.from_cartesian_jet(original.atoms,kernel,xyz,p.energy_hartree,
        p.gradient_hartree_per_bohr/BOHR_TO_ANGSTROM,p.hessian_hartree_per_bohr2/BOHR_TO_ANGSTROM**2)
    np.testing.assert_allclose(fitted.linear,original.linear,atol=1e-15)
    np.testing.assert_allclose(fitted.quadratic,original.quadratic,atol=1e-15)
    xyz.flat[:2]=[.1,-.2]
    np.testing.assert_allclose(fitted(xyz).hessian_hartree_per_bohr2,original(xyz).hessian_hartree_per_bohr2)


def test_disconnected_endpoint_uses_its_own_field_without_reactive_chart():
    class EndpointProgress:
        def value(self,xyz):return -2.
        def __call__(self,xyz):raise ValueError('reactive angular chart singular at separated fragments')
    fields=[PolynomialField([1.,2.,3.]),PolynomialField([-.5,.3,.8])]
    model=NativeFieldPartition(fields,[-1.,2.],EndpointProgress())
    xyz=np.zeros((2,3))
    assert model(xyz).energy_hartree==pytest.approx(fields[0](xyz).energy_hartree)
