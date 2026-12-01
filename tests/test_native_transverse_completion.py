from types import SimpleNamespace
import numpy as np
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_architect.native_transverse_completion import C4CartesianPath,TransverseNativeDisplacement
from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic
from matrix_architect.native_local_field import NativeLocalField


class Kernel:
    def value(self,x):
        u,v=x.flat[:2];r=1+u
        j=np.zeros((x.size,2));j[0,0]=1/r**2;j[1,1]=np.cos(v)
        h=np.zeros((x.size,x.size,2));h[0,0,0]=-2/r**3;h[1,1,1]=-np.sin(v)
        return np.array([1-1/r,np.sin(v)]),j,h


def progress(x):
    g=np.zeros(x.size);g[0]=BOHR_TO_ANGSTROM
    return SimpleNamespace(value=float(x.flat[0]),gradient_per_bohr=g,hessian_per_bohr2=np.zeros((x.size,x.size)))


def test_transverse_chain_rule_and_zero_energy_gradient_hessian_on_path():
    s=np.linspace(-.8,.8,9);x=np.zeros((len(s),2,3));v=np.zeros_like(x)
    x[:,0,0]=s;x[:,0,1]=.2*s*s;v[:,0,0]=1.;v[:,0,1]=.4*s
    curve=C4CartesianPath(s,x,v)
    kernel=TransverseNativeDisplacement(Kernel(),progress,curve,[[0.,1.]])
    point=curve(.1).copy();point.flat[1]+=.03
    z,j,h=kernel.value(point);step=1e-5
    for i,d in enumerate(np.eye(6)*step):
        plus=kernel.value(point+d.reshape(point.shape));minus=kernel.value(point-d.reshape(point.shape))
        np.testing.assert_allclose(j[i],(plus[0]-minus[0])/(2*step),atol=1e-8)
        np.testing.assert_allclose(h[:,i,:],(plus[1]-minus[1])/(2*step),atol=1e-7)
    polynomial=NativeCoordinateQuartic(np.zeros((1,1)),np.full((1,)*3,2.),np.full((1,)*4,3.))
    field=NativeLocalField(('H','H'),kernel,0.,[0.],[[0.]],polynomial)
    for t in np.linspace(-.7,.7,21):
        p=field(curve(t))
        assert abs(p.energy_hartree)<1e-15
        np.testing.assert_allclose(p.gradient_hartree_per_bohr,0.,atol=1e-13)
        np.testing.assert_allclose(p.hessian_hartree_per_bohr2,0.,atol=1e-12)
