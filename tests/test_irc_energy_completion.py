from types import SimpleNamespace
import numpy as np
import pytest
from matrix_chem import BOHR_TO_ANGSTROM as B
from matrix_architect.native_pic_field import NativePicPoint
from matrix_architect.irc_energy_completion import IRCEnergyCompletion


class Base:
    atoms=('H','H')
    def __call__(self,x):
        a,b=x.flat[:2];g=np.zeros(x.size);g[:2]=[2+6*a,.2]
        h=np.zeros((x.size,x.size));h[0,0]=6.
        return NativePicPoint(1+2*a+3*a*a+.2*b,g*B,h*B*B)


class Progress:
    def value(self,x):return float(x.flat[0]+.1*x.flat[1]**2)
    def __call__(self,x):
        g=np.zeros(x.size);g[0]=1.;g[1]=.2*x.flat[1]
        h=np.zeros((x.size,x.size));h[1,1]=.2
        return SimpleNamespace(value=self.value(x),gradient_per_bohr=g*B,hessian_per_bohr2=h*B*B)


def model():return IRCEnergyCompletion(Base(),Progress(),[-2.,-1.,0.,.8,2.],[0.,.2,0.,-.1,0.],protected_orders={-1.:2,0.:4,.8:2})


def test_energy_constraints_protected_jets_and_native_endpoint_limits():
    field=model()
    for s,e in zip(field.positions,[0.,.2,0.,-.1,0.]):
        x=np.zeros((2,3));x.flat[0]=s
        assert field(x).energy_hartree-Base()(x).energy_hartree==pytest.approx(e,abs=1e-14)
    for s,order in field.protected_orders.items():
        for k in range(1,order+1):assert field.correction(s,k)==pytest.approx(0.,abs=1e-9)
    for s in [-10.,10.]:
        x=np.zeros((2,3));x.flat[0]=s
        assert field(x).energy_hartree==Base()(x).energy_hartree


def test_coupled_cartesian_chain_rule():
    field=model();x=np.zeros((2,3));x.flat[:2]=[.3,.2];p=field(x);step=1e-5
    for i,d in enumerate(np.eye(6)*step):
        plus=field(x+d.reshape(x.shape));minus=field(x-d.reshape(x.shape))
        assert p.gradient_hartree_per_bohr[i]==pytest.approx((plus.energy_hartree-minus.energy_hartree)/(2*step)*B,abs=1e-8)
        np.testing.assert_allclose(p.hessian_hartree_per_bohr2[:,i],(plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step)*B,atol=1e-7)
