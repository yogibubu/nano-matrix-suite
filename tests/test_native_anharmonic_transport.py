import numpy as np
import pytest
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_architect.native_local_field import NativeLocalField
from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic
from matrix_architect.native_anharmonic_transport import complete_native_anchor


class Kernel:
    def value(self,xyz):
        j=np.zeros((xyz.size,2));j[0,0]=j[1,1]=1.
        return np.array(xyz.flat[:2]),j,np.zeros((xyz.size,xyz.size,2))


def test_stationary_completion_preserves_local_jet_and_transports_higher_terms():
    atoms=('H','H');kernel=Kernel();xyz=np.zeros((2,3));t=np.eye(6)[0]
    target=NativeLocalField(atoms,kernel,2.,[.1,.2],[[4.,0.],[0.,2.]])
    def donor(h,c):
        quadratic=np.diag([4.,h]);cubic=np.zeros((2,)*3);cubic[1,1,1]=c
        quartic=np.zeros((2,)*4);quartic[1,1,1,1]=8.
        return NativeLocalField(atoms,kernel,-3.,np.zeros(2),quadratic,
            NativeCoordinateQuartic(quadratic,cubic,quartic))
    completed,audit=complete_native_anchor(target,xyz,[1.,1.],t,donor(1.,6.),donor(3.,18.))
    assert audit['minimum_weight']==pytest.approx(.5)
    p=completed(xyz);reference=target(xyz)
    assert p.energy_hartree==pytest.approx(reference.energy_hartree)
    np.testing.assert_allclose(p.gradient_hartree_per_bohr,reference.gradient_hartree_per_bohr,atol=1e-15)
    np.testing.assert_allclose(p.hessian_hartree_per_bohr2,reference.hessian_hartree_per_bohr2,atol=1e-15)
    delta=np.zeros_like(xyz);delta.flat[1]=1e-4
    cubic=(completed(xyz+delta).hessian_hartree_per_bohr2[1,1]-completed(xyz-delta).hessian_hartree_per_bohr2[1,1])/(2e-4)*BOHR_TO_ANGSTROM
    assert cubic==pytest.approx(12*BOHR_TO_ANGSTROM**3,abs=1e-9)
