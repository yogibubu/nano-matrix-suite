"""Native inverse-power stretches must share energy, gradient and Hessian."""
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_chem.primitive_coordinates import Primitive
from matrix_architect.native_pic_field import NativePicField
from matrix_architect.asymptotic_pic import AsymptoticPicCorrection, AsymptoticPicFactor


class ZeroNonbonded:
    atomic_numbers = (6, 1)
    def __call__(self, xyz):
        return SimpleNamespace(total_energy=0., total_gradient=np.zeros(6), total=np.zeros((6,6)))
    def energy(self, xyz):
        return 0.


@pytest.mark.parametrize('power', [1., 2.7, None])
@pytest.mark.parametrize('factor', ['native', 'inverse_distance'])
def test_native_radial_energy_batch_and_analytic_hessian_agree(power, factor):
    values = {'D': .4, 'R0': 1.1, **({'P':power} if power is not None else {'ALPHA':2.3})}
    parameter = SimpleNamespace(primitive_type_id=1,
        form='inverse_power_stretch' if power is not None else 'morse', parameters=tuple(values.items()))
    field = SimpleNamespace(primitive_type_ids=(1,), functional_parameters=(parameter,),
        torsion_fourier_parameters=(), equilibrium_values=np.array([1.1]),
        coupling_reference_values=np.array([1.1]), retained_couplings=())
    primitives = (Primitive('bond',(0,1)),)
    correction = AsymptoticPicCorrection(.07,(AsymptoticPicFactor(0,factor,power=3),))
    runtime = NativePicField(primitives,field,ZeroNonbonded(),corrections=(correction,))
    xyz = np.array([[0.,0.,0.],[1.28,.17,-.08]])
    point = runtime(xyz)
    np.testing.assert_allclose(runtime.energies(np.array([xyz,xyz*1.03])),
        [runtime.energy_gradient(xyz)[0],runtime.energy_gradient(xyz*1.03)[0]], atol=1e-13)
    np.testing.assert_allclose(point.energy_hartree,runtime.energy_gradient(xyz)[0],atol=1e-13)
    h = 1e-5
    gradient = np.array([(runtime.energy_gradient(xyz+h*v.reshape(2,3))[0]
        -runtime.energy_gradient(xyz-h*v.reshape(2,3))[0])/(2*h/BOHR_TO_ANGSTROM)
        for v in np.eye(6)])
    np.testing.assert_allclose(point.gradient_hartree_per_bohr,gradient,atol=2e-10,rtol=2e-7)
    numerical = np.column_stack([(runtime.energy_gradient(xyz+h*v.reshape(2,3))[1]
        -runtime.energy_gradient(xyz-h*v.reshape(2,3))[1])/(2*h/BOHR_TO_ANGSTROM)
        for v in np.eye(6)])
    np.testing.assert_allclose(point.hessian_hartree_per_bohr2,numerical,atol=2e-9,rtol=2e-6)
