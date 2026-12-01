"""Original inverse-power ZAFF functions agree in E/G/H and fit columns."""
from dataclasses import replace
import numpy as np
from tests.test_native_multi_anchor_fit import parent,geometry
from matrix_architect.native_pic_field import NativePicField
from matrix_architect.asymptotic_pic import AsymptoticPicFactor,AsymptoticPicCorrection,asymptotic_pic_bonded_energy_gradient
from matrix_architect.asymptotic_pic_hessian import NativeCorrectionHessianDesign
from matrix_chem import BOHR_TO_ANGSTROM


def test_inverse_power_parent_and_native_products_use_one_function():
    original=parent();parameter=replace(original.field.functional_parameters[0],form='inverse_power_stretch',
        parameters=(('R0',1.1),('D',.2),('P',4.)))
    field=replace(original.field,functional_parameters=(parameter,))
    factor=AsymptoticPicFactor(0,'native',3)
    model=NativePicField(original.primitives,field,original.nonbonded_evaluator,
        corrections=(AsymptoticPicCorrection(.03,(factor,)),))
    kernel=NativeCorrectionHessianDesign(original.primitives,field,[((0,'native',3,1),)])
    for r in [1.,1.1,1.3]:
        x=geometry(r);point=model(x);e,g=asymptotic_pic_bonded_energy_gradient(field,original.primitives,x,corrections=model.corrections)
        np.testing.assert_allclose(point.energy_hartree,e,atol=1e-14)
        np.testing.assert_allclose(point.gradient_hartree_per_bohr,g.ravel()*BOHR_TO_ANGSTROM,atol=1e-14)
        np.testing.assert_allclose(model.energy(x),e,atol=1e-14)
        de,dg,dh=kernel.value(x)
        baseline=NativePicField(original.primitives,field,original.nonbonded_evaluator)(x)
        np.testing.assert_allclose(de*.03,[point.energy_hartree-baseline.energy_hartree],atol=1e-14)
        np.testing.assert_allclose(dh[:,:,0]*.03*BOHR_TO_ANGSTROM**2,
            point.hessian_hartree_per_bohr2-baseline.hessian_hartree_per_bohr2,atol=1e-13)
        step=1e-5;d=np.zeros_like(x);d[1,0]=step
        numerical=(model(x+d).gradient_hartree_per_bohr-model(x-d).gradient_hartree_per_bohr)/(2*step)*BOHR_TO_ANGSTROM
        np.testing.assert_allclose(point.hessian_hartree_per_bohr2[:,3],numerical,atol=1e-8,rtol=2e-7)
