"""Parity of the compiled energy plan with the public native energy owner."""
from dataclasses import fields,MISSING

import numpy as np
import pytest

from matrix_architect.native_pic_field import NativePicField,FrozenNativeNonbonded
from matrix_architect.native_coupling_completion import NativeCouplingCompletedField
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan,_coordinates
from matrix_architect.asymptotic_pic import AsymptoticPicFactor,AsymptoticPicCorrection
from matrix_chem.primitive_coordinates import Primitive,eval_primitives
from matrix_chem.primitive_force_field import PrimitiveMMForceField,PrimitiveFunctionalParameter


def _field(model='exppe_from_uff',scale=1.):
    # Only one bonded primitive is needed; four atoms exercise nonbonded paths.
    primitive=Primitive('bond',(0,1))
    parameter=PrimitiveFunctionalParameter('bond',(0,),'bond','morse',1.4,0.,1.,
        (('R0',1.4),('D',.2),('ALPHA',1.8)),'test',None)
    defaults={f.name:0 for f in fields(PrimitiveMMForceField)
        if f.default is MISSING and f.default_factory is MISSING}
    defaults.update(equilibrium_values=np.array([1.4]),primitive_hessian=np.eye(1),
        diagonal_force_constants=np.ones(1),typed_force_constants=np.ones(1),typed_equilibrium_values=np.array([1.4]),
        atomic_types=(),primitive_types=(),primitive_type_ids=('bond',),sparse_typed_hessian=np.eye(1),
        retained_couplings=(),coupling_alerts=(),torsion_fourier_parameters=(),functional_parameters=(parameter,))
    field=PrimitiveMMForceField(**defaults)
    nb=FrozenNativeNonbonded((6,6,6,6),((1,2),(2,3),(3,4)),np.array([.2,-.3,.15,-.05]),
        dict(electrostatic=True,uff_vdw=True,vdw_model=model,one_four_scale=scale,
             electrostatic_model='gaussian_erf_all_pairs',topology_scaling='continuous_erf_paths'), 'test')
    corrections=tuple(AsymptoticPicCorrection(c,(AsymptoticPicFactor(0,'native',power),))
        for power,c in [(2,.03),(3,-.02),(4,.01)])
    return NativePicField((primitive,),field,nb,corrections=corrections,energy_offset_hartree=.123)


@pytest.mark.parametrize('model,scale',[('exppe_from_uff',1.),('exppe_from_uff',.5),('uff_12_6',.5)])
def test_pair_models_and_continuous_paths_match(model,scale):
    field=_field(model,scale);plan=CompiledNativeEnergyPlan(field)
    base=np.array([[0.,0,0],[1.4,0,0],[2.6,.3,0],[3.9,0,.2]])
    xyz=base+np.random.default_rng(81).normal(size=(12,4,3))*.15
    np.testing.assert_allclose(plan.energies(xyz),field.energies(xyz),atol=2e-11,rtol=2e-12)


@pytest.mark.parametrize('preserve',[False,True])
def test_completed_field_and_original_batch_contract(preserve):
    completed=NativeCouplingCompletedField(_field(),baseline_correction_count=1,
        factor_scales=[.3],radius=.6,preserve_nonnegative_terms=preserve)
    plan=CompiledNativeEnergyPlan(completed)
    base=np.array([[0.,0,0],[1.4,0,0],[2.6,.3,0],[3.9,0,.2]])
    xyz=np.tile(base,(12,1,1));xyz[:,1,0]+=np.linspace(-.3,1.,12)
    np.testing.assert_allclose(plan.energies(xyz),completed.energies(xyz),atol=2e-11,rtol=2e-12)
    with pytest.raises(ValueError):plan.energies(xyz,batch_size=0)
    with pytest.raises(ValueError):plan.energies(xyz[0])


def test_primitive_signs_and_units_match_public_values():
    xyz=np.random.default_rng(82).normal(size=(4,3))
    primitives=(Primitive('bond',(0,1)),Primitive('angle',(0,1,2)),
        Primitive('dihedral',(0,1,2,3)),Primitive('out_of_plane',(0,1,2,3)))
    atoms=np.array([[0,1,-1,-1],[0,1,2,-1],[0,1,2,3],[0,1,2,3]])
    np.testing.assert_allclose(_coordinates(xyz,np.array([1,2,3,4]),atoms),
        eval_primitives(primitives,xyz),atol=1e-14,rtol=1e-14)


def test_unsupported_policy_is_rejected():
    field=_field('damped_exppe_from_uff')
    with pytest.raises(NotImplementedError):CompiledNativeEnergyPlan(field)
