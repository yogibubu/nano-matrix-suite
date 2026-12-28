"""Small construction-rule regressions; no molecular optimization or QM."""
from dataclasses import replace
import math
import numpy as np
from matrix_zaff.synthon_nonbonded import SynthonDescriptor
from matrix_zaff.synthon_torsion import compile_gfnff_synthon_torsion,load_gfnff_parameter_bundle

def descriptor(z,q=0.,cn=3.,domains=3.,pi=0.):
 return SynthonDescriptor(z,(q,cn,domains,.76,1.2,.5,.1,.05,3.,pi,0.))

def resolve(ds,bo=1.3):
 return compile_gfnff_synthon_torsion(ds,(0,1,2,3),central_bond_order=bo,
  construction_policy="gfnff-neutral",
  reference_coordinates_angstrom=np.array([[2.8,.7,0.],[2.5,0.,0.],[0.,0.,0.],[-.7,2.4,.1]]))

def test_cm5_does_not_drive_source_topological_eeq_factor():
 ds=[descriptor(1,.4,1.,1.),descriptor(8,-.6),descriptor(57,2.,4.,4.),descriptor(8,-.6)]
 before=tuple(ds);a=resolve(ds);ds[1]=descriptor(8,-.2);ds[2]=descriptor(57,.7,4.,4.);b=resolve(ds)
 assert a['source_components']['charge_factor']==b['source_components']['charge_factor']==1.
 assert a['terms']==b['terms'];assert before[1].values[0]==-.6
 assert a['source_components']['charge_policy']=='NEUTRAL_WITH_CM5_NO_TOPOLOGICAL_EEQ_SUBSTITUTION'

def test_metal_superunit_mayer_does_not_create_pi_barrier():
 ds=[descriptor(1,.4,1.,1.),descriptor(8,-.6),descriptor(57,2.,4.,4.),descriptor(8,-.6)]
 a=resolve(ds,1.3);b=resolve(ds,1.9)
 assert a['source_components']['central_metal_bond']
 assert a['source_components']['pi_factor']==b['source_components']['pi_factor']==0.
 assert a['terms']==b['terms'];assert a['terms'][0]['periodicity']==1

def test_nonmetal_pi_and_saturated_bonds_remain_distinct():
 pi=[descriptor(1,cn=1.,domains=1.),descriptor(6,pi=.9),descriptor(6,pi=.9),descriptor(1,cn=1.,domains=1.)]
 assert resolve(pi,1.9)['terms'][0]['periodicity']==2
 saturated=[pi[0],descriptor(6,domains=4.),descriptor(6,domains=4.),pi[3]]
 assert resolve(saturated,1.09)['terms'][0]['periodicity']==3

def test_damping_types_and_runtime_atoms_use_same_source_kernel_order():
 ds=[descriptor(1,cn=1.,domains=1.),descriptor(8),descriptor(57,cn=4.,domains=4.),descriptor(8)]
 xyz=np.array([[2.8,.7,0.],[2.5,0.,0.],[0.,0.,0.],[-.7,2.4,.1]])
 record=resolve(ds);order=[0,2,1,3];r=load_gfnff_parameter_bundle().covalent_radii_bohr[np.array([ds[i].atomic_number for i in order])-1]
 distance=np.linalg.norm(np.diff(xyz[order],axis=0),axis=1)/.529177210903
 damping=float(np.prod(1./(1.+(distance**2/(.505*(r[:-1]+r[1:])**2))**2)))
 assert record['atoms']==order and record['chemical_atoms']==[0,1,2,3]
 np.testing.assert_allclose(record['source_components']['gfnff_reference_radial_damping'],damping,rtol=1.e-13)
 np.testing.assert_allclose(record['terms'][0]['amplitude_hartree'],record['source_components']['undamped_primary_amplitude_hartree']*damping,rtol=1.e-13)


def test_retained_option_is_explicit_and_does_not_change_default():
 import pytest
 ds=[descriptor(1,cn=1.,domains=1.),descriptor(6,.2,domains=4.),
     descriptor(6,-.3,domains=4.),descriptor(1,cn=1.,domains=1.)]
 kwargs=dict(central_bond_order=1.09,reference_coordinates_angstrom=
             np.array([[2.8,.7,0.],[2.5,0.,0.],[0.,0.,0.],[-.7,2.4,.1]]))
 default=compile_gfnff_synthon_torsion(ds,(0,1,2,3),**kwargs)
 canonical=compile_gfnff_synthon_torsion(ds,(0,1,2,3),construction_policy="oracle-chemical",**kwargs)
 assert default==canonical
 retained=compile_gfnff_synthon_torsion(ds,(0,1,2,3),construction_policy="gfnff-neutral",**kwargs)
 assert retained['construction_policy']=='gfnff-neutral'
 assert retained['construction_reference']=='19040caa5'
 assert retained['source_components']['charge_factor']==1.
 assert canonical['source_components']['charge_factor']==pytest.approx(1.72)
 with pytest.raises(ValueError,match='cannot be combined'):
  compile_gfnff_synthon_torsion(ds,(0,1,2,3),construction_policy="gfnff-neutral",
   torsion_rule=canonical['torsion_chemical_rule'],**kwargs)
 with pytest.raises(ValueError,match='unknown torsion construction'):
  compile_gfnff_synthon_torsion(ds,(0,1,2,3),construction_policy="automatic",**kwargs)


def test_architect_preserves_retained_kernel_order_through_serialization():
 import json
 from matrix_architect.seed_compiler import compile_zaff_seed_model
 from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime
 xyz=np.array([[0.,0.,0.],[1.5,0.,0.],[2.1,1.3,0.],[3.5,1.3,.5]])
 kwargs=dict(cm5_charges=[0.]*4,mayer_bond_orders={(0,1):1.,(1,2):1.,(2,3):1.})
 canonical=compile_zaff_seed_model(['C']*4,xyz,**kwargs)
 retained=compile_zaff_seed_model(['C']*4,xyz,torsion_construction_policy='gfnff-neutral',**kwargs)
 assert canonical['torsions'] and retained['torsions']
 for term in canonical['torsions']:
  assert term['atoms']==term['chemical_atoms']
  assert term['construction_policy']=='oracle-chemical'
 for term in retained['torsions']:
  chemical=term['chemical_atoms']
  assert term['atoms']==[chemical[i] for i in [0,2,1,3]]
  assert term['construction_policy']=='gfnff-neutral'
 # The shared runtime consumes the serialized order, including all three radial factors.
 before=json.dumps(retained,sort_keys=True)
 runtime=ZaffSeedDynamicsRuntime(json.loads(before))
 value=runtime.evaluate(xyz)
 direction=np.sin(np.arange(xyz.size)+.3).reshape(xyz.shape)
 step=1.e-5;bohr=.529177210903
 plus=runtime.evaluate(xyz+step*bohr*direction)
 minus=runtime.evaluate(xyz-step*bohr*direction)
 np.testing.assert_allclose(value.gradient_hartree_per_bohr@direction.ravel(),
  (plus.energy_hartree-minus.energy_hartree)/(2*step),rtol=2.e-6,atol=2.e-9)
 assert before==json.dumps(retained,sort_keys=True)
