"""Native baseline, independent OpenMM cross forces, rigid derivatives/restart."""
import argparse,json,platform
from pathlib import Path
import numpy as np
from matrix_mifune import RigidBodyState,RigidBodyVelocityVerlet,RigidBodyBAOABLangevin,AMU_TO_ELECTRON_MASS
from matrix_zaff.tip3p_fb import tip3p_fb_parameters,ANGSTROM_TO_BOHR
from fixed_indole_water import FixedIndoleWater
from prepare import atomic_json,sha

def main():
 p=argparse.ArgumentParser();p.add_argument('parameters',type=Path);p.add_argument('geometry',type=Path);p.add_argument('output',type=Path);a=p.parse_args();assert platform.node()=='oracle.sns.it'
 params=json.loads(a.parameters.read_text());xyz=np.array([[float(x) for x in l.split()[1:4]] for l in a.geometry.read_text().splitlines()[2:18]])*ANGSTROM_TO_BOHR;xyz-=xyz.mean(axis=0);w=tip3p_fb_parameters();ref=w.reference_geometry_bohr();direction=xyz[9]-xyz[0];direction/=np.linalg.norm(direction);normal=np.array([0.,0.,1.]);normal-=normal.dot(direction)*direction;normal/=np.linalg.norm(normal);rotation=np.column_stack([direction,normal,np.cross(direction,normal)]);waters=np.array([ref@rotation.T+xyz[9]+direction*(1.9*ANGSTROM_TO_BOHR),ref+[15,1,6]])
 field=FixedIndoleWater(params,[22,21,20],2,require_fmm=False);allxyz=np.vstack([xyz,waters.reshape(-1,3)]);ec,elj,gradient=field.cross_energy_gradient(allxyz)
 # OpenMM NonbondedForce is an independent implementation, including its
 # own unit conversions. Subtraction removes all intramolecular constants.
 import openmm
 from openmm import unit
 sigma_sol=np.array([2*r['rmin_half_angstrom']/2**(1/6) for r in params['solute_atoms']])*.1;epsilon_sol=np.array([r['epsilon_kcal_mol'] for r in params['solute_atoms']])*4.184
 charges=np.r_[field.q,field.water.charges];sigma=np.r_[sigma_sol,np.tile([w.oxygen_sigma_angstrom*.1,0.,0.],2)];epsilon=np.r_[epsilon_sol,np.tile([w.oxygen_epsilon_kcal_per_mol*4.184,0.,0.],2)]
 def evaluate(ids):
  system=openmm.System();force=openmm.NonbondedForce();force.setNonbondedMethod(force.NoCutoff)
  for i in ids:system.addParticle(1.);force.addParticle(charges[i],sigma[i],epsilon[i])
  system.addForce(force);integ=openmm.VerletIntegrator(.001);context=openmm.Context(system,integ,openmm.Platform.getPlatformByName('Reference'));context.setPositions(allxyz[ids]*.0529177210903)
  state=context.getState(getEnergy=True,getForces=True);energy=state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)/2625.4996394799;grad=-state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)*.0529177210903/2625.4996394799;del context,integ;return energy,grad
 ef,gf=evaluate(np.arange(22));es,gs=evaluate(np.arange(16));ew,gw=evaluate(np.arange(16,22));native_g=gf.copy();native_g[:16]-=gs;native_g[16:]-=gw
 np.testing.assert_allclose(ec+elj,ef-es-ew,atol=2e-10,rtol=0);np.testing.assert_allclose(gradient,native_g,atol=2e-10,rtol=0)
 # Total field derivative under independent rigid translations and rotations.
 full=field.energy_gradient(allxyz);errors=[];step=1e-5
 for body in range(2):
  for axis in range(3):
   indices=slice(16+body*3,19+body*3);plus=allxyz.copy();minus=allxyz.copy();plus[indices,axis]+=step;minus[indices,axis]-=step
   numerical=(field.energy_gradient(plus).energy_hartree-field.energy_gradient(minus).energy_hartree)/(2*step);errors.append(abs(numerical-full.gradient_hartree_per_bohr[indices,axis].sum()))
 for body in range(2):
  indices=slice(16+body*3,19+body*3);center=allxyz[indices].mean(axis=0);relative=allxyz[indices]-center
  for axis in range(3):
   unit_axis=np.eye(3)[axis];k=np.array([[0,-unit_axis[2],unit_axis[1]],[unit_axis[2],0,-unit_axis[0]],[-unit_axis[1],unit_axis[0],0]])
   rotation=np.eye(3)+np.sin(step)*k+(1-np.cos(step))*(k@k);plus=allxyz.copy();minus=allxyz.copy();plus[indices]=center+relative@rotation.T;minus[indices]=center+relative@rotation
   numeric=(field.energy_gradient(plus).energy_hartree-field.energy_gradient(minus).energy_hartree)/(2*step);analytic=np.cross(relative,full.gradient_hartree_per_bohr[indices]).sum(axis=0)[axis];errors.append(abs(numeric-analytic))
 assert max(errors)<1e-7
 zero=json.loads(json.dumps(params))
 for atom in zero['solute_atoms']:atom['charge_e']=0.;atom['epsilon_kcal_mol']=0.
 water_limit=FixedIndoleWater(zero,[22,21,20],2,require_fmm=False);base=water_limit.water.energy_gradient(allxyz[16:]);test=water_limit.energy_gradient(allxyz)
 np.testing.assert_allclose(base.energy_hartree,test.energy_hartree,atol=1e-12,rtol=0);np.testing.assert_allclose(base.gradient_hartree_per_bohr,test.gradient_hartree_per_bohr[16:],atol=1e-12,rtol=0)
 masses=[np.array([14.0067 if r['element']=='N' else 12.0107 if r['element']=='C' else 1.007947 for r in params['solute_atoms']])*AMU_TO_ELECTRON_MASS]+[np.array([w.oxygen_mass_dalton,w.hydrogen_mass_dalton,w.hydrogen_mass_dalton])*AMU_TO_ELECTRON_MASS]*2
 state=RigidBodyState.from_body_geometries([xyz]+list(waters),masses,mobile_bodies=np.array([False,True,True]));initial_core=state.atomic_coordinates_bohr()[:16].copy();vv=RigidBodyVelocityVerlet.from_femtoseconds(.5);trajectory=[]
 for i in range(100):state,d=vv.step(state,field);trajectory.append(d.potential_energy_hartree+d.kinetic_energy_hartree)
 np.testing.assert_array_equal(initial_core,state.atomic_coordinates_bohr()[:16]);drift=float(np.ptp(trajectory)*627.5094740631/2);assert drift<.01
 # Stochastic continuation must preserve both OU streams and rigid topology.
 thermostat=RigidBodyBAOABLangevin.from_femtoseconds(1.,300.,.001,.001,initial_seed=73)
 for i in range(10):state,_=thermostat.step(state,field)
 saved=RigidBodyState.from_state_dict(json.loads(json.dumps(state.state_dict())));restored=FixedIndoleWater(params,[22,21,20],2,require_fmm=False)
 for i in range(10):state,_=thermostat.step(state,field);saved,_=thermostat.step(saved,restored)
 np.testing.assert_array_equal(state.atomic_coordinates_bohr(),saved.atomic_coordinates_bohr());np.testing.assert_array_equal(initial_core,state.atomic_coordinates_bohr()[:16]);assert state.rng_state==saved.rng_state
 result=dict(status='PASS',host=platform.node(),driver_sha256=sha(__file__),evaluator_sha256=sha(Path(__file__).with_name('fixed_indole_water.py')),parameter_sha256=sha(a.parameters),OpenMM_cross_energy_error_hartree=float(abs(ec+elj-ef+es+ew)),OpenMM_cross_gradient_max_error=float(np.max(abs(gradient-native_g))),total_rigid_translation_rotation_gradient_max_error=max(errors),native_water_only_limit=True,NVE_energy_range_kcal_mol_per_water=drift,stochastic_restart_bitwise_equal=True,fixed_solute_bitwise_equal=True,scope='Two-water independent force and rigid-integration qualification; dense-liquid equilibration is separate.')
 atomic_json(a.output,result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
