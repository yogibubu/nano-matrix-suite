"""Independent virtual-site, force and published mixing checks on real packing."""
import argparse,json,platform,subprocess
from pathlib import Path
import numpy as np
from matrix_mifune import RigidBodyState
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR
from fixed_pyridine_water import FixedPyridineWater

def main():
 p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('parameters',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 assert platform.node()=='oracle.sns.it' or (platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14')
 prep=json.loads((a.prepared/'prepared.json').read_text());params=json.loads(a.parameters.read_text());r=prep['replicas'][0];state=RigidBodyState.from_state_dict(json.loads((a.prepared/'replica_1/initial_state.json').read_text()));x=state.atomic_coordinates_bohr();f=FixedPyridineWater(params,prep['ellipsoid_semiaxes_angstrom'],r['water_count']);value=f.energy_gradient(x)
 site,parents,jac=f.virtual_site(x[:11]);n=parents[0]
 assert abs(np.linalg.norm(site-x[n])/ANGSTROM_TO_BOHR-.38)<1e-12;assert abs(f.q.sum())<1e-12
 errors=[];step=1e-5
 # Include all three defining atoms and real water sites; moving a parent
 # changes the VS and therefore tests its full force redistribution.
 for atom in parents:
  for axis in range(3):
   plus=x.copy();minus=x.copy();plus[atom,axis]+=step;minus[atom,axis]-=step
   numerical=(f.energy_gradient(plus).energy_hartree-f.energy_gradient(minus).energy_hartree)/(2*step)
   errors.append(abs(numerical-value.gradient_hartree_per_bohr[atom,axis]))
 # The water owner is defined on rigid geometries. Check its translations
 # and rotations, keeping both bond lengths and angle exactly fixed.
 for index in [0,1]:
  atoms=slice(11+3*index,14+3*index);water=x[atoms];center=water.mean(axis=0);local=water-center
  for axis in np.eye(3):
   plus=x.copy();minus=x.copy();plus[atoms]+=step*axis;minus[atoms]-=step*axis
   numerical=(f.energy_gradient(plus).energy_hartree-f.energy_gradient(minus).energy_hartree)/(2*step)
   errors.append(abs(numerical-float(np.sum(value.gradient_hartree_per_bohr[atoms]*axis))))
   plus=x.copy();minus=x.copy()
   for sign,dest in [(1,plus),(-1,minus)]:
    angle=sign*step
    dest[atoms]=center+local*np.cos(angle)+np.cross(axis,local)*np.sin(angle)+np.outer(local@axis,axis)*(1-np.cos(angle))
   numerical=(f.energy_gradient(plus).energy_hartree-f.energy_gradient(minus).energy_hartree)/(2*step)
   errors.append(abs(numerical-float(np.sum(value.gradient_hartree_per_bohr[atoms]*np.cross(axis,local)))))
 assert max(errors)<1e-7,errors
 # Direct LJ sum in sigma units, independent of the contact-radius algebra.
 aug=np.vstack([x[:11],site,x[11:]]);physical=aug[:11];oxygen=aug[12::3];distance=np.linalg.norm(physical[:,None]-oxygen[None,:],axis=-1)
 sigma=2*np.array([r['rmin_half_angstrom'] for r in params['solute_atoms']])*ANGSTROM_TO_BOHR/2**(1/6)
 mixed=np.sqrt(sigma[:,None]*f.water.sigma_bohr)
 eps=np.sqrt((np.array([r['epsilon_kcal_mol'] for r in params['solute_atoms']])/627.5094740631)[:,None]*f.water.epsilon_hartree)
 power=(mixed/distance)**6;expected=float(np.sum(4*eps*(power*power-power)))
 _,lj,_=f.cross_energy_gradient(aug);assert abs(lj-expected)<1e-12
 result=dict(status='PASS',host=platform.node(),virtual_site_distance_angstrom=float(np.linalg.norm(site-x[n])/ANGSTROM_TO_BOHR),net_solute_charge_e=float(f.q.sum()),finite_difference_step_bohr=step,checked_derivative_components=len(errors),maximum_gradient_error_hartree_per_bohr=max(errors),independent_OPLS_mixing_error_hartree=abs(lj-expected),physical_solute_atom_count=11,virtual_site_in_integrator=False)
 a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
