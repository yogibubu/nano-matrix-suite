"""Independent continuous-radius and boundary checks on a frozen capture field."""
import argparse,json,socket
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from matrix_architect.positive_completion import ForceCompatibleLowerEnvelope
from matrix_architect.capture_batch import FrozenCaptureInteraction,capture_descriptors
from matrix_kinetics.vrc_tst import contact_domain_owners
from matrix_chem import read_oracle_sonic_contract
from matrix_smith import read_gic_definition_from_xyzin
from matrix_kinetics import compile_oracle_smith_surfaces
p=argparse.ArgumentParser()
for key in ('model','request','output'):p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--host',required=True);p.add_argument('--lower-bound',type=float,required=True);p.add_argument('--radii',type=float,nargs='+',required=True);p.add_argument('--inner-max',type=float,required=True);p.add_argument('--power',type=int,default=15);p.add_argument('--fixed-power',type=int,default=12);p.add_argument('--seeds',type=int,nargs='+',default=[2681479,3759187]);a=p.parse_args()
if socket.getfqdn().lower()!=a.host.lower():raise RuntimeError('verified remote compute host required')
a.output.mkdir(exist_ok=True,parents=True);record=json.loads(a.model.read_text());field=FrozenCaptureInteraction(record);req=json.loads(a.request.read_text());binding=compile_oracle_smith_surfaces(read_oracle_sonic_contract(req['coordinate_file']),read_gic_definition_from_xyzin(req['coordinate_file']),req['masses_amu'],a.radii);engine=binding.engine(field,potential_id=field.potential_id,rotationally_invariant=True,batch_size=512,workers=2,evaluator_thread_safe=True);facets=binding.surfaces[0];low=a.radii[0];rows=[];fixed=[];failed_geometries=[]
shape_reference=ForceCompatibleLowerEnvelope.from_dict(record['shape_reference'])if record.get('shape_reference')else None
def lower_bound(x):return np.full(len(x),a.lower_bound)if shape_reference is None else shape_reference.values(capture_descriptors(x,record)[0])
for seed in a.seeds:
 u=qmc.Sobol(6,scramble=True,seed=seed).random_base2(a.power);minimum=np.inf;violations=count=0
 for k in range(len(facets)):
  center0,rot,_,_=engine.surface_geometry(facets,k,u[:,:5]);z=2*u[:,0]-1;phi=2*np.pi*u[:,1];normal=np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
  for fraction in (u[:,5],np.zeros(len(u)),np.ones(len(u))):
   center=center0+((a.inner_max-low)*fraction)[:,None]*normal;ex=contact_domain_owners(facets,center,rot)==k;xx=np.concatenate((np.broadcast_to(engine.a.coordinates_angstrom,(len(u),*engine.a.coordinates_angstrom.shape)),np.einsum('nij,aj->nai',rot,engine.b.coordinates_angstrom)+center[:,None]),axis=1)[ex];xx=binding.original_atom_order(xx)
   energy=np.concatenate([field(xx[start:start+512])for start in range(0,len(xx),512)]);lower=lower_bound(xx);failed_geometries.extend(xx[energy<lower]);minimum=min(minimum,float(min(energy)));violations+=int(sum(energy<lower));count+=len(energy)
 rows.append(dict(seed=seed,samples=count,minimum=minimum,violations=violations));print('CONTINUOUS AND ENDPOINTS',rows[-1],flush=True)
 if shape_reference is None:
  checker=engine
 else:
  checker=binding.engine(lambda xx:field(xx)-(lower_bound(xx)-a.lower_bound),potential_id=field.potential_id,rotationally_invariant=True,batch_size=512,workers=2,evaluator_thread_safe=True)
 d=checker.check_surface_support(binding.surfaces,minimum_energy_hartree=a.lower_bound+1e-4,energy_tolerance_hartree=1e-4,seed=seed+181,power=a.fixed_power);fixed.append(d);print('FIXED SURFACES',seed,d['surface_support_pass'],sum(v['violations']for v in d['facets']),flush=True)
report=dict(shape_pass=all(v['violations']==0 for v in rows),physical_field_qualified=False,potential_id=field.potential_id,implementation_id=field.implementation_id,checks=rows,lower_bound_hartree=a.lower_bound,radius_interval_angstrom=[low,a.inner_max],scope='independent continuous-radius and endpoint angular samples; no electronic targets',new_electronic_jobs=0)
(a.output/'shape_qualification.json').write_text(json.dumps(report,indent=2));full=dict(surface_support_pass=all(v['surface_support_pass']for v in fixed),potential_id=field.potential_id,implementation_id=field.implementation_id,radii_angstrom=a.radii,samples=sum(v['evaluated']for d in fixed for v in d['facets']),violations=sum(v['violations']for d in fixed for v in d['facets']),replicates=fixed)
(a.output/'full_surface_support.json').write_text(json.dumps(full,indent=2));
if failed_geometries:np.savez_compressed(a.output/'support_violations.npz',xyz_angstrom=np.array(failed_geometries))
print('SUPPORT COMPLETE',report['shape_pass']and full['surface_support_pass'],flush=True)
