"""Search fitted-field minima in automatic contact domains, with no QM data."""
import argparse,json,socket
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from scipy.optimize import minimize
from matrix_architect.positive_completion import ForceCompatibleLowerEnvelope
from matrix_architect.capture_batch import FrozenCaptureInteraction,capture_descriptors
from matrix_kinetics.vrc_tst import contact_domain_owners
from matrix_chem import read_oracle_sonic_contract
from matrix_smith import read_gic_definition_from_xyzin
from matrix_kinetics import compile_oracle_smith_surfaces
p=argparse.ArgumentParser()
for key in ('model','request','output'):p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--host',required=True);p.add_argument('--minimum-energy',type=float,required=True);p.add_argument('--starts',type=int,default=12);p.add_argument('--radius-min',type=float,default=2.);p.add_argument('--radius-max',type=float,default=2.5);a=p.parse_args();
if socket.getfqdn().lower()!=a.host.lower():
 raise RuntimeError('verified remote compute host required')
a.output.mkdir(exist_ok=True,parents=True)
record=json.loads(a.model.read_text());field=FrozenCaptureInteraction(record);req=json.loads(a.request.read_text());binding=compile_oracle_smith_surfaces(read_oracle_sonic_contract(req['coordinate_file']),read_gic_definition_from_xyzin(req['coordinate_file']),req['masses_amu'],[a.radius_min,a.radius_max]);engine=binding.engine(field,potential_id=field.potential_id,rotationally_invariant=True,batch_size=512);facets=binding.surfaces[0]
shape_reference=ForceCompatibleLowerEnvelope.from_dict(record['shape_reference'])if record.get('shape_reference')else None
def geometry(params,facet):
 q=np.clip(np.atleast_2d(params),1e-7,1-1e-7);center,rot,_,_=engine.surface_geometry(facets,facet,q[:,:5]);z=2*q[:,0]-1;phi=2*np.pi*q[:,1];normal=np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z));center+=(a.radius_max-a.radius_min)*q[:,5,None]*normal;exposed=contact_domain_owners(facets,center,rot)==facet
 xx=np.concatenate((np.broadcast_to(engine.a.coordinates_angstrom,(len(q),*engine.a.coordinates_angstrom.shape)),np.einsum('nij,aj->nai',rot,engine.b.coordinates_angstrom)+center[:,None]),axis=1)
 return binding.original_atom_order(xx),exposed
rows=[];bad_x=[];seed=3859701
for facet in range(len(facets)):
 for mode in ('continuous','inner','outer'):
  u=qmc.Sobol(6,scramble=True,seed=seed+facet).random_base2(13)
  if mode!='continuous':u[:,5]=1e-7 if mode=='inner'else 1-1e-7
  x,ex=geometry(u,facet);ids=np.flatnonzero(ex);u=u[ids];x=x[ids];values=np.concatenate([field(x[k:k+512])for k in range(0,len(x),512)]);starts=[]
  for j in np.argsort(values):
   if any(np.linalg.norm(u[j]-u[k])<.075 for k in starts):continue
   starts.append(int(j))
   if len(starts)==a.starts:break
  for run,j in enumerate(starts):
   start=u[j];bounds=list(zip(np.maximum(start-.12,2e-5),np.minimum(start+.12,1-2e-5)))
   if mode!='continuous':bounds[5]=(start[5],start[5])
   def objective(q):
    h=2e-6;batch=np.vstack((q,q+h*np.eye(6),q-h*np.eye(6)));xx,valid=geometry(batch,facet);e=np.full(len(xx),1.);e[valid]=field(xx[valid]);return e[0],(e[1:7]-e[7:])/(2*h)
   opt=minimize(objective,start,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=60,ftol=1e-13,gtol=2e-7,maxls=25));xx,valid=geometry(opt.x,facet);energy=float(field(xx)[0])if valid[0]else 1.;row=dict(facet=facet,radial_mode=mode,run=run,start=float(values[j]),minimum=energy,optimizer_success=bool(opt.success),iterations=int(opt.nit),unit_parameters=opt.x.tolist(),shape_reference_energy=float(shape_reference.values(capture_descriptors(xx,record)[0])[0])if shape_reference is not None else a.minimum_energy,violation=energy<(float(shape_reference.values(capture_descriptors(xx,record)[0])[0])if shape_reference is not None else a.minimum_energy));rows.append(row);print(json.dumps(row),flush=True)
   if row['violation']:
    local=qmc.Sobol(6,scramble=True,seed=seed+facet*997+run).random_base2(8);qs=np.vstack((opt.x,np.clip(opt.x+(local-.5)*.035,1e-6,1-1e-6)));xx,valid=geometry(qs,facet);bad_x.extend(xx[valid])
report=dict(schema='matrix.architect.adversarial_contact_support.v1',potential_id=field.potential_id,implementation_id=field.implementation_id,lower_bound_hartree=a.minimum_energy,searches=len(rows),violations=sum(v['violation']for v in rows),minimum=min(v['minimum']for v in rows),pass_all=not any(v['violation']for v in rows),rows=rows,new_electronic_jobs=0)
(a.output/'adversarial_check.json').write_text(json.dumps(report,indent=2))
if bad_x:np.savez_compressed(a.output/'additional_shape_geometries.npz',xyz_angstrom=np.array(bad_x))
print('ADVERSARIAL',report['pass_all'],report['minimum'],flush=True)
