"""Verify a frozen completed field without refitting or new electronic calls.

All paths and compute resources are explicit. The original analytic force checks
are reused only when the underlying field is identical; independent surface
samples assess the completed field. Passing concerns the declared sample domain.
"""
import argparse,json,socket,hashlib
from pathlib import Path
import numpy as np
import torch
parser=argparse.ArgumentParser(description=__doc__)
for name in ('model','baseline_model','observation_jets','baseline_checks','force_probes','request','output'):
 parser.add_argument('--'+name.replace('_','-'),type=Path,required=True)
parser.add_argument('--host',required=True)
parser.add_argument('--seed',type=int,required=True)
parser.add_argument('--power',type=int,default=14)
args=parser.parse_args()
if socket.getfqdn().lower()!=args.host.lower():
 raise ValueError('qualification must run on its declared compute host')
torch.set_num_threads(1)
from matrix_architect.capture_batch import FrozenCaptureInteraction,capture_descriptors,BOHR_ANGSTROM
from matrix_architect.positive_completion import CompactPositiveCompletion
from matrix_chem import read_oracle_sonic_contract
from matrix_smith import read_gic_definition_from_xyzin
from matrix_kinetics import compile_oracle_smith_surfaces
out=args.output;out.mkdir(exist_ok=False,parents=True)
record=json.loads(args.model.read_text());baseline_record=json.loads(args.baseline_model.read_text())
old=FrozenCaptureInteraction(baseline_record)
stripped=dict(record)
for key in ('repulsive_completions','repulsive_completion','completion_provenance'):
 stripped.pop(key,None)
if stripped!=baseline_record:
 raise ValueError('baseline force evidence cannot qualify a changed underlying field')
records=record.get('repulsive_completions',[record['repulsive_completion']] if 'repulsive_completion' in record else [])
if not records:raise ValueError('an explicit completed field is required')
blocks=[(CompactPositiveCompletion.from_dict(v['field']),np.array(v['descriptor_indices'],int))for v in records]
if any(v['envelope_power']!=2 for v in records):
 raise ValueError('this force check currently requires the declared squared native envelope')
field=FrozenCaptureInteraction(record)
(out/'model.json').write_text(json.dumps(record))
source=np.load(args.observation_jets);train=np.setdiff1d(np.arange(len(source['observations'])),source['excluded_indices']);floor=float(min(source['observations'][train,0])-1e-4)
from matrix_architect.partitioned_residual import ResidualJets
jets=ResidualJets(*[source[k]for k in('descriptors','derivatives','amplitudes','amplitude_derivatives')]);env=source['amplitudes'].sum(1);de=source['amplitude_derivatives'].sum(2);cjet=sum(c.directional_jets(source['descriptors'][:,ids],source['derivatives'][:,:,ids],env**2,2*env[:,None]*de)for c,ids in blocks);prediction=source['common']+old.residual.predict(jets)+cjet;err=prediction-source['observations'];held=source['excluded_indices'];stats=dict(training_energy_max=float(abs(err[train,0]).max()),training_derivative_max=float(abs(err[train,1:]).max()),excluded_energy_max=float(abs(err[held,0]).max()),excluded_derivative_max=float(abs(err[held,1:]).max()),excluded_energy_cm=(err[held,0]*219474.6313705).tolist(),retained_correction_max=float(abs(cjet[train]).max()));print('OBSERVATIONS',stats,flush=True)
# Reuse all original numerical gradient/rigid checks, and test the new force
# where the positive completion is actually active.
base=np.load(args.baseline_checks/'evaluation.npz');x=base['xyz_angstrom']
def completion_jets(x):
 xt=torch.tensor(x,dtype=torch.float64,requires_grad=True)
 z,env=capture_descriptors(xt,record,unit=lambda v:v/torch.linalg.vector_norm(v,dim=-1)[:,None],stack=lambda a,axis:torch.stack(a,dim=axis))
 dz=np.stack([torch.autograd.grad(z[:,i].sum(),xt,retain_graph=True)[0].detach().numpy().reshape(len(x),-1)*BOHR_ANGSTROM for i in range(5+len(record['angular_distance_pairs']))],axis=2);denv=torch.autograd.grad(env.sum(),xt)[0].detach().numpy().reshape(len(x),-1)*BOHR_ANGSTROM;zz=z.detach().numpy();ee=env.detach().numpy();return sum(c.directional_jets(zz[:,ids],dz[:,:,ids],ee**2,2*ee[:,None]*denv)for c,ids in blocks)
cj=completion_jets(x);values=field(x);parity=float(max(abs(values-base['prediction'][:,0]-cj[:,0])));gradient=base['cartesian_rigid_gradient']+cj[:,1:];metadata=json.loads((args.baseline_checks/'checks.json').read_text());fd=[]
for c in metadata['finite_differences']:
 analytic=gradient[c['center']]@c['velocity_bohr'];numeric=(values[c['plus']]-values[c['minus']])/(2*c['step']);fd.append(abs(analytic-numeric))
rigid=[]
for c in metadata['rigid_invariance']:
 a,b=c['center'],c['index'];rigid.append(dict(energy=float(abs(values[a]-values[b])),gradient=float(abs(gradient[a].reshape(record['atom_count'],3)@np.array(c['rotation']).T-gradient[b].reshape(record['atom_count'],3)).max())))
public=json.loads(args.request.read_text());radii=public.get('candidate_distances_angstrom',[2.5,3.,3.5,4.,4.5,5.,5.5,6.,7.,8.,10.,12.,16.,24.]);binding=compile_oracle_smith_surfaces(read_oracle_sonic_contract(public['coordinate_file']),read_gic_definition_from_xyzin(public['coordinate_file']),public['masses_amu'],radii);engine=binding.engine(field,potential_id=field.potential_id,rotationally_invariant=True,batch_size=512,workers=2,evaluator_thread_safe=True)
# The caller declares a seed excluded from completion constraints.
shape=engine.check_surface_support(binding.surfaces,minimum_energy_hartree=floor+1e-4,energy_tolerance_hartree=1e-4,seed=args.seed,power=args.power);(out/'surface_support.json').write_text(json.dumps(shape,indent=2));print('INDEPENDENT SHAPE',shape['surface_support_pass'],min(v['minimum_hartree']for v in shape['facets']),sum(v['violations']for v in shape['facets']),flush=True)
# Strong completion forces: independent rigid translation differences.
probe=np.load(args.force_probes);xx=probe['xyz_angstrom'][:12];cc=completion_jets(xx);extra=[]
for j in range(len(xx)):
 for axis in np.eye(3):
  h=1e-5;vel=np.zeros((record['atom_count'],3));vel[len(engine.a.coordinates_angstrom):]=axis;plus=xx[j]+h*BOHR_ANGSTROM*vel;minus=xx[j]-h*BOHR_ANGSTROM*vel;zp,ep=capture_descriptors(plus[None],record);zm,em=capture_descriptors(minus[None],record);numeric=sum(c.energy_values(zp[:,ids],ep**2)[0]-c.energy_values(zm[:,ids],em**2)[0]for c,ids in blocks)/(2*h);extra.append(abs(cc[j,1:]@vel.ravel()-numeric))
conditions=dict(observations=all(stats[k]<=1e-4 for k in('training_energy_max','training_derivative_max','excluded_energy_max','excluded_derivative_max')),retained_jets_unchanged=stats['retained_correction_max']==0,positive_coefficients=all(bool(np.all(c.coefficients>=0))for c,ids in blocks),subleading_tail=all(v['envelope_power']>=2 for v in records),energy_parity=parity<=1e-10,finite_difference=max(fd+extra)<=1e-6,rigid_invariance=max(max(v.values())for v in rigid)<=1e-10,independent_surface_support=bool(shape['surface_support_pass']))
report=dict(schema='matrix.architect.completed_capture_qualification.v1',physical_field_qualified=bool(all(conditions.values())),conditions={k:bool(v)for k,v in conditions.items()},potential_id=field.potential_id,implementation_id=field.implementation_id,model_semantic_sha256=hashlib.sha256(json.dumps(record['residual'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),minimum_retained_energy_hartree=floor+1e-4,energy_tolerance_hartree=1e-4,derivative_tolerance=1e-4,statistics=stats,excluded_rows=[dict(index=int(i),energy_error_cm=float(err[i,0]*219474.6313705),derivative_error_max=float(abs(err[i,1:]).max()))for i in held],observation_jets_sha256=hashlib.sha256(args.observation_jets.read_bytes()).hexdigest(),energy_parity_max_hartree=parity,finite_difference_max=float(max(fd+extra)),rigid_checks=rigid,active_completion_terms=sum(len(c.coefficients)for c,ids in blocks),new_electronic_jobs=0,qualification_scope='declared E/G observations, positive subleading repulsion, invariant conservative rigid forces and independently sampled capture surfaces')
report['evidence_sha256']={name:hashlib.sha256(path.read_bytes()).hexdigest()for name,path in dict(model=args.model,baseline_model=args.baseline_model,observation_jets=args.observation_jets,force_probes=args.force_probes,baseline_evaluation=args.baseline_checks/'evaluation.npz',baseline_cases=args.baseline_checks/'checks.json').items()}
(out/'qualification.json').write_text(json.dumps(report,indent=2,default=lambda v:v.item()));(out/'parity.json').write_text(json.dumps(dict(potential_id=field.potential_id,energy_parity_max_hartree=parity,qualification_source=str(out/'qualification.json')),indent=2));print('QUALIFIED',report['physical_field_qualified'],report['conditions'], 'finite_difference_max',report['finite_difference_max'],flush=True)

if not report['physical_field_qualified']:
 raise SystemExit(2)
