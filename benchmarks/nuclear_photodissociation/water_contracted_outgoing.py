"""Outgoing current on a refined water grid with a fixed fragment contraction."""
import argparse,hashlib,json,time,socket
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from scipy.sparse.linalg import LinearOperator
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import RadialFluxSurface
from matrix_dvr.jacobi_rotor import jacobi_rotor_basis,JacobiRotorHamiltonian
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_trinity.quantum_dynamics import QuantumDynamics
from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct
from water_optical_reference import WaterOpticalReference

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--retained',type=int,default=24)
p.add_argument('--degree',type=int,default=8192);p.add_argument('--damping-strength',type=float,default=.005)
p.add_argument('--potential-representation',choices=('dense','quadrature'),default='dense')
p.add_argument('--benchmark-action-only',action='store_true')
p.add_argument('--correct-energy-index',type=int,action='append',default=[])
p.add_argument('--correction-steps',type=int,default=100)
p.add_argument('--migrate-roundoff-checkpoint',action='store_true')
p.add_argument('--radial-preconditioner',action='store_true')
p.add_argument('--energy-hwhm-eV',type=float,default=0.)
a=p.parse_args()
if a.energy_hwhm_eV<0:p.error('Nonnegative Lorentzian energy half width required')
start=time.perf_counter();root=Path('..')
meta=json.loads(Path('preparation.json').read_text());c=meta['configuration']
if c['radial_step'] is None:p.error('A declared refined radial grid is required')
amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
Hcm=physical_constants['hartree-inverse meter relationship'][0]/100;HeV=physical_constants['Hartree energy in eV'][0]
mh,mo=1.00782503223,15.99491461957;muR=mh*(mo+mh)/(mo+2*mh)*amu;mur=mh*mo/(mh+mo)*amu
Rb=np.linspace(.6,c['radius'],int(np.ceil((c['radius']-.6)/c['radial_step']))+1)
rb=np.linspace(.8,c['radius'],int(np.ceil((c['radius']-.8)/c['radial_step']))+1)
bR=FiniteElementDVR(Rb-Rb[0],order=c['order']);br=FiniteElementDVR(rb-rb[0],order=c['order'])
R=bR.nodes[:-1]+Rb[0];r=br.nodes[:-1]+rb[0];basis=jacobi_rotor_basis(c['angular'],total_J=1,parity=1)
with np.load('prepared.npz') as q:
 field=q['field']/27.21138;source=q['source'];e0=float(q['initial_energy'])
h=JacobiRotorHamiltonian(R,r,basis,bR.kinetic()[:-1,:-1]/muR,br.kinetic()[:-1,:-1]/mur,field,separation_mass=muR,fragment_mass=mur)
model=WaterOpticalReference(root)
x,y,z=model.jacobi(r[:,None],16.,basis.bend.cosines[None,:],first_mass=mh,center_mass=mo)
curve=np.average(np.linalg.eigvalsh(model.matrix(x,y,z))[...,0],weights=basis.bend.weights,axis=-1)/27.21138
levels,vectors=np.linalg.eigh(h.tf+np.diag(curve));nm=a.retained
if not 1<=nm<=len(levels):p.error('Invalid retained fragment count')
ceiling=levels[-1]+1 if nm==len(levels) else .5*sum(levels[nm-1:nm+1])
selection=ContractedModeProduct(levels*Hcm,vectors,np.array([0.]),ceiling*Hcm)
functions=selection.core_vectors[:,:nm]
if Path('outgoing_inputs.npz').exists():
 with np.load('outgoing_inputs.npz') as frozen:
  if str(frozen['configuration_fingerprint'])!=meta['fingerprint']:raise ValueError('Frozen field differs')
  functions=frozen['fragment_functions']
elif Path('outgoing_flux_polynomial8192.npz').exists():
 with np.load('outgoing_flux_polynomial8192.npz') as frozen:
  if not np.array_equal(R,frozen['separation']) or not np.array_equal(r,frozen['fragment']):
   raise ValueError('Saved radial grid differs')
  old_functions=frozen['fragment_functions']
  if old_functions.shape!=functions.shape or np.max(abs(old_functions-functions))>1e-10:
   raise ValueError('Regenerated fragment functions differ beyond roundoff')
  functions=old_functions
hc=h.contract_fragment(functions,maximum_workspace_bytes=3*1024**3,
 potential_representation=a.potential_representation)
s=hc.project_packet(source);omitted=1-np.vdot(s,s).real/np.vdot(source,source).real
del source,field
if a.benchmark_action_only:
 q=s.ravel()
 if Path('checkpoint.npz').exists():
  with np.load('checkpoint.npz') as ck:q=ck['current']
 values={};timings={}
 for rep in ('dense','quadrature'):
  other=hc if rep==a.potential_representation else h.contract_fragment(functions,
   maximum_workspace_bytes=3*1024**3,potential_representation=rep)
  values[rep]=other@q;times=[]
  for _ in range(7):
   t=time.perf_counter();other@q;times.append(time.perf_counter()-t)
  timings[rep]=float(np.median(times))
  if other is not hc:del other
 difference=float(np.linalg.norm(values['dense']-values['quadrature'])/np.linalg.norm(values['dense']))
 record=dict(relative_action_difference=difference,median_action_seconds=timings,retained=nm,dimension=hc.shape[0])
 Path('potential_action_comparison.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))
 assert difference<1e-12
 raise SystemExit(0)
cuts=[4.,5.,6.]
surfaces=[RadialFluxSurface(R,h.tr,cut,hc.packet_shape[1:]) for cut in cuts]
sizes=np.r_[0,np.cumsum([f.observation.shape[0] for f in surfaces])]
observer=LinearOperator((int(sizes[-1]),hc.shape[0]),matvec=lambda x:np.concatenate([f.observation@x for f in surfaces]),dtype=float)
dr=np.exp(-a.damping_strength*np.maximum(r-7.,0)**2);dR=np.exp(-a.damping_strength*np.maximum(R-7.,0)**2)
dm=hc.functions.T@(dr[:,None]*hc.functions)
def damp(v):
 q=CurvilinearSineDVR._axis(np.asarray(v).reshape(hc.packet_shape),1,dm)
 return (dR[:,None,None,None]*q).ravel()
damping=LinearOperator(hc.shape,matvec=damp,rmatvec=damp,dtype=float)
dm_inverse=np.linalg.inv(dm)
def inverse_damp(v):
 q=CurvilinearSineDVR._axis(np.asarray(v).reshape(hc.packet_shape),1,dm_inverse)
 return (q/dR[:,None,None,None]).ravel()
inverse_damping=LinearOperator(hc.shape,matvec=inverse_damp,rmatvec=inverse_damp,dtype=float)
did=hashlib.sha256(dm.tobytes()+dR.tobytes()).hexdigest()
operator=LinearOperator(hc.shape,matvec=lambda x:Hcm*(hc@x),rmatvec=lambda x:Hcm*(hc@x),dtype=float)
cid=meta['fingerprint']+':fragment:'+hashlib.sha256(hc.functions.tobytes()).hexdigest()
dyn=QuantumDynamics(operator,energy_bounds_cm=np.array(hc.energy_bounds)*Hcm,coordinate_id=cid,maximum_workspace_bytes=2*1024**3)
photons=np.array([9.,10.2,10.6]);restart=None
if Path('checkpoint.npz').exists():
 with np.load('checkpoint.npz') as q:restart={k:q[k] for k in q.files}
# A legacy checkpoint used random barycentric products in SciPy. Its migration
# is explicit, recorded and restricted to numerically identical frozen inputs.
# New executions retain the actual inputs and use deterministic Lobatto weights.
if a.migrate_roundoff_checkpoint:
 if a.energy_hwhm_eV!=0:raise ValueError('Legacy migration only supports the original zero-width response')
 if restart is None:raise ValueError('No checkpoint to migrate')
 archived=Path('checkpoint.before_roundoff_migration.npz')
 if archived.exists():raise ValueError('Checkpoint has already been migrated')
 old_report=json.loads(Path('outgoing_flux_polynomial8192.json').read_text())
 old_id=old_report['diagnostics']['identity']
 old_cid=meta['fingerprint']+':fragment:'+hashlib.sha256(functions.tobytes()).hexdigest()
 if str(restart['identity'])!=old_id or old_cid!=old_report['diagnostics']['coordinate_id']:
  raise ValueError('Original checkpoint and frozen basis identity differ')
 lines=Path('run.log').read_text().splitlines()
 records=[json.loads(line) for line in lines if line.startswith('{"stage": "prepared"')]
 if len(records)!=1:raise ValueError('Unique original preparation record required')
 old_bounds=np.array(records[0]['bounds_hartree'])
 bound_difference=float(np.max(abs(np.array(hc.energy_bounds)-old_bounds)))
 generator_residual=float(np.linalg.norm((h.tf+np.diag(curve))@functions-functions*levels[:nm]))
 if bound_difference>1e-11 or generator_residual>1e-10:
  raise ValueError('Rebuilt operator failed roundoff compatibility check')
 energies=(photons/HeV+e0)*Hcm
 digest=hashlib.sha256()
 for v in (s.ravel(),energies,np.array([*dyn.bounds,0.])):digest.update(np.ascontiguousarray(v).tobytes())
 db=[float(min(dR)*np.linalg.eigvalsh(dm)[0]),1.]
 digest.update((did+str(db)).encode())
 digest.update((cid+'|'+'|'.join(f.identity for f in surfaces)+'|second').encode())
 import shutil
 shutil.copy2('checkpoint.npz',archived)
 restart['identity']=np.array(digest.hexdigest())
 np.savez('checkpoint.migrated.tmp.npz',**restart)
 Path('checkpoint.migrated.tmp.npz').replace('checkpoint.npz')
 Path('checkpoint_roundoff_migration.json').write_text(json.dumps(dict(
  original_identity=old_id,new_identity=str(restart['identity']),
  radial_nodes_identical=True,frozen_basis_identity=old_cid,
  energy_bound_maximum_difference_hartree=bound_difference,
  fragment_generator_residual_hartree=generator_residual,
  reason='Deterministic analytic Lobatto weights replace randomized barycentric products; original checkpoint preserved.'),indent=2)+'\n')
np.savez('outgoing_inputs.npz',fragment_functions=functions,separation=R,fragment=r,
 configuration_fingerprint=meta['fingerprint'],damping_matrix=dm,separation_damping=dR,
 source=s,energy_bounds_hartree=hc.energy_bounds)
correction_initial={}
for index in a.correct_energy_index:
 file=Path(f'stationary_correction_E{index}.npz')
 if file.exists():
  with np.load(file) as q:
   if restart is None or str(q['identity'])!=str(restart['identity']) or int(q['polynomial_degree'])!=int(restart['degree']):
    raise ValueError('Stationary correction checkpoint differs')
   correction_initial[index]=q['delta']
def save_correction(q):
 file=Path(f"stationary_correction_E{int(q['energy_index'])}.npz")
 np.savez(file.with_suffix('.tmp.npz'),**q);file.with_suffix('.tmp.npz').replace(file)
def save(q):
 np.savez('checkpoint.tmp.npz',**q);Path('checkpoint.tmp.npz').replace('checkpoint.npz')
 print(json.dumps(dict(degree=int(q['degree']),elapsed_seconds=time.perf_counter()-start)),flush=True)
print(json.dumps(dict(stage='prepared',dimension=hc.shape[0],full_dimension=h.shape[0],source_omitted_fraction=float(omitted),
 bounds_hartree=hc.energy_bounds,preparation_seconds=time.perf_counter()-start)),flush=True)
def preconditioner(index):
 lo,hi=hc.energy_bounds;half=(hi-lo)/2;center=(hi+lo)/2
 energy=photons[index]/HeV+e0;z=(energy+1j*a.energy_hwhm_eV/HeV-center)/half
 branch=np.sqrt(z*z-1)
 if branch.imag<0:branch=-branch
 power=z-branch
 diagonal_d=dR[:,None,None,None]*np.diag(dm)[None,:,None,None]
 shift=np.broadcast_to(half/(2*power)/diagonal_d+center+half*power/2*diagonal_d,hc.packet_shape)
 inv=hc.radial_block_inverse(shift,maximum_workspace_bytes=1024**3)
 return LinearOperator(hc.shape,matvec=lambda x:(inv@x)/Hcm,dtype=complex)
result=dyn.outgoing_response(s.ravel(),(photons/HeV+e0)*Hcm,damping,observer,observation_id='|'.join(f.identity for f in surfaces),
 eta_cm=a.energy_hwhm_eV/HeV*Hcm,recurrence='second',damping_spectrum=(float(min(dR)*np.linalg.eigvalsh(dm)[0]),1.),damping_id=did,
 maximum_degree=a.degree,minimum_degree=1024,checkpoint_interval=512,relative_tolerance=.01,checkpoint=save,restart=restart,
 inverse_damping=inverse_damping,refine_indices=a.correct_energy_index,correction_maximum_steps=a.correction_steps,
 correction_initial=correction_initial,correction_checkpoint=save_correction,
 correction_preconditioner=preconditioner if a.radial_preconditioner else None)
response=result['response']*Hcm;density=result['spectral_density_per_cm']*Hcm
currents=np.array([f.currents(response[:,sizes[i]:sizes[i+1]]).sum(axis=1) for i,f in enumerate(surfaces)]).T
np.savez_compressed('outgoing_flux.npz',photon_eV=photons,response=response,observation_offsets=sizes,currents=currents,
 density_per_hartree=density,separation=R,fragment=r,fragment_functions=hc.functions,fragment_energies_hartree=levels)
report=dict(host=socket.gethostname(),elapsed_seconds=time.perf_counter()-start,dimension=hc.shape[0],full_dimension=h.shape[0],
 photon_eV=photons.tolist(),surfaces_bohr=cuts,outward_currents=currents.tolist(),density_per_hartree=density.tolist(),
 two_arrangement_flux_to_total_density=(currents/(np.pi*density[:,None])).tolist(),
 finite_width_bulk_sink_present=bool(a.energy_hwhm_eV>0),
 zero_width_flux_identity_applicable=bool(a.energy_hwhm_eV==0),source_omitted_fraction=float(omitted),
 radial_step=c['radial_step'],energy_hwhm_eV=a.energy_hwhm_eV,retained_fragment=nm,damping_strength=a.damping_strength,diagnostics=result['diagnostics'],
 interpretation='Refined-grid outgoing-current audit; OH(v,N) labels require independent asymptotic channel projection.')
Path('outgoing_flux.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
