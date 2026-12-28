"""Water exterior-channel extraction with interior-free outgoing damping."""
import argparse,hashlib,json,socket,time
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from scipy.special import eval_legendre
from scipy.fft import next_fast_len
from scipy.sparse.linalg import LinearOperator
from matrix_dvr.sine_galerkin import sine_dvr_axis
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import RadialSurfaceTrace
from matrix_dvr.jacobi_rotor import jacobi_rotor_basis,JacobiRotorHamiltonian
from matrix_dvr.jacobi_bend import legendre_bend_dvr
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_trinity.quantum_dynamics import QuantumDynamics
from water_optical_reference import WaterOpticalReference

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--angular',type=int)
p.add_argument('--packed-angular',action='store_true')
p.add_argument('--full-fragment',action='store_true');p.add_argument('--fragment-spacing',type=float,default=.1)
p.add_argument('--action-check-only',action='store_true')
p.add_argument('--radius',type=float,default=26.);p.add_argument('--spacing',type=float,default=.1)
p.add_argument('--absorber-start',type=float,default=22.);p.add_argument('--strength',type=float,default=.005)
p.add_argument('--degree',type=int,default=16384);p.add_argument('--summation-order',type=int,choices=(0,2),default=2)
p.add_argument('--cuts',type=float,nargs='+',default=[16.,18.,20.]);a=p.parse_args()
if not .6<min(a.cuts)<=max(a.cuts)<a.absorber_start<a.radius or not 0<a.spacing<=.15 or a.strength<=0:
 p.error('Resolved radial grid and extraction strictly before exterior damping required')
root=Path('..');start=time.perf_counter()
c=json.loads((root/'outgoing_fine24/preparation.json').read_text())['configuration']
if a.angular is not None:
 if not 8<=a.angular<=96:p.error('Resolved finite angular count required')
 c['angular']=a.angular
amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
Hcm=physical_constants['hartree-inverse meter relationship'][0]/100;HeV=physical_constants['Hartree energy in eV'][0]
mh,mo=1.00782503223,15.99491461957;muR=mh*(mo+mh)/(mo+2*mh)*amu;mur=mh*mo/(mh+mo)*amu
count=int(np.ceil((a.radius-.6)/a.spacing))
if a.full_fragment:count=next_fast_len(count,real=True)
axis=sine_dvr_axis((.6,a.radius),count-1,evaluation_points=a.cuts,fft_workers=2)
R=axis['nodes'];rb=np.linspace(.8,c['radius'],int(np.ceil((c['radius']-.8)/c['radial_step']))+1)
br=FiniteElementDVR(rb-.8,order=c['order']);r=br.nodes[:-1]+.8
wr=br.weights[:-1];tf=br.kinetic()[:-1,:-1]/mur;fragment_action=None
if a.full_fragment:
 fragment_axis=sine_dvr_axis((.8,c['radius']),next_fast_len(int(np.ceil((c['radius']-.8)/a.fragment_spacing)),real=True)-1,evaluation_points=[6.],fft_workers=2)
 r=fragment_axis['nodes'];wr=fragment_axis['weights'];tf=fragment_axis['kinetic']/mur
 fragment_action=fragment_axis['kinetic_operator']/mur
basis=jacobi_rotor_basis(c['angular'],total_J=1,parity=1)
with np.load(root/'outgoing_fine24/outgoing_inputs.npz') as q:functions=q['fragment_functions']
if a.full_fragment:functions=np.eye(len(r))
model=WaterOpticalReference(root)
config=dict(parent=c,radial_representation='sine',radius=a.radius,spacing=a.spacing,
 absorber_start=a.absorber_start,damping_strength=a.strength,cuts=a.cuts,
 fragment_functions_sha256=hashlib.sha256(functions.tobytes()).hexdigest())
if a.full_fragment:config.update(full_fragment=True,fragment_spacing=a.fragment_spacing,
 separation_count=len(R),fragment_count=len(r))
fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
Path('preparation.json').write_text(json.dumps(dict(configuration=c,exterior=config,
 fingerprint=fingerprint,summation_order=a.summation_order),indent=2)+'\n')
np.savez('traces.npz',separation=R,fragment=r,values=axis['values'],derivatives=axis['derivatives'])
np.savez('outgoing_inputs.npz',fragment_functions=functions)
if Path('prepared.npz').exists():
 with np.load('prepared.npz') as q:
  if str(q['fingerprint'])!=fingerprint:raise ValueError('Exterior preparation differs')
  field=q['field'];source=q['source'];e0=float(q['initial_energy']);norm=float(q['nuclear_norm'])
else:
 field,moments=model.jacobi_field_and_moments(r[None,:,None],R[:,None,None],basis.bend.cosines[None,None,:],first_mass=mh,center_mass=mo)
 with np.load(root/'bound_box/bound.npz') as q:
  packet=q['packet'];oldR=q['separation'];oldr=q['fragment'];oldnt=len(q['cosines']);e0=float(q['energy'])
 def transfer(n,lo,hi,new,weights):
  U=np.sqrt(2/(n+1))*np.sin(np.pi*np.arange(1,n+1)[:,None]*np.arange(1,n+1)[None,:]/(n+1))
  T=np.sqrt(weights[:,None]*2/(hi-lo))*np.sin(np.pi*(new[:,None]-lo)*np.arange(1,n+1)[None,:]/(hi-lo))@U.T
  T[(new<=lo)|(new>=hi)]=0
  return T
 packet=CurvilinearSineDVR._axis(packet,0,transfer(len(oldR),.6,4.,R,axis['weights']))
 packet=CurvilinearSineDVR._axis(packet,1,transfer(len(oldr),.8,3.4,r,wr))
 j=np.arange(oldnt)
 angular=(np.sqrt(basis.bend.weights[:,None]*(2*j+1)/2)*eval_legendre(j[None,:],basis.bend.cosines[:,None]))@legendre_bend_dvr(oldnt).modal_to_dvr.T
 packet=CurvilinearSineDVR._axis(packet,2,angular);norm=float(np.vdot(packet,packet).real)
 if abs(norm-1)>.005:raise ValueError('Bound-source transfer failed')
 source=np.zeros((len(R),len(r),basis.dimension,4))
 for k,sl,U in zip(basis.helicities,basis.slices,basis.transforms):
  component=0 if k==0 else 1;sign=-1 if k==0 else 1
  dvr=sign*packet[:,:,:,None]*moments[...,component]/np.sqrt(3.)
  source[:,:,sl,:]=CurvilinearSineDVR._axis(dvr,2,U.T)
 del moments,packet,dvr
 np.savez('prepared.npz',fingerprint=fingerprint,field=field,source=source,initial_energy=e0,nuclear_norm=norm)
parent=JacobiRotorHamiltonian(R,r,basis,axis['kinetic']/muR,tf,
 field/27.21138,separation_mass=muR,fragment_mass=mur,
 separation_kinetic_operator=axis['kinetic_operator']/muR,fragment_kinetic_operator=fragment_action,packed_angular=a.packed_angular)
h=parent if a.full_fragment else parent.contract_fragment(functions,maximum_workspace_bytes=6*1024**3)
s=source if a.full_fragment else h.project_packet(source);source_norm=float(np.vdot(s,s).real)
omitted=1-source_norm/np.vdot(source,source).real;del source,field
if a.action_check_only:
 import cProfile,pstats
 profile=cProfile.Profile();profile.runcall(h.matvec,s.ravel())
 with open('action_profile.txt','w') as stream:pstats.Stats(profile,stream=stream).sort_stats('tottime').print_stats(18)
 timings=[]
 for _ in range(5):
  tick=time.perf_counter();h@s.ravel();timings.append(time.perf_counter()-tick)
 report=dict(dimension=h.shape[0],full_fragment=a.full_fragment,median_action_seconds=float(np.median(timings)),
  source_norm=source_norm,nuclear_norm=norm,elapsed_seconds=time.perf_counter()-start)
 Path('action_check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
 raise SystemExit(0)
surfaces=[RadialSurfaceTrace(v,d,mass=muR,transverse_shape=h.packet_shape[1:]) for v,d in zip(axis['values'],axis['derivatives'])]
if a.full_fragment:
 surfaces.append(RadialSurfaceTrace(fragment_axis['values'][0],fragment_axis['derivatives'][0],mass=mur,
  transverse_shape=(len(R),basis.dimension,4),radial_axis=1))
offsets=np.r_[0,np.cumsum([f.observation.shape[0] for f in surfaces])]
observer=LinearOperator((int(offsets[-1]),h.shape[0]),matvec=lambda x:np.concatenate([f.observation@x for f in surfaces]),dtype=float)
dr=np.exp(-a.strength*np.maximum(r-7.,0)**2);dR=np.exp(-a.strength*np.maximum(R-a.absorber_start,0)**2)
dm=functions.T@(dr[:,None]*functions)
def damping_action(x):
 q=np.asarray(x).reshape(h.packet_shape)
 q=dr[None,:,None,None]*q if a.full_fragment else CurvilinearSineDVR._axis(q,1,dm)
 return (dR[:,None,None,None]*q).ravel()
damping=LinearOperator(h.shape,matvec=damping_action,rmatvec=damping_action,dtype=float)
if a.full_fragment:
 damping=np.broadcast_to(dR[:,None,None,None]*dr[None,:,None,None],h.packet_shape).copy().ravel()
operator=LinearOperator(h.shape,matvec=lambda x:Hcm*(h@x),rmatvec=lambda x:Hcm*(h@x),dtype=float)
dyn=QuantumDynamics(operator,energy_bounds_cm=np.array(h.energy_bounds)*Hcm,coordinate_id=fingerprint,
 maximum_workspace_bytes=4*1024**3,maximum_degree=32768)
restart=None
if Path('checkpoint.npz').exists():
 with np.load('checkpoint.npz') as q:restart={k:q[k] for k in q.files}
def save(q):
 np.savez('checkpoint.tmp.npz',**q);Path('checkpoint.tmp.npz').replace('checkpoint.npz')
 print(json.dumps(dict(degree=int(q['degree']),amplitude_change=q['relative_projection_change'].tolist(),
 source_change=q['relative_source_change'].tolist(),elapsed_seconds=time.perf_counter()-start)),flush=True)
print(json.dumps(dict(stage='prepared',dimension=h.shape[0],bounds_hartree=h.energy_bounds,
 source_omitted_fraction=float(omitted),nuclear_norm=norm,elapsed_seconds=time.perf_counter()-start)),flush=True)
photons=np.array([9.,10.2,10.6])
result=dyn.outgoing_response(s.ravel(),(photons/HeV+e0)*Hcm,damping,observer,
 observation_id='|'.join(f.identity for f in surfaces),maximum_degree=a.degree,minimum_degree=4096,
 checkpoint_interval=512,relative_tolerance=.01,recurrence='first' if a.full_fragment else 'second',summation_order=a.summation_order,
 damping_spectrum=(float(min(dR)*np.linalg.eigvalsh(dm)[0]),1.),
 damping_id=hashlib.sha256(dm.tobytes()+dR.tobytes()).hexdigest(),checkpoint=save,restart=restart)
response=result['response']*Hcm;density=result['spectral_density_per_cm']*Hcm
currents=np.array([f.currents(response[:,offsets[i]:offsets[i+1]]).sum(axis=1) for i,f in enumerate(surfaces)]).T
np.savez_compressed('outgoing_flux.npz',photon_eV=photons,response=response,observation_offsets=offsets,
 currents=currents[:,:len(a.cuts)],fragment_outward_current=currents[:,-1] if a.full_fragment else np.array([]),
 density_per_hartree=density,separation=R,fragment=r,fragment_functions=functions,
 trace_values=axis['values'],trace_derivatives=axis['derivatives'],initial_energy=e0)
report=dict(configuration=config,host=socket.gethostname(),elapsed_seconds=time.perf_counter()-start,
 dimension=h.shape[0],photon_eV=photons.tolist(),surfaces_bohr=a.cuts,outward_currents=currents[:,:len(a.cuts)].tolist(),
 density_per_hartree=density.tolist(),two_arrangement_flux_to_total_density=(currents[:,:len(a.cuts)]/(np.pi*density[:,None])).tolist(),
 full_fragment_escape_current=currents[:,-1].tolist() if a.full_fragment else None,
 source_omitted_fraction=float(omitted),energy_hwhm_eV=0.,finite_width_bulk_sink_present=False,
 source_norm=source_norm,nuclear_norm=norm,diagnostics=result['diagnostics'])
Path('outgoing_flux.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
