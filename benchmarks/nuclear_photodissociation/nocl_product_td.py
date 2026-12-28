"""Complete-product NOCl scalar-J=0 correlation with resident DVR splitting.

The same published hybrid potential and archived initial source are retained.
No contraction of NO stretch or bend is made during propagation. All numerical
values are atomic units. Gaussian broadening is explicit; negative tails remain.
"""
import argparse,json,time,socket,hashlib,os
from pathlib import Path
import numpy as np
from scipy.fft import dst
from scipy.linalg import eigh
from scipy.constants import physical_constants
from matrix_dvr.jacobi_bend import legendre_bend_dvr
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.final_science import symmetric_product_correlation
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import nuclear_density_from_correlation
from nocl_public_field import NOClPublicField

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--angular-order',type=int,default=64)
parser.add_argument('--radial-points',type=int,default=256)
parser.add_argument('--radial-length',type=float,default=12.)
parser.add_argument('--internal-elements',type=int,default=6)
parser.add_argument('--dt',type=float,default=4.)
parser.add_argument('--duration',type=float,default=2000.)
parser.add_argument('--sigma-eV',type=float,default=.1)
parser.add_argument('--block-steps',type=int,default=25)
args=parser.parse_args();start=time.perf_counter()
if args.angular_order<32 or args.radial_points<32 or args.radial_length<3 or args.dt<=0 or args.duration<=0 or args.sigma_eV<=0 or args.block_steps<1 or args.internal_elements<2:parser.error('Positive resolved representation and time controls required')
steps=round(args.duration/args.dt)
if abs(steps*args.dt-args.duration)>1e-8:parser.error('Duration must be an integer multiple of dt')
f=NOClPublicField('nocl_public_model.json');muR=f.data['mass_R_amu']*f.amu;mur=f.data['mass_r_amu']*f.amu
with np.load('source_initial_state.npz',allow_pickle=False) as data:
 e0=float(data['energy_hartree']);old_nt=int(data['angular_order']);old_nr=int(data['NO_primitive_dimension']);old=data['coefficients'].copy()
if args.angular_order<old_nt:parser.error('Do not truncate the archived initial angular source')
old_rb=FiniteElementDVR(np.linspace(0,1.5,7),order=8)
rb=FiniteElementDVR(np.linspace(0,1.5,args.internal_elements+1),order=8);r=rb.nodes[:-1]+1.5;nr=len(r)
if old_nr!=old_rb.size-1:raise ValueError('Archived initial source uses a different NO primitive DVR')
ib=FiniteElementDVR(np.linspace(0,1.8,9),order=8)
old=old.reshape(ib.size-1,old_nr,old_nt);old=np.concatenate([old,np.zeros((1,old_nr,old_nt))])
dx=args.radial_length/(args.radial_points+1);x=dx*np.arange(1,args.radial_points+1);R=x+3.8
source=np.zeros((len(x),old_nr,old_nt));inside=x<=ib.radius
source[inside]=(ib.evaluate(x[inside])@old.reshape(ib.size,-1)).reshape(-1,old_nr,old_nt)*np.sqrt(dx)
if args.internal_elements!=6:
 transfer=np.sqrt(rb.weights[:-1])[:,None]*old_rb.evaluate(rb.nodes[:-1])[:,:-1]
 source=CurvilinearSineDVR._axis(source,1,transfer)
bend=legendre_bend_dvr(args.angular_order);old_bend=legendre_bend_dvr(old_nt)
angular_transfer=bend.modal_to_dvr[:,:old_nt]@old_bend.modal_to_dvr.T
source=CurvilinearSineDVR._axis(source,2,angular_transfer).astype(complex)
initial_norm=float(np.vdot(source,source).real)
if not .99<initial_norm<1.01:raise ValueError('Initial radial transfer requires a finer grid; no normalization is applied')
coeff=f.interaction_operators(r[:,None],bend.cosines[None,:]);maps=f.data['s1_maps']
er=np.exp(maps['R_exponent']*(R-maps['R_reference_bohr']))
v=f.no_potential(r)[None,:,None]+np.einsum('kx,kij->xij',er[None]*(1-er[None])**np.arange(5)[:,None],coeff)
tr=rb.kinetic()[:-1,:-1]/mur;er_r,ur=eigh(tr)
er_R=(np.pi*np.arange(1,len(R)+1)/args.radial_length)**2/(2*muR)
j=np.arange(args.angular_order);j2=j*(j+1)
angular_coefficient=1/(2*muR*R[:,None]**2)+1/(2*mur*r[None,:]**2)
phases={}
def field(state,dt):
 key=('V',dt)
 if key not in phases:phases[key]=np.exp(-1j*dt*v)
 return phases[key]*state
def bend_step(state,dt):
 key=('B',dt)
 if key not in phases:phases[key]=np.exp(-1j*dt*angular_coefficient[:,:,None]*j2)
 out=CurvilinearSineDVR._axis(state,2,bend.modal_to_dvr.T);out*=phases[key]
 return CurvilinearSineDVR._axis(out,2,bend.modal_to_dvr)
def radial_step(state,dt):
 out=dst(state,type=1,norm='ortho',axis=0);out*=np.exp(-1j*dt*er_R)[:,None,None]
 out=dst(out,type=1,norm='ortho',axis=0)
 out=CurvilinearSineDVR._axis(out,1,ur.T);out*=np.exp(-1j*dt*er_r)[None,:,None]
 return CurvilinearSineDVR._axis(out,1,ur)
configuration=dict(angular_order=args.angular_order,radial_points=args.radial_points,radial_length=args.radial_length,
 dt=args.dt,field_sha256=hashlib.sha256(Path('nocl_public_model.json').read_bytes()).hexdigest(),
 source_sha256=hashlib.sha256(Path('source_initial_state.npz').read_bytes()).hexdigest(),
 propagation_sha256=hashlib.sha256(Path('final_science.py').read_bytes()).hexdigest())
if args.internal_elements!=6:configuration['internal_elements']=args.internal_elements
fingerprint=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
checkpoint=Path('packet_checkpoint.npz');completed=0;state=source.copy();correlations=[complex(initial_norm)];norms=[initial_norm]
if checkpoint.exists():
 with np.load(checkpoint,allow_pickle=False) as old:
  if str(old['configuration_sha256'])!=fingerprint:raise ValueError('Checkpoint configuration changed')
  completed=int(old['completed_steps']);state=old['state'].copy();correlations=old['correlation'].tolist();norms=old['norms'].tolist()
 if completed>steps:raise ValueError('Requested duration is shorter than the retained checkpoint')
while completed<steps:
 count=min(args.block_steps,steps-completed)
 result=symmetric_product_correlation(state,(field,bend_step,radial_step),args.dt,count,reference=source,start_time=completed*args.dt)
 state=result['final_state'];correlations.extend(result['correlation'][1:].tolist());norms.extend(result['norms'][1:].tolist());completed+=count
 with Path('packet_checkpoint.tmp').open('wb') as stream:
  np.savez(stream,state=state,correlation=np.array(correlations),norms=np.array(norms),completed_steps=completed,configuration_sha256=fingerprint)
 os.replace('packet_checkpoint.tmp',checkpoint)
 print(json.dumps(dict(completed_steps=completed,total_steps=steps,elapsed_seconds=time.perf_counter()-start,norm=norms[-1])),flush=True)
times=np.arange(steps+1)*args.dt;correlation=np.array(correlations)
hartree_eV=physical_constants['Hartree energy in eV'][0];photons=np.linspace(.6,2.,141)
damped=correlation*np.exp(-.5*(args.sigma_eV/hartree_eV*times)**2)
density=nuclear_density_from_correlation(times,damped[:,None],e0+photons/hartree_eV)[:,0]
probability=abs(state)**2
report=dict(status='completed_fixed_source_scalar_TD',configuration=configuration,configuration_sha256=fingerprint,
 host=socket.gethostname(),numerical_threads=1,initial_energy_hartree=e0,initial_source_angular_order=old_nt,
 initial_norm=initial_norm,maximum_norm_drift=float(max(abs(np.array(norms)-initial_norm))),
 final_probability_last_radial_quarter=float(probability[x>.75*args.radial_length].sum()),
 duration_au=args.duration,gaussian_sigma_eV=args.sigma_eV,correlation_tail_over_initial=float(abs(damped[-1])/initial_norm),
 minimum_density=float(np.min(density)),elapsed_seconds=time.perf_counter()-start,
 scope='complete NO-stretch/bend product; fixed archived initial source; spin-free scalar J=0 nuclear response',
 absolute_molecular_cross_section=False,angular_and_time_convergence_certified=False)
assert report['maximum_norm_drift']<1e-7
Path('nocl_product_td.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez('nocl_product_td.npz',times_au=times,correlation=correlation,norms=np.array(norms),photons_eV=photons,density=density)
print(json.dumps(report,indent=2),flush=True)
