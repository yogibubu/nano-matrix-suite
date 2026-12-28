"""Full four-state J=1/parity-odd water optical correlation; no new QM."""
import argparse,hashlib,json,socket,time
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from scipy.special import eval_legendre
from scipy.sparse.linalg import LinearOperator
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import nuclear_density_from_correlation,photodissociation_cross_section
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.jacobi_rotor import jacobi_rotor_basis,JacobiRotorHamiltonian
from matrix_dvr.jacobi_bend import legendre_bend_dvr
from matrix_trinity.quantum_dynamics import QuantumDynamics
from water_optical_reference import WaterOpticalReference

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--order',type=int,default=6)
parser.add_argument('--angular',type=int,default=24)
parser.add_argument('--duration',type=float,default=600.)
parser.add_argument('--sigma',type=float,default=.1)
parser.add_argument('--radius',type=float,default=12.)
parser.add_argument('--radial-step',type=float)
parser.add_argument('--prepare-only',action='store_true')
args=parser.parse_args();start=time.perf_counter()
if not(4<=args.order<=12 and 8<=args.angular<=64 and 0<args.duration<=2000 and 0<args.sigma and args.radius>=10 and (args.radial_step is None or 0<args.radial_step<=1)):parser.error('Finite declared numerical controls required')
root=Path('..')
amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
Htocm=physical_constants['hartree-inverse meter relationship'][0]/100
HtoeV=physical_constants['Hartree energy in eV'][0]
autofs=physical_constants['atomic unit of time'][0]*1e15
bohr_cm=physical_constants['Bohr radius'][0]*100
mH,mO=1.00782503223,15.99491461957
muR=mH*(mO+mH)/(mO+2*mH)*amu;mur=mH*mO/(mH+mO)*amu
rbounds=np.r_[[.6,1.,1.4,1.7,2.,2.4,3.,4.],np.arange(5.,args.radius,1.),args.radius]
fbounds=np.r_[[.8,1.2,1.5,1.8,2.1,2.5,3.,4.],np.arange(5.,args.radius,1.),args.radius]
if args.radial_step is not None:
 rbounds=np.linspace(.6,args.radius,int(np.ceil((args.radius-.6)/args.radial_step))+1)
 fbounds=np.linspace(.8,args.radius,int(np.ceil((args.radius-.8)/args.radial_step))+1)
bR=FiniteElementDVR(rbounds-rbounds[0],order=args.order)
br=FiniteElementDVR(fbounds-fbounds[0],order=args.order)
R=bR.nodes[:-1]+rbounds[0];r=br.nodes[:-1]+fbounds[0]
basis=jacobi_rotor_basis(args.angular,total_J=1,parity=1)
rg=r[None,:,None];sep=R[:,None,None];cosine=basis.bend.cosines[None,None,:]
model=WaterOpticalReference(root)
configuration=dict(order=args.order,angular=args.angular,radius=args.radius,
 radial_step=args.radial_step,
 field_sha256=model.energy.source_sha256,dipole_sha256=[d.source_sha256 for d in model.dipoles],
 optical_map_sha256=hashlib.sha256(Path(__file__).with_name('water_optical_reference.py').read_bytes()).hexdigest(),
 source_sha256=hashlib.sha256((root/'bound_box/bound.npz').read_bytes()).hexdigest())
fingerprint=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
prep=Path('prepared.npz')
if prep.exists():
 with np.load(prep) as a:
  if str(a['fingerprint'])!=fingerprint:raise ValueError('Frozen preparation configuration differs')
  field=a['field'];source=a['source'];e0=float(a['initial_energy']);nuclear_norm=float(a['nuclear_norm'])
else:
 field,moments=model.jacobi_field_and_moments(rg,sep,cosine,first_mass=mH,center_mass=mO)
 with np.load(root/'bound_box/bound.npz') as a:
  old=a['packet'];oldR=a['separation'];oldr=a['fragment'];oldnt=len(a['cosines']);e0=float(a['energy'])
 def transfer(n,lo,hi,new,weights):
  U=np.sqrt(2/(n+1))*np.sin(np.pi*np.arange(1,n+1)[:,None]*np.arange(1,n+1)[None,:]/(n+1))
  T=np.sqrt(weights[:,None]*2/(hi-lo))*np.sin(np.pi*(new[:,None]-lo)*np.arange(1,n+1)[None,:]/(hi-lo))@U.T
  T[(new<=lo)|(new>=hi)]=0
  return T
 packet=CurvilinearSineDVR._axis(old,0,transfer(len(oldR),.6,4.,R,bR.weights[:-1]))
 packet=CurvilinearSineDVR._axis(packet,1,transfer(len(oldr),.8,3.4,r,br.weights[:-1]))
 j=np.arange(oldnt)
 angular=(np.sqrt(basis.bend.weights[:,None]*(2*j+1)/2)*eval_legendre(j[None,:],basis.bend.cosines[:,None]))@legendre_bend_dvr(oldnt).modal_to_dvr.T
 packet=CurvilinearSineDVR._axis(packet,2,angular)
 nuclear_norm=float(np.vdot(packet,packet).real)
 if abs(nuclear_norm-1)>.005:raise ValueError('Source transfer loses more than 0.5%; refine the basis, do not renormalize')
 source=np.zeros((len(R),len(r),basis.dimension,4))
 for k,s,U in zip(basis.helicities,basis.slices,basis.transforms):
  component=0 if k==0 else 1
  sign=-1 if k==0 else 1
  dvr=sign*packet[:,:,:,None]*moments[...,component]/np.sqrt(3.)
  source[:,:,s,:]=CurvilinearSineDVR._axis(dvr,2,U.T)
 np.savez(prep,fingerprint=fingerprint,field=field,source=source,initial_energy=e0,nuclear_norm=nuclear_norm)
if args.prepare_only:
 report=dict(configuration=configuration,fingerprint=fingerprint,packet_shape=list(source.shape),
  nuclear_source_norm=nuclear_norm,elapsed_seconds=time.perf_counter()-start)
 Path('preparation.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2),flush=True)
 raise SystemExit(0)
field=field/27.21138
h=JacobiRotorHamiltonian(R,r,basis,bR.kinetic()[:-1,:-1]/muR,br.kinetic()[:-1,:-1]/mur,field,
 separation_mass=muR,fragment_mass=mur)
hcm=LinearOperator(h.shape,matvec=lambda x:Htocm*(h@x),rmatvec=lambda x:Htocm*(h@x),dtype=float)
times=np.linspace(0,args.duration,int(np.ceil(args.duration/2))+1)
dyn=QuantumDynamics(hcm,energy_bounds_cm=np.array(h.energy_bounds)*Htocm,coordinate_id='water-public-four-state-fixed-diabatic-J1-odd:'+fingerprint,
 maximum_workspace_bytes=1024**3,maximum_degree=32768)
print(json.dumps(dict(stage='propagation',dimension=h.shape[0],source_norm=float(np.vdot(source,source).real),nuclear_norm=nuclear_norm,
 bounds_hartree=h.energy_bounds,elapsed_seconds=time.perf_counter()-start)),flush=True)
result=dyn.correlate(source.ravel(),times*autofs,tolerance=1e-8,initial_energy_cm=e0*Htocm,return_final_packet=True)
correlation=result['values'];photons=np.linspace(7.5,12.2,471)
damped=correlation*np.exp(-.5*(args.sigma/HtoeV*times)**2)
density=nuclear_density_from_correlation(times,damped[:,None],photons/HtoeV)[:,0]
cross=photodissociation_cross_section(photons/HtoeV,density,polarization_factor=1.)*bohr_cm**2
final=result['final_packet'].reshape(h.packet_shape);prob=abs(final)**2
report=dict(status='completed_coupled_J1_optical_correlation',configuration=configuration,host=socket.gethostname(),
 elapsed_seconds=time.perf_counter()-start,dimension=h.shape[0],duration_au=args.duration,gaussian_sigma_eV=args.sigma,
 initial_energy_eV=e0*HtoeV,nuclear_source_norm=nuclear_norm,optical_source_norm=float(correlation[0].real),
 final_packet_norm=float(prob.sum()),norm_relative_difference=float(abs(prob.sum()/correlation[0].real-1)),
 correlation_tail_fraction=float(abs(damped[-1])/abs(correlation[0])),minimum_density=float(min(density)),
 peak_eV=float(photons[np.argmax(cross)]),peak_cross_section_cm2=float(max(cross)),
 final_diabatic_populations=prob.sum(axis=(0,1,2)).tolist(),
 final_probability_R_gt_8=float(prob[R>8].sum()),final_probability_r_gt_8=float(prob[:,r>8].sum()),
 kinetic_J=1,helicities=list(basis.helicities),electronic_states=4,source_isotropic_factor_already_included=True,
 experimental_energy_shift_eV=0.,production_converged=False,product_flux_computed=False,diagnostics=result['diagnostics'])
np.savez('optical_td.npz',times_au=times,correlation=correlation,photons_eV=photons,density=density,cross_section_cm2=cross,
 final_packet=final,separation=R,fragment=r)
Path('optical_td.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
