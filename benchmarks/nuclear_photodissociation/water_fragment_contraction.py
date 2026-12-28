"""Fixed-fragment DVR contraction versus the complete water optical operator."""
import argparse,json,time,socket
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from scipy.sparse.linalg import LinearOperator
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import nuclear_density_from_correlation,photodissociation_cross_section
from matrix_dvr.jacobi_rotor import jacobi_rotor_basis,JacobiRotorHamiltonian
from matrix_trinity.quantum_dynamics import QuantumDynamics
from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct
from water_optical_reference import WaterOpticalReference

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--retained',type=int,required=True)
p.add_argument('--duration',type=float,default=800.);a=p.parse_args();start=time.perf_counter()
root=Path('..');reference=root/'optical_j48'
meta=json.loads((reference/'optical_td.json').read_text());config=meta['configuration']
amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
Hcm=physical_constants['hartree-inverse meter relationship'][0]/100
HeV=physical_constants['Hartree energy in eV'][0];autofs=physical_constants['atomic unit of time'][0]*1e15
bohr_cm=physical_constants['Bohr radius'][0]*100
mh,mo=1.00782503223,15.99491461957;muR=mh*(mo+mh)/(mo+2*mh)*amu;mur=mh*mo/(mh+mo)*amu
Rbounds=np.r_[[.6,1.,1.4,1.7,2.,2.4,3.,4.],np.arange(5.,config['radius'],1.),config['radius']]
rbounds=np.r_[[.8,1.2,1.5,1.8,2.1,2.5,3.,4.],np.arange(5.,config['radius'],1.),config['radius']]
bR=FiniteElementDVR(Rbounds-Rbounds[0],order=config['order']);br=FiniteElementDVR(rbounds-rbounds[0],order=config['order'])
R=bR.nodes[:-1]+Rbounds[0];r=br.nodes[:-1]+rbounds[0]
basis=jacobi_rotor_basis(config['angular'],total_J=1,parity=1)
with np.load(reference/'prepared.npz') as q:
 field=q['field']/27.21138;source=q['source'];e0=float(q['initial_energy'])
h=JacobiRotorHamiltonian(R,r,basis,bR.kinetic()[:-1,:-1]/muR,br.kinetic()[:-1,:-1]/mur,field,separation_mass=muR,fragment_mass=mur)
model=WaterOpticalReference(root)
x,y,c=model.jacobi(r[:,None],16.,basis.bend.cosines[None,:],first_mass=mh,center_mass=mo)
curve=np.average(np.linalg.eigvalsh(model.matrix(x,y,c))[...,0],weights=basis.bend.weights,axis=-1)/27.21138
levels,vectors=np.linalg.eigh(h.tf+np.diag(curve))
if not 1<=a.retained<=len(levels):p.error('Retained count exceeds the primitive fragment basis')
ceiling=levels[-1]+1 if a.retained==len(levels) else .5*sum(levels[a.retained-1:a.retained+1])
selection=ContractedModeProduct(levels*Hcm,vectors,np.array([0.]),ceiling*Hcm)
nm=int(selection.counts[0]);contracted=h.contract_fragment(selection.core_vectors[:,:nm],maximum_workspace_bytes=6*1024**3)
s=contracted.project_packet(source);norm0=float(np.vdot(source,source).real);norm=float(np.vdot(s,s).real)
trial=s.ravel();timings={}
for label,operator,packet in [('full',h,source.ravel()),('contracted',contracted,trial)]:
 operator@packet;t=time.perf_counter()
 for _ in range(5):operator@packet
 timings[label]=(time.perf_counter()-t)/5
preparation=time.perf_counter()-start
report=dict(retained=nm,primitive_fragment=len(r),dimension=contracted.shape[0],full_dimension=h.shape[0],
 source_omitted_norm_fraction=1-norm/norm0,matvec_seconds=timings,preparation_seconds=preparation,
 internal_selection=selection.diagnostics,operator=contracted.diagnostics,host=socket.gethostname())
print(json.dumps(dict(stage='prepared',**report)),flush=True)
hc=LinearOperator(contracted.shape,matvec=lambda x:Hcm*(contracted@x),rmatvec=lambda x:Hcm*(contracted@x),dtype=float)
dyn=QuantumDynamics(hc,energy_bounds_cm=np.array(contracted.energy_bounds)*Hcm,coordinate_id='water-fixed-fragment-contraction',maximum_workspace_bytes=1024**3)
t=np.arange(0,a.duration+1,2.);result=dyn.correlate(trial,t*autofs,tolerance=1e-8,initial_energy_cm=e0*Hcm)
photons=np.linspace(7.5,12.2,471);sigma=.15
rho=nuclear_density_from_correlation(t,(result['values']*np.exp(-.5*(sigma/HeV*t)**2))[:,None],photons/HeV)[:,0]
cross=photodissociation_cross_section(photons/HeV,rho,polarization_factor=1.)*bohr_cm**2
np.savez_compressed('contracted_optical.npz',times_au=t,correlation=result['values'],photons_eV=photons,cross_section_cm2=cross,fragment_energies_hartree=levels,fragment_vectors=selection.core_vectors[:,:nm])
report.update(elapsed_seconds=time.perf_counter()-start,diagnostics=result['diagnostics'],sigma_eV=sigma,duration_au=a.duration,
 scope='Convergence of an unchanged finite water Hamiltonian; the generator curve selects functions only and does not replace any potential.')
Path('contraction.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
