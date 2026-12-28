"""Finite water outgoing-current audit; not an asymptotic product assignment."""
import argparse,json,time,socket,hashlib
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from scipy.sparse.linalg import LinearOperator
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import RadialFluxSurface
from matrix_dvr.jacobi_rotor import jacobi_rotor_basis,JacobiRotorHamiltonian
from matrix_trinity.quantum_dynamics import QuantumDynamics

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--degree',type=int,default=4096)
p.add_argument('--damping-strength',type=float,default=.2);a=p.parse_args();start=time.perf_counter()
root=Path('..');reference=root/'optical_j48';meta=json.loads((reference/'optical_td.json').read_text());c=meta['configuration']
amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
Hcm=physical_constants['hartree-inverse meter relationship'][0]/100;HeV=physical_constants['Hartree energy in eV'][0]
mh,mo=1.00782503223,15.99491461957;muR=mh*(mo+mh)/(mo+2*mh)*amu;mur=mh*mo/(mh+mo)*amu
Rb=np.r_[[.6,1.,1.4,1.7,2.,2.4,3.,4.],np.arange(5.,c['radius'],1.),c['radius']]
rb=np.r_[[.8,1.2,1.5,1.8,2.1,2.5,3.,4.],np.arange(5.,c['radius'],1.),c['radius']]
bR=FiniteElementDVR(Rb-Rb[0],order=c['order']);br=FiniteElementDVR(rb-rb[0],order=c['order'])
R=bR.nodes[:-1]+Rb[0];r=br.nodes[:-1]+rb[0];basis=jacobi_rotor_basis(c['angular'],total_J=1,parity=1)
with np.load(reference/'prepared.npz') as q:field=q['field']/27.21138;source=q['source'];e0=float(q['initial_energy'])
h=JacobiRotorHamiltonian(R,r,basis,bR.kinetic()[:-1,:-1]/muR,br.kinetic()[:-1,:-1]/mur,field,separation_mass=muR,fragment_mass=mur)
surfaces=[RadialFluxSurface(R,h.tr,cut,h.packet_shape[1:]) for cut in (3.,4.,5.)]
sizes=np.r_[0,np.cumsum([f.observation.shape[0] for f in surfaces])]
observer=LinearOperator((int(sizes[-1]),h.shape[0]),matvec=lambda x:np.concatenate([f.observation@x for f in surfaces]),dtype=float)
identity='|'.join(f.identity for f in surfaces)
damping=np.exp(-a.damping_strength*(np.maximum(R[:,None]-5.5,0)**2+np.maximum(r[None,:]-5.5,0)**2))
damping=np.broadcast_to(damping[:,:,None,None],h.packet_shape).ravel().copy()
hc=LinearOperator(h.shape,matvec=lambda x:Hcm*(h@x),rmatvec=lambda x:Hcm*(h@x),dtype=float)
coordinate_id='water-outgoing:'+hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
dyn=QuantumDynamics(hc,energy_bounds_cm=np.array(h.energy_bounds)*Hcm,coordinate_id=coordinate_id,maximum_workspace_bytes=2*1024**3)
photons=np.array([9.,10.2,10.6]);restart=None
if Path('checkpoint.npz').exists():
 with np.load('checkpoint.npz') as q:restart={k:q[k] for k in q.files}
def save(q):
 np.savez('checkpoint.tmp.npz',**q);Path('checkpoint.tmp.npz').replace('checkpoint.npz')
 print(json.dumps(dict(degree=int(q['degree']),elapsed_seconds=time.perf_counter()-start)),flush=True)
result=dyn.outgoing_response(source.ravel(),(photons/HeV+e0)*Hcm,damping,observer,
 observation_id=identity,maximum_degree=a.degree,minimum_degree=1024,checkpoint_interval=512,
 relative_tolerance=.005,checkpoint=save,restart=restart)
response=result['response']*Hcm;density=result['spectral_density_per_cm']*Hcm
currents=np.array([f.currents(response[:,sizes[i]:sizes[i+1]]).sum(axis=1) for i,f in enumerate(surfaces)]).T
np.savez_compressed('outgoing_flux.npz',photon_eV=photons,response=response,observation_offsets=sizes,
 currents=currents,density_per_hartree=density,separation=R,fragment=r)
report=dict(host=socket.gethostname(),elapsed_seconds=time.perf_counter()-start,dimension=h.shape[0],photon_eV=photons.tolist(),
 surfaces_bohr=[3.,4.,5.],outward_currents=currents.tolist(),density_per_hartree=density.tolist(),
 two_arrangement_flux_to_total_density=(currents/(np.pi*density[:,None])).tolist(),
 damping_strength=a.damping_strength,diagnostics=result['diagnostics'],
 interpretation='Finite-DVR outgoing current audit. Currents are not assigned to OH(v,N); asymptotic/channel and external-grid convergence are separate.')
Path('outgoing_flux.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
