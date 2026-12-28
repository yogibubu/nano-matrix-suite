"""Independent sine traces and order-two Cesaro outgoing summation checks."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import aslinearoperator
from matrix_dvr.sine_galerkin import sine_dvr_axis
from matrix_sparks.nuclear_continuum import RadialSurfaceTrace
from matrix_trinity.quantum_dynamics import QuantumDynamics

axis=sine_dvr_axis((.6,12.),80,evaluation_points=[5.,7.])
x=axis['nodes'];w=axis['weights'];L=11.4;origin=.6
k1=7*np.pi/L;k2=11*np.pi/L
wave=np.sqrt(w)*(np.sin(k1*(x-origin))+1j*np.sin(k2*(x-origin)))
mass=1700.;trace_errors=[]
for i,R in enumerate((5.,7.)):
 f=RadialSurfaceTrace(axis['values'][i],axis['derivatives'][i],mass=mass,transverse_shape=(1,))
 current=f.currents(f.observation@wave)[0,0]
 v=np.sin(k1*(R-origin))+1j*np.sin(k2*(R-origin))
 dv=k1*np.cos(k1*(R-origin))+1j*k2*np.cos(k2*(R-origin))
 trace_errors.append(float(abs(current-(v.conjugate()*dv).imag/mass)))
assert max(trace_errors)<1e-12
rng=np.random.default_rng(101);n=12;raw=rng.normal(size=(n,n))*.1
h=(raw+raw.T)/2+np.diag(np.linspace(0,3,n));d=np.linspace(.99,.5,n);s=rng.normal(size=n)
e=np.array([.7,1.6,2.2]);observer=aslinearoperator(np.eye(n))
owner=QuantumDynamics(h,energy_bounds_cm=(-1,4),coordinate_id='cesaro explicit matrix')
state={}
controls=dict(observation_id='all',recurrence='second',minimum_degree=64,checkpoint_interval=32,
 summation_order=2,relative_tolerance=1e-10)
r=owner.outgoing_response(s,e,d,observer,maximum_degree=64,**controls)
q0=d*s;q1=2*d*((h-1.5*np.eye(n))@q0/2.5);vectors=[q0,q1]
for _ in range(2,65):vectors.append(2*d*((h-1.5*np.eye(n))@vectors[-1]/2.5)-d*d*vectors[-2])
z=(e-1.5)/2.5+0j;root=np.sqrt(z*z-1);root=np.where(root.imag<0,-root,root);p=z-root
explicit=np.zeros((len(e),n),complex)
for k,v in enumerate(vectors):explicit+=2*p[:,None]**(k+1)/2.5*((65-k)*(66-k)/(65*66))*v
kernel_error=float(np.max(abs(explicit-r['response'])))
owner.outgoing_response(s,e,d,observer,maximum_degree=32,minimum_degree=32,checkpoint_interval=32,
 observation_id='all',recurrence='second',summation_order=2,checkpoint=lambda q:state.update({k:np.array(v,copy=True) for k,v in q.items()}))
resumed=owner.outgoing_response(s,e,d,observer,maximum_degree=64,restart=state,**controls)
restart_error=float(np.max(abs(resumed['response']-r['response'])))
assert kernel_error<1e-12 and restart_error<1e-12
report=dict(maximum_physical_trace_current_error=max(trace_errors),cesaro_explicit_weighted_sum_error=kernel_error,
 cesaro_restart_error=restart_error)
Path('exterior_response_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

# High-energy exterior representability, independent of the molecular field.
from scipy.constants import physical_constants
amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
mh,mo=1.00782503223,15.99491461957;mass=mh*(mo+mh)/(mo+2*mh)*amu
axis=sine_dvr_axis((.6,26.),253,evaluation_points=[16.,18.,20.])
x=axis['nodes'];L=25.4;envelope=np.sin(np.pi*(x-.6)/L)**8
free_errors=[]
for energy in (1.,3.,5.5):
 k=np.sqrt(2*mass*energy/physical_constants['Hartree energy in eV'][0])
 wave=np.sqrt(axis['weights'])*envelope*np.exp(1j*k*x)
 for i,R in enumerate((16.,18.,20.)):
  surface=RadialSurfaceTrace(axis['values'][i],axis['derivatives'][i],mass=mass,transverse_shape=(1,))
  actual=float(surface.currents(surface.observation@wave)[0,0])
  expected=np.sin(np.pi*(R-.6)/L)**16*k/mass
  free_errors.append(abs(actual/expected-1))
assert max(free_errors)<.005
report['maximum_exterior_free_wave_current_relative_error']=float(max(free_errors))
Path('exterior_response_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

from matrix_trinity.quantum_dynamics import outgoing_observation_values
state64={}
owner.outgoing_response(s,e,d,observer,maximum_degree=64,**controls,
 checkpoint=lambda q:state64.update({k:np.array(v,copy=True) for k,v in q.items()}))
tapered=outgoing_observation_values(state64,taper_from=state)
explicit=np.zeros((len(e),n),complex)
for k,v in enumerate(vectors):
 weight=1. if k<=32 else ((64-k)/32)**2
 explicit+=2*p[:,None]**(k+1)/2.5*weight*v
error=float(np.max(abs(explicit-tapered['response'])))
assert error<1e-12
report['late_taper_explicit_weighted_sum_error']=error
Path('exterior_response_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

# Same kinetic matrix, with independently qualified fast radial actions.
from matrix_dvr.jacobi_rotor import JacobiRotorHamiltonian,jacobi_rotor_basis
R=sine_dvr_axis((.6,5.),8);r=sine_dvr_axis((.8,4.),7)
basis=jacobi_rotor_basis(5,total_J=1,parity=1)
field=rng.normal(size=(8,7,5,2,2))*.02;field=(field+field.swapaxes(-1,-2))/2
args=(R['nodes'],r['nodes'],basis,R['kinetic']/1700,r['kinetic']/1600,field)
slow=JacobiRotorHamiltonian(*args,separation_mass=1700,fragment_mass=1600)
fast=JacobiRotorHamiltonian(*args,separation_mass=1700,fragment_mass=1600,
 separation_kinetic_operator=R['kinetic_operator']/1700,fragment_kinetic_operator=r['kinetic_operator']/1600)
trial=rng.normal(size=slow.shape[0])+1j*rng.normal(size=slow.shape[0])
error=float(np.max(abs(fast@trial-slow@trial)))
u=np.linalg.qr(rng.normal(size=(7,3)))[0]
contract_error=float(np.max(abs(fast.contract_fragment(u)@trial[:8*3*9*2]-slow.contract_fragment(u)@trial[:8*3*9*2])))
assert error<1e-12 and contract_error<1e-12
report['fast_radial_complex_action_error']=error
report['fast_contracted_radial_action_error']=contract_error
Path('exterior_response_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

packed=JacobiRotorHamiltonian(*args,separation_mass=1700,fragment_mass=1600,
 separation_kinetic_operator=R['kinetic_operator']/1700,fragment_kinetic_operator=r['kinetic_operator']/1600,
 packed_angular=True)
packed_error=float(np.max(abs(packed@trial-slow@trial)))
assert packed_error<1e-12
report['packed_angular_complex_action_error']=packed_error
Path('exterior_response_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

# Arbitrary radial-axis placement preserves projection and adjoint pairing.
value=axis['values'][0];derivative=axis['derivatives'][0]
f0=RadialSurfaceTrace(value,derivative,mass=1700,transverse_shape=(2,))
f1=RadialSurfaceTrace(value,derivative,mass=1700,transverse_shape=(2,),radial_axis=1)
q=rng.normal(size=(len(value),2))+1j*rng.normal(size=(len(value),2))
axis_error=float(np.max(abs(f0.observation@q.ravel()-f1.observation@q.T.ravel())))
z=rng.normal(size=4)+1j*rng.normal(size=4)
adjoint_error=float(abs(np.vdot(f1.observation@q.T.ravel(),z)-np.vdot(q.T.ravel(),f1.observation.rmatvec(z))))
assert axis_error<1e-12 and adjoint_error<1e-12
report.update(radial_axis_placement_error=axis_error,radial_trace_adjoint_error=adjoint_error)
Path('exterior_response_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
