"""Independent finite absorbing-resolvent and restart checks."""
from pathlib import Path
import json
import numpy as np
from scipy.sparse.linalg import aslinearoperator
from matrix_trinity.quantum_dynamics import QuantumDynamics

rng=np.random.default_rng(808)
n=18;raw=rng.normal(size=(n,n))*.03;h=(raw+raw.T)/2+np.diag(np.linspace(0,3,n))
energies=np.array([.7,1.4,2.1]);d=np.r_[np.ones(4),np.linspace(.97,.3,n-4)]
s=np.r_[1.,.4,-.2,.1,np.zeros(n-4)]
q=QuantumDynamics(h,energy_bounds_cm=(-.5,3.5),coordinate_id='finite absorbing test')
observer=aslinearoperator(np.eye(n));state={}
def save(x):state.update({k:np.array(v,copy=True) for k,v in x.items()})
result=q.outgoing_response(s,energies,d,observer,observation_id='all coefficients',
 maximum_degree=1024,minimum_degree=256,checkpoint_interval=128,relative_tolerance=1e-10,eta_cm=.07)
exact=[]
for E in energies:
 z=(E+.07j-1.5)/2;root=np.sqrt(z*z-1)
 if root.imag<0:root=-root
 p=z-root
 effective=np.diag(2/(2*p)/d)-h+1.5*np.eye(n)+np.diag(2*p/2*d)
 exact.append(np.linalg.solve(effective,s))
error=float(np.max(abs(np.array(exact)-result['response'])))
q.outgoing_response(s,energies,d,observer,observation_id='all coefficients',maximum_degree=128,
 minimum_degree=128,checkpoint_interval=128,eta_cm=.07,checkpoint=save)
resumed=q.outgoing_response(s,energies,d,observer,observation_id='all coefficients',maximum_degree=1024,
 minimum_degree=256,checkpoint_interval=128,relative_tolerance=1e-10,eta_cm=.07,restart=state)
restart_error=float(np.max(abs(result['response']-resumed['response'])))
assert error<1e-8 and restart_error<1e-12
second=q.outgoing_response(s,energies,d,observer,observation_id='all coefficients',
 maximum_degree=2048,minimum_degree=256,checkpoint_interval=128,relative_tolerance=1e-10,eta_cm=.07,recurrence='second')
second_error=float(np.max(abs(np.array(exact)-second['response'])))
rotation=np.linalg.qr(rng.normal(size=(n,n)))[0]
mixed_d=rotation.T@np.diag(d)@rotation
second_mixed=q.outgoing_response(s,energies,aslinearoperator(mixed_d),observer,observation_id='all coefficients',
 maximum_degree=2048,minimum_degree=256,checkpoint_interval=128,relative_tolerance=1e-10,eta_cm=.07,
 recurrence='second',damping_spectrum=(float(min(d)),1.),damping_id='dense unitary damping')
exact_mixed=[]
for E in energies:
 z=(E+.07j-1.5)/2;root=np.sqrt(z*z-1)
 if root.imag<0:root=-root
 p=z-root
 exact_mixed.append(np.linalg.solve(np.linalg.inv(mixed_d)/p-h+1.5*np.eye(n)+p*mixed_d,s))
mixed_error=float(np.max(abs(np.array(exact_mixed)-second_mixed['response'])))
assert second_error<1e-8 and mixed_error<1e-8
state2={}
q.outgoing_response(s,energies,aslinearoperator(mixed_d),observer,observation_id='all coefficients',
 maximum_degree=128,minimum_degree=128,checkpoint_interval=128,eta_cm=.07,recurrence='second',
 damping_spectrum=(float(min(d)),1.),damping_id='dense unitary damping',checkpoint=lambda x:state2.update({k:np.array(v,copy=True) for k,v in x.items()}))
mixed_resumed=q.outgoing_response(s,energies,aslinearoperator(mixed_d),observer,observation_id='all coefficients',
 maximum_degree=2048,minimum_degree=256,checkpoint_interval=128,relative_tolerance=1e-10,eta_cm=.07,
 recurrence='second',damping_spectrum=(float(min(d)),1.),damping_id='dense unitary damping',restart=state2)
second_restart_error=float(np.max(abs(mixed_resumed['response']-second_mixed['response'])))
assert second_restart_error<1e-12
short_state={}
stationary=q.outgoing_response(s,energies,aslinearoperator(mixed_d),observer,observation_id='all coefficients',
 maximum_degree=32,minimum_degree=32,checkpoint_interval=32,relative_tolerance=1e-10,eta_cm=.07,
 recurrence='second',damping_spectrum=(float(min(d)),1.),damping_id='dense unitary damping',
 inverse_damping=aslinearoperator(np.linalg.inv(mixed_d)),refine_indices=(0,1,2),correction_maximum_steps=40,
 checkpoint=lambda x:short_state.update({k:np.array(v,copy=True) for k,v in x.items()}))
stationary_error=float(np.max(abs(np.array(exact_mixed)-stationary['response'])))
assert stationary_error<1e-8
stationary_restart=q.outgoing_response(s,energies,aslinearoperator(mixed_d),observer,
 observation_id='all coefficients',maximum_degree=32,minimum_degree=32,checkpoint_interval=32,
 relative_tolerance=1e-10,eta_cm=.07,recurrence='second',damping_spectrum=(float(min(d)),1.),
 damping_id='dense unitary damping',restart=short_state,
 inverse_damping=aslinearoperator(np.linalg.inv(mixed_d)),refine_indices=(0,1,2),correction_maximum_steps=40)
stationary_restart_error=float(np.max(abs(stationary_restart['response']-stationary['response'])))
assert stationary_restart_error<1e-12
report=dict(dense_effective_absorber_resolvent_error=error,restart_difference=restart_error,
 second_kind_dense_error=second_error,projected_damping_dense_error=mixed_error,
 projected_damping_restart_error=second_restart_error,
 stationary_correction_dense_error=stationary_error,
 stationary_without_extra_polynomials_restart_error=stationary_restart_error,
 diagnostics=result['diagnostics'])
Path('outgoing_projection_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
