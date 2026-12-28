"""Dense, free-rotation and J=0 checks of the general Jacobi rotor owner."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator
from scipy.sparse import diags
from matrix_dvr.jacobi_rotor import jacobi_rotor_basis,JacobiRotorHamiltonian
from matrix_dvr.jacobi_bend import jacobi_product_operator
from matrix_trinity.quantum_dynamics import QuantumDynamics,PHASE_PER_CM_FS

errors=[]
for J in range(4):
 for parity in (0,1):
  if J==0 and parity==1:continue
  b=jacobi_rotor_basis(7,total_J=J,parity=parity)
  h=JacobiRotorHamiltonian([1.],[1.],b,[[0.]],[[0.]],np.zeros((1,1,7,1,1)),separation_mass=.5,fragment_mass=1e30)
  dense=h.matmat(np.eye(h.shape[0]));expected=[]
  for j in range(7):
   expected.extend(l*(l+1) for l in range(abs(J-j),J+j+1) if (l+j)%2==parity)
  errors.append(float(max(abs(np.linalg.eigvalsh(dense)-sorted(expected)))))

rng=np.random.default_rng(907)
b=jacobi_rotor_basis(5,total_J=1,parity=1)
v=rng.normal(size=(2,3,5,2,2));v=(v+v.swapaxes(-1,-2))*.02
tr=np.array([[.3,-.1],[-.1,.4]]);tf=np.diag([.2,.3,.5])
h=JacobiRotorHamiltonian([1.2,2.],[1.,1.5,2.],b,tr,tf,v,separation_mass=8.,fragment_mass=5.)
dense=h.matmat(np.eye(h.shape[0]));herm=float(max(abs(dense-dense.T).ravel()))
e,u=eigh(dense);packet=rng.normal(size=h.shape[0]);packet/=np.linalg.norm(packet)
scaled=LinearOperator(h.shape,matvec=lambda x:1000*(h@x),rmatvec=lambda x:1000*(h@x),dtype=float)
dynamics=QuantumDynamics(scaled,energy_bounds_cm=np.array(h.energy_bounds)*1000,coordinate_id='Jacobi test')
times=np.linspace(0,20,51);result=dynamics.correlate(packet,times,tolerance=1e-9,return_final_packet=True)
exact=(np.exp(-1j*times[:,None]*e[None,:]*1000*PHASE_PER_CM_FS)@abs(u.T@packet)**2)
prop_error=float(max(abs(exact-result['values'])))
final_exact=u@(np.exp(-1j*times[-1]*e*1000*PHASE_PER_CM_FS)*(u.T@packet))
final_error=float(max(abs(final_exact-result['final_packet'])))
complex_result=dynamics.correlate(packet.astype(complex),times,tolerance=1e-9,return_final_packet=True)
real_complex_error=float(max(abs(result['values']-complex_result['values'])))
diagonal=QuantumDynamics(diags([10.,20.,40.]),energy_bounds_cm=(10.,40.),coordinate_id='diagonal final packet')
dp=np.array([1.,2.,3.])/np.sqrt(14.)
dr=diagonal.correlate(dp,times,initial_energy_cm=7.,return_final_packet=True)
diagonal_error=float(max(abs(dr['final_packet']-dp*np.exp(-1j*times[-1]*PHASE_PER_CM_FS*np.array([10.,20.,40.])))))
b0=jacobi_rotor_basis(5,total_J=0,parity=0)
h0=JacobiRotorHamiltonian([1.2,2.],[1.,1.5,2.],b0,tr,tf,v[...,:1,:1],separation_mass=8.,fragment_mass=5.)
scalar=jacobi_product_operator([1.2,2.],[1.,1.5,2.],b0.bend,tr,tf,v[...,0,0],separation_mass=8.,fragment_mass=5.)
x=rng.normal(size=(2,3,5));U=b0.transforms[0]
modal=np.einsum('tj,art->arj',U,x)
out=h0@modal.ravel();out=np.einsum('tj,arj->art',U,out.reshape(2,3,5))
scalar_error=float(max(abs(out.ravel()-scalar@x.ravel())))
report=dict(free_rotation_error=max(errors),hermiticity_error=herm,J0_owner_difference=scalar_error,
 correlation_dense_error=prop_error,final_packet_dense_error=final_error,diagonal_final_packet_error=diagonal_error,real_complex_recurrence_error=real_complex_error,diagnostics=result['diagnostics'])
Path('rotor_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
assert max(errors)<1e-10 and herm<1e-12 and scalar_error<1e-12 and prop_error<1e-8 and final_error<1e-8 and real_complex_error<1e-12
assert diagonal_error<1e-14
try:
 jacobi_rotor_basis(5,total_J=1,parity=True)
except ValueError:pass
else:raise AssertionError('Boolean parity accepted')
try:
 JacobiRotorHamiltonian([1.2,2.],[1.,1.5,2.],b,-tr,tf,v,separation_mass=8.,fragment_mass=5.)
except ValueError:pass
else:raise AssertionError('Negative radial kinetic operator accepted')
u=np.linalg.qr(rng.normal(size=(3,2)))[0]
contracted=h.contract_fragment(u)
quadrature=h.contract_fragment(u,potential_representation='quadrature')
embedding=np.stack([contracted.lift_packet(x.reshape(contracted.packet_shape)).ravel()
 for x in np.eye(contracted.shape[0])],axis=1)
contracted_dense=contracted.matmat(np.eye(contracted.shape[0]))
contraction_error=float(np.max(abs(contracted_dense-embedding.T@dense@embedding)))
project_error=float(np.max(abs(contracted.project_packet(packet.reshape(h.packet_shape)).ravel()-embedding.T@packet)))
assert contraction_error<1e-12 and project_error<1e-12
quadrature_error=float(np.max(abs(quadrature.matmat(np.eye(contracted.shape[0]))-contracted_dense)))
assert quadrature_error<1e-12
report.update(contracted_dense_error=contraction_error,contracted_packet_projection_error=project_error,
 exact_quadrature_contraction_error=quadrature_error)
Path('rotor_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(contraction_dense_error=contraction_error,project_packet_error=project_error)))

# Independent radial blocks extracted from the explicitly assembled operator.
shift=np.full(contracted.packet_shape,1.2+.3j)
inverse=contracted.radial_block_inverse(shift,maximum_workspace_bytes=16*1024**2)
nR=contracted.packet_shape[0];nb=int(np.prod(contracted.packet_shape[1:]))
explicit=np.zeros_like(contracted_dense,dtype=complex)
for block in range(nb):
 rows=np.arange(nR)*nb+block
 explicit[np.ix_(rows,rows)]=(1.2+.3j)*np.eye(nR)-contracted_dense[np.ix_(rows,rows)]
v=rng.normal(size=contracted.shape[0])+1j*rng.normal(size=contracted.shape[0])
block_inverse_error=float(np.max(abs(explicit@(inverse@v)-v)))
assert block_inverse_error<1e-11
report['radial_block_inverse_error']=block_inverse_error
Path('rotor_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(radial_block_inverse_error=block_inverse_error)))
