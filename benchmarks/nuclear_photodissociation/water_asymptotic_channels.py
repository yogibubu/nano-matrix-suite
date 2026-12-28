"""Variational asymptotic channels of the unchanged supplied water field."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_dvr.sine_galerkin import sine_dvr_axis
from matrix_dvr.jacobi_rotor import jacobi_rotor_basis,JacobiRotorHamiltonian
from water_optical_reference import WaterOpticalReference

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--levels',type=int,default=128)
p.add_argument('--preparation',default='outgoing_fine24')
p.add_argument('--retained',type=int,default=24)
p.add_argument('--dense-matrix-mib',type=int,default=512,help='Maximum size of one dense Hamiltonian matrix in MiB')
p.add_argument('--first-level',type=int,default=0,help='Zero-based index of the first eigenstate to compute')
a=p.parse_args();start=time.perf_counter()
if a.dense_matrix_mib<1:p.error('Positive dense matrix budget required')
if a.first_level<0:p.error('Nonnegative first eigenstate index required')
root=Path('..');preparation=json.loads((root/a.preparation/'preparation.json').read_text());configuration=preparation['configuration']
full_fragment=preparation.get('exterior',{}).get('full_fragment',False)
amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
mur=1.00782503223*15.99491461957/(1.00782503223+15.99491461957)*amu
rb=np.linspace(.8,configuration['radius'],int(np.ceil((configuration['radius']-.8)/configuration['radial_step']))+1)
br=FiniteElementDVR(rb-.8,order=configuration['order']);r=br.nodes[:-1]+.8;tf=br.kinetic()[:-1,:-1]/mur
if full_fragment:
 axis=sine_dvr_axis((.8,configuration['radius']),preparation['exterior']['fragment_count'])
 r=axis['nodes'];tf=axis['kinetic']/mur
nt=configuration['angular'];model=WaterOpticalReference(root);b0=jacobi_rotor_basis(nt,total_J=0,parity=0)
x,y,z=model.jacobi(r[:,None],16.,b0.bend.cosines[None,:],first_mass=1.00782503223,center_mass=15.99491461957)
curve=np.average(np.linalg.eigvalsh(model.matrix(x,y,z))[...,0],weights=b0.bend.weights,axis=-1)/27.21138
_,u=np.linalg.eigh(tf+np.diag(curve));u=u[:,:a.retained]
frozen=root/a.preparation/'outgoing_inputs.npz'
if frozen.exists() and not full_fragment:
 with np.load(frozen) as q:
  old=q['fragment_functions']
  if old.shape!=u.shape or np.max(abs(old-u))>1e-10:
   raise ValueError('Saved fragment basis and generator differ')
  u=old
field=model.matrix(r[None,:,None],16.,b0.bend.cosines[None,None,:])/27.21138
records=[]
for K,J,parity in [(0,0,0),(1,1,0)]:
 basis=jacobi_rotor_basis(nt,total_J=J,parity=parity)
 parent=JacobiRotorHamiltonian([1e12],r,basis,[[0.]],tf,field,separation_mass=1e20,fragment_mass=mur)
 h=parent.contract_fragment(u,maximum_workspace_bytes=256*1024**2)
 t=time.perf_counter()
 if a.levels<1 or a.first_level+a.levels>=h.shape[0]-1:p.error('Bounded internal eigenwindow required')
 if a.first_level or a.levels>h.shape[0]//8:
  if h.shape[0]**2*8>a.dense_matrix_mib*1024**2:
   raise MemoryError(f'Dense internal eigensolver exceeds {a.dense_matrix_mib} MiB matrix budget')
  dense=h.matmat(np.eye(h.shape[0]))
  if np.max(abs(dense-dense.T))>1e-11:raise ArithmeticError('Internal matrix lost Hermiticity')
  e,v=eigh(dense,subset_by_index=(a.first_level,a.first_level+a.levels-1),overwrite_a=True,check_finite=False)
  del dense
 else:
  e,v=eigsh(h,k=a.levels,which='SA',tol=1e-7,maxiter=3000,
   v0=np.random.default_rng(722+K).normal(size=h.shape[0]))
 ix=np.argsort(e);e=e[ix];v=v[:,ix]
 residual=np.array([np.linalg.norm(h@v[:,j]-e[j]*v[:,j]) for j in range(len(e))])
 probability=abs(v.reshape(a.retained,len(basis.degrees[0]),4,-1))**2
 angular=probability.sum(axis=(0,2));dominant=np.argmax(angular,axis=0)+K
 confidence=angular.max(axis=0)
 np.savez_compressed(f'asymptotic_K{K}.npz',energies_hartree=e,vectors=v,fragment_functions=u,fragment_radii=r,
  dominant_angular_index=dominant,angular_character=confidence,residual_hartree=residual)
 row=dict(K=K,first_level=a.first_level,levels=a.levels,minimum_eV=float(e[0]*27.21138),maximum_eV=float(e[-1]*27.21138),
  maximum_residual_hartree=float(max(residual)),minimum_angular_character=float(min(confidence)),
  median_angular_character=float(np.median(confidence)),elapsed_seconds=time.perf_counter()-t)
 records.append(row);print(json.dumps(row),flush=True)
 report=dict(records=records,retained_fragment=a.retained,configuration=configuration,elapsed_seconds=time.perf_counter()-start,
  dense_matrix_mib=a.dense_matrix_mib,
  source='Exact fixed-coordinate asymptote of the supplied NN field, including all electronic/angular couplings.',
  labeling='Angular character is recorded, not assumed to define pure OH(v,N). Channel-count and matching-radius convergence remain independent.')
 Path('asymptotic_channels.json').write_text(json.dumps(report,indent=2)+'\n')
