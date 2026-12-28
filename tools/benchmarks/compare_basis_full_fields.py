"""Fixed-orbital full-response fields for the def2-SVP/aug-cc-pVDZ-PP control.

Reuses the qualified Gaussian orbital reader/symmetry mapping, native PySCF
TDDFT products, SciPy GMRES and the existing TRINITY multipole-field owner.
There is no SCF, parameter change, root shift or intensity clipping.
"""
from pathlib import Path
import argparse,json,platform,sys,time,hashlib,os
p=argparse.ArgumentParser();p.add_argument('metal',choices=['Ag','Au']);p.add_argument('basis',choices=['svp','aug']);p.add_argument('--root',type=Path,required=True);p.add_argument('--threads',type=int,default=16);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--compute-host',required=True);p.add_argument('--memory-mb',type=int,default=50000);p.add_argument('--blas-threads',type=int,default=1);p.add_argument('--operator-probe',action='store_true');p.add_argument('--concurrent-jobs',type=int,default=1);p.add_argument('--cpu-limit',type=int);p.add_argument('--archive-capacity',type=int,default=64);p.add_argument('--pause-file',type=Path);p.add_argument('--reference-product',type=Path);a=p.parse_args()
if platform.node().lower()!=a.compute_host.lower():raise RuntimeError('Compute-host identity does not match the authorized host')
from matrix_core.cpu_resources import CPUThreadBudget
if a.memory_mb<1:raise ValueError('Positive memory budget required')
budget=CPUThreadBudget(a.threads,a.blas_threads,a.concurrent_jobs,a.cpu_limit)
environment=budget.environment()
if 'numpy' in sys.modules and any(os.environ.get(k)!=v for k,v in environment.items()):
 # A sitecustomize or eager package import may have initialized vendor BLAS.
 # Re-exec only before any electronic work, with the correct initial environment.
 os.execve(sys.executable,[sys.executable,*sys.argv],dict(os.environ,**environment))
os.environ.update(environment)
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator,gmres
from threadpoolctl import threadpool_info
from matrix_core.atomic_io import atomic_json_write
from matrix_pyscf.response_checkpoint import ResponseActionArchive,atomic_npz,exclusive_response_run
from pyscf import dft,gto,lib,tdscf
from pyscf.tools import molden
from pyscf.gto.basis import parse_gaussian
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_gfn2.multipole import cumulative_atomic_multipoles
from matrix_trinity.multipolar_field import atomic_multipole_field
lib.num_threads(a.threads)
import atexit
budget_scope=budget.activate();runtime_threads=budget_scope.__enter__();atexit.register(budget_scope.__exit__,None,None,None)
b=a.inputs/'benchmark_tools';sys.path.insert(0,str(b))
from projected_tddft import load_reference
from windowed_tddft import dipole_symmetry
out=a.root/a.metal/a.basis;out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
run_lock=exclusive_response_run(out);run_lock.__enter__();atexit.register(run_lock.__exit__,None,None,None)
def progress(stage,**kw):
 d=dict(stage=stage,seconds=time.monotonic()-start,**kw);atomic_json_write(out/'progress.json',d,allow_nan=False);print(d,flush=True)
if a.basis=='svp':
 source=a.inputs/a.metal/a.basis/'reference.fchk';mol,c,e,occ=load_reference(source,a.metal);metric_error=float(abs(c.T@mol.intor_symmetric('int1e_ovlp')@c-np.eye(c.shape[1])).max())
else:
 source=a.inputs/a.metal/a.basis/'reference.fchk'
 basisfile=a.inputs/a.metal/a.basis/'basis.gbs'
 f=_read_fchk_blocks(source);xyz=np.array(f['Current cartesian coordinates']).reshape(-1,3)
 # Gaussian stores the actual segmented/orthogonalized contractions in
 # the checkpoint. Reusing the published general contractions changes the
 # AO frame, even when both bases span the same functions.
 shells=[];offset=0
 for angular,count,atom in zip(f['Shell types'],f['Number of primitives per shell'],f['Shell to atom map']):
  if int(atom)!=1:break
  if int(angular)==-1:raise ValueError('Combined SP shells need an explicit AO mapping')
  primitives=[[float(x),float(y)] for x,y in zip(f['Primitive exponents'][offset:offset+count],f['Contraction coefficients'][offset:offset+count])]
  shells.append([abs(int(angular))]+primitives);offset+=count
 bas=shells
 ecp=gto.basis.load_ecp('cc-pvdz-pp',a.metal)
 mol=gto.M(atom=list(zip([a.metal]*len(xyz),xyz)),unit='Bohr',basis={a.metal:bas},ecp={a.metal:ecp},verbose=0,max_memory=a.memory_mb)
 c=np.array(f['Alpha MO coefficients']).reshape(-1,mol.nao).T;c=c[np.argsort(molden.order_ao_index(mol))]
 e=np.array(f['Alpha Orbital Energies'])[:c.shape[1]];nocc=int(f['Number of alpha electrons']);occ=np.zeros(len(e));occ[:nocc]=2
 metric=c.T@mol.intor_symmetric('int1e_ovlp')@c;metric_error=float(abs(metric-np.eye(len(e))).max())
 if metric_error>2e-5:raise ValueError(('AO metric',metric_error))
 val,vec=eigh(metric);c=c@((vec/np.sqrt(val))@vec.T)
 if np.unique(e[:nocc]).size<2:raise ValueError('Use original SCF orbital energies, not NoSCF markers')
xyz=mol.atom_coords();center=xyz.mean(0)
from matrix_pyscf.reference_state import retain_response_orbitals
from matrix_trinity.quantum_field_response import induced_density_diagnostics
reference_file=out/'reference-orbitals.npz';source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
if reference_file.exists():
 # Legacy amplitudes are accepted only after the explicit operator residual
 # below; coefficients are never reconstructed in a different orbital frame.
 frame=retain_response_orbitals(reference_file,source_sha256=source_hash,allow_legacy=True)
 c,e,occ,irreps=(frame[k] for k in ('coefficients','energies','occupations','irreps'))
else:
 c,e,irreps=dipole_symmetry(mol,c,e,occ)
 frame=retain_response_orbitals(reference_file,source_sha256=source_hash,
     coefficients=c,orbital_energies=e,occupations=occ,symmetry_labels=irreps)
reference_hash=frame['reference_sha256']
co=c[:,occ>0];cv=c[:,occ==0]
with mol.with_common_orig(center):dip=-np.einsum('pi,xpq,qa->xia',co,mol.intor_symmetric('int1e_r',comp=3),cv,optimize=True)
sector=(irreps[occ>0,None]^irreps[None,occ==0]);weight=np.bincount(sector.ravel(),weights=dip[0].ravel()**2);symmetry=weight.argmax()
if (weight.sum()-weight[symmetry])/weight.sum()>1e-6:raise ValueError('Incomplete dipole symmetry sector')
i,j=np.nonzero(sector==symmetry);selected=i*cv.shape[1]+j;rhs0=dip[0,i,j];n=len(selected);nv=co.shape[1]*cv.shape[1]
# Retain the complete dipole symmetry sector: no orbital-energy window.
with np.load(a.inputs/a.metal/a.basis/'geometry_fields.npz') as z:
 waves=z['wavelength_nm'];probe=z['probe_bohr'];np.testing.assert_allclose(xyz,z['metal_bohr'],atol=2e-6,rtol=0)
rot=np.array([[0,0,1],[1,0,0],[0,1,0]])
from scipy.spatial.distance import cdist
err=float(cdist((xyz-center)@rot.T+center,xyz).min(1).max())
if err>1e-6:raise ValueError(('Cyclic symmetry',err))
ops=[]
for axis in range(3):
 pos=center+np.linalg.matrix_power(rot,axis).T@(probe-center)
 with mol.with_rinv_origin(pos):g=mol.intor('int1e_iprinv',comp=3)
 ops.append(g+g.transpose(0,2,1))
mol.verbose=0;mol.max_memory=a.memory_mb;mf=dft.RKS(mol).density_fit(auxbasis='def2-universal-jkfit');mf.xc='CAM-B3LYP';mf.max_memory=a.memory_mb
mf.mo_coeff=c;mf.mo_energy=e;mf.mo_occ=occ;mf.converged=True;mf.grids.atom_grid=(99,590);mf.grids.prune=None;mf.small_rho_cutoff=0;mf.grids.build()
for omega,path in [(None,out/'df-cderi.h5'),(.33,out/'df-lr-cderi.h5')]:
 if omega is None:obj=mf.with_df
 else:
  omega=mf._numint.rsh_and_hybrid_coeff(mf.xc,mol.spin)[0]
  with mf.with_df.range_coulomb(omega) as obj:
   if path.exists():obj._cderi=str(path)
   else:obj._cderi_to_save=str(path)
  continue
 if path.exists():obj._cderi=str(path)
 else:obj._cderi_to_save=str(path)
td=tdscf.TDDFT(mf);td.singlet=True;native,diagonal=td.gen_vind();indices=np.r_[selected,nv+selected];diagonal=diagonal[indices];calls=0
operator_signature=hashlib.sha256(json.dumps(dict(reference=reference_hash,xc=mf.xc,grid=[99,590],prune=None,small_rho_cutoff=0,auxbasis=repr(mf.with_df.auxbasis),pyscf_version=__import__('pyscf').__version__,schema='native.full.response.v1'),sort_keys=True).encode()+indices.tobytes()).hexdigest()
run_signature=hashlib.sha256(json.dumps(dict(operator=operator_signature,gamma=.0037,waves=np.asarray(waves).tolist(),probe=np.asarray(probe).tolist(),schema='complex.full.fields.v1'),sort_keys=True).encode()).hexdigest()
if (out/'result.json').exists():
 completed=json.loads((out/'result.json').read_text())
 if completed.get('run_signature')==run_signature:
  if hashlib.sha256((out/'fields.npz').read_bytes()).hexdigest()!=completed['fields_sha256']:raise ValueError('Completed field bytes failed their checksum')
  print('COMPLETE_RESULT_REUSED',out,flush=True);raise SystemExit(0)
archive=None if a.operator_probe else ResponseActionArchive(out/'operator-actions',reference_sha256=reference_hash,operator_signature=operator_signature,dimension=2*n,capacity=a.archive_capacity)
if archive is not None:atexit.register(archive.close)
progress('reference and full-response operator ready',metal=a.metal,basis=a.basis,ao=mol.nao,full_configurations=nv,selected_configurations=n,metric_error=metric_error,thread_budget=runtime_threads,archived_products=0 if archive is None else len(archive.pairs))
def apply(v):
 global calls
 if a.pause_file is not None and a.pause_file.exists():
  progress('paused at saved operator boundary',products=calls);raise SystemExit(75)
 v=np.asarray(v)
 if not np.any(v):return np.zeros_like(v,dtype=complex)
 padded=np.zeros((2,2*nv));padded[0,indices]=v.real;padded[1,indices]=v.imag;t0=time.monotonic()
 y=native(padded);calls+=1;product=y[0,indices]+1j*y[1,indices]
 if archive is not None:archive.append(v,product)
 progress('native full-response product complete',products=calls,product_seconds=time.monotonic()-t0)
 return product
if a.operator_probe:
 # Change execution parallelism only. Both products use the complete native
 # operator and the same retained orbital frame, laser and damping.
 rng=np.random.default_rng(20261227);vector=rng.standard_normal(2*n)+1j*rng.standard_normal(2*n);vector/=np.linalg.norm(vector)
 expected=None
 if a.reference_product is not None:
  with np.load(a.reference_product,allow_pickle=False) as baseline:
   if str(baseline['reference_sha256'])!=reference_hash:raise ValueError('Native product reference belongs to another orbital frame')
   np.testing.assert_array_equal(vector,baseline['vector']);expected=baseline['second']
 products=[];timings=[]
 for count in dict.fromkeys((a.threads,16)):
  lib.num_threads(count);t0=time.monotonic();product=apply(vector);timings.append(dict(openmp_threads=count,blas_threads=a.blas_threads,seconds=time.monotonic()-t0));products.append(product);atomic_npz(out/f'probe-product-{count}.npz',vector=vector,product=product,reference_sha256=reference_hash);progress('thread-budget native product complete',openmp_threads=count,blas_threads=a.blas_threads,product_seconds=timings[-1]['seconds'])
 expected=products[-1] if expected is None else expected
 difference=float(max(np.linalg.norm(p-expected) for p in products)/np.linalg.norm(expected))
 if difference>1e-10:raise ValueError(('Thread-budget native-operator mismatch',difference))
 np.savez(out/'operator-probe.npz',vector=vector,first=products[0],second=products[-1],reference_sha256=reference_hash)
 (out/'operator-probe.json').write_text(json.dumps(dict(timings=timings,relative_difference=difference,threadpools=threadpool_info(),reference_sha256=reference_hash,new_scf=False,thresholds_changed=False),indent=2)+'\n')
 progress('thread-budget operator probe complete',timings=timings,relative_difference=difference);raise SystemExit(0)
alpha=[];alpha_tensors=[];fields=[];qfields=[];qqfields=[];checks=[];previous=None
with mol.with_common_orig(np.zeros(3)):
 overlap=mol.intor_symmetric('int1e_ovlp');first=mol.intor_symmetric('int1e_r',comp=3);second=mol.intor_symmetric('int1e_rr',comp=9).reshape(3,3,mol.nao,mol.nao)
ao_atom=np.array([v[0] for v in mol.ao_labels(fmt=False)])
for number,w in enumerate(waves):
 z=45.5633525316/w+1j*.0037;target=out/f'solution-{number}.npz';rhs=np.r_[rhs0,-rhs0].astype(complex)
 operator=LinearOperator((2*n,2*n),matvec=lambda v:apply(v)-z*v,dtype=complex);inverse=1/(diagonal-z);pre=LinearOperator((2*n,2*n),matvec=lambda v:inverse*v,dtype=complex)
 iterations=[]
 if target.exists():
  with np.load(target) as saved:
   if 'reference_sha256' in saved and str(saved['reference_sha256'])!=reference_hash:raise ValueError('Response checkpoint has a different orbital gauge')
   if abs(float(saved['wavelength_nm'])-float(w))>1e-10:raise ValueError('Response checkpoint has another frequency')
   solution=saved['solution']
  status=0
 else:
  initial=archive.initial_guess(rhs,-z)
  if initial is None:initial=previous
  solution,status=gmres(operator,rhs,x0=initial,M=pre,rtol=2e-10,atol=0,restart=50,maxiter=40,callback=iterations.append,callback_type='pr_norm')
 error=float(np.linalg.norm(operator@solution-rhs)/np.linalg.norm(rhs))
 if status or error>1e-9:raise ValueError(('Full response residual',status,error))
 atomic_npz(target,solution=solution,wavelength_nm=w,relative_residual=error,reference_sha256=reference_hash);previous=solution
 total=solution[:n]+solution[n:];pol=2*rhs0@total
 x=np.zeros((co.shape[1],cv.shape[1]),complex);x[i,j]=total;half=co@x@cv.T;density=half+half.T
 re=cumulative_atomic_multipoles(density.real,overlap,first,second,xyz,ao_atom,np.zeros(len(xyz)));im=cumulative_atomic_multipoles(density.imag,overlap,first,second,xyz,ao_atom,np.zeros(len(xyz)))
 q=re.charges+1j*im.charges;mu=re.dipoles_bohr+1j*im.dipoles_bohr;theta=re.quadrupoles_bohr2+1j*im.quadrupoles_bohr2
 check=induced_density_diagnostics(density,overlap,first,xyz,q,mu)
 ao_dipole=check['ao_dipole'];neutrality=max(check['charge_closure'],check['charge_operator_closure']);diperr=check['dipole_closure']
 longitudinal=float(abs(ao_dipole[0]-pol));transverse=float(abs(ao_dipole[1:]).max()/max(abs(pol),1e-30))
 if neutrality>1e-7 or diperr>1e-7 or longitudinal>1e-7:raise ValueError(('Density closure',neutrality,diperr,longitudinal))
 if transverse>1e-6:raise ValueError(('Dipole symmetry contamination',transverse))
 alpha_tensors.append(np.column_stack([np.linalg.matrix_power(rot,k)@ao_dipole for k in range(3)]))
 local=[];cd=[];cdq=[]
 for axis,g in enumerate(ops):
  rotation=np.linalg.matrix_power(rot,axis);pos=center+rotation.T@(probe-center)
  local.append(np.eye(3)[:,axis]+np.einsum('xpq,pq->x',g,density)@rotation.T)
  cd.append(np.eye(3)[:,axis]+atomic_multipole_field(pos,xyz,q,mu)@rotation.T)
  cdq.append(np.eye(3)[:,axis]+atomic_multipole_field(pos,xyz,q,mu,theta)@rotation.T)
 fields.append(np.column_stack(local));qfields.append(np.column_stack(cd));qqfields.append(np.column_stack(cdq));alpha.append(pol)
 checks.append(dict(wavelength_nm=float(w),iterations=len(iterations),relative_residual=error,neutrality=neutrality,dipole_closure=diperr,longitudinal_closure=longitudinal,transverse_relative=transverse))
 atomic_npz(out/f'field-{number}.npz',fields=fields[-1],fields_charge_dipole=qfields[-1],fields_charge_dipole_quadrupole=qqfields[-1],alpha_au=pol,wavelength_nm=w)
 progress('full-response frequency complete',wavelength_nm=float(w),alpha_au=[pol.real,pol.imag],residual=error,iterations=len(iterations))
atomic_npz(out/'fields.npz',fields=np.array(fields),fields_charge_dipole=np.array(qfields),fields_charge_dipole_quadrupole=np.array(qqfields),alpha=np.array(alpha_tensors),wavelength_nm=waves,probe_bohr=probe,metal_bohr=xyz)
record=dict(run_signature=run_signature,operator_signature=operator_signature,fields_sha256=hashlib.sha256((out/'fields.npz').read_bytes()).hexdigest(),thread_budget=runtime_threads,metal=a.metal,basis=a.basis,approximation='full',gamma_hartree=.0037,new_scf=False,orbital_gap_window_ev=None,metric_error=metric_error,cyclic_symmetry_error=err,checks=checks,alpha_514_au=[alpha[0].real,alpha[0].imag],ecp=mol._ecp[a.metal],fchk_sha256=source_hash,orbital_reference_sha256=reference_hash,seconds=time.monotonic()-start,operator_products=calls)
atomic_json_write(out/'result.json',record,allow_nan=False);progress('complete',alpha_514_au=record['alpha_514_au'])
