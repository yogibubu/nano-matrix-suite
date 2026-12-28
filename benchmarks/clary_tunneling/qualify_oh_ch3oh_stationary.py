"""Finite source and stationary-point qualification for OH + methanol.

Run numerical work only on the explicitly verified Oracle/Mac Studio host.
Published geometries are starting points, never stationary reference results.
The external energy-only source and its array-bound repairs are frozen inputs.
"""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import socket
import time
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize, root

EH_KCAL = 627.5094740631
BOHR_A = 0.529177210903
MASS = np.array([12.,15.99491461957,*([1.00782503223]*4),15.99491461957,1.00782503223])


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


class Surface:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.lib = ctypes.CDLL(str(self.path))
        self.fn = self.lib.matrix_ch5o2_energy
        self.fn.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64,shape=(8,3),flags='F_CONTIGUOUS'),ctypes.POINTER(ctypes.c_double)]
        self.calls = 0

    def __call__(self, xyz):
        x = np.asfortranarray(xyz, dtype=np.float64)
        if x.shape != (8,3) or not np.all(np.isfinite(x)):
            raise ValueError('eight finite Cartesian positions in Angstrom required')
        e = ctypes.c_double()
        self.fn(x,ctypes.byref(e))
        self.calls += 1
        if not np.isfinite(e.value):
            raise FloatingPointError('nonfinite source PES energy')
        return e.value


def grad(f, x, h=2.e-5):
    eye=np.eye(len(x))*h
    return np.array([(f(x+d)-f(x-d))/(2*h) for d in eye])


def hess(f, x, h=2.e-4):
    eye=np.eye(len(x))*h; n=len(x); H=np.empty((n,n)); e=f(x)
    for i,a in enumerate(eye):
        H[i,i]=(f(x+a)-2*e+f(x-a))/h**2
        for j in range(i):
            b=eye[j]
            H[i,j]=H[j,i]=(f(x+a+b)-f(x+a-b)-f(x-a+b)+f(x-a-b))/(4*h*h)
    return H


def transverse_basis(x, masses):
    center=np.average(x,axis=0,weights=masses)
    rigid=np.zeros((x.size,6))
    for j, axis in enumerate(np.eye(3)):
        rigid[:,j]=np.tile(axis,len(x))
        rigid[:,j+3]=np.cross(axis,x-center).ravel()
    return null_space(rigid.T)


def source_checks(pes, optimized, seeds, out):
    x=np.array(seeds['RC']['xyz_A']); baseline=pes(x)
    axis=np.array([.3,.5,.7]);axis/=np.linalg.norm(axis); a=.713
    K=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    R=np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K)
    changes={'repeat':abs(pes(x)-baseline),'translation':abs(pes(x+[1.7,-2.3,.4])-baseline),
             'rotation':abs(pes(x@R.T)-baseline),
             'methyl_permutation':abs(pes(x[[0,1,3,4,2,5,6,7]])-baseline),
             'compiler_O0_O2':abs(optimized(x)-baseline)}
    passed=max(changes.values()) < 1.e-9
    result=dict(compute_host=socket.getfqdn(),deviations_hartree=changes,tolerance_hartree=1.e-9,
                passed=passed,energy_hartree=baseline,
                source_scope='energy only; all numerical derivatives use this identical scalar potential')
    save(out/'source_checks.json',result)
    if not passed:raise ValueError('source scalar checks failed: '+str(changes))
    return result


def refine_index_one(f, q, out, name):
    # Reuse LINK's existing trust-restricted P-RFO mathematics.
    from saddle_rfo import restricted_partitioned_rfo_step
    history=[]; q=q.copy(); previous=None
    for iteration in range(100):
        gradient=grad(f,q); w,v=np.linalg.eigh(hess(f,q))
        mode=0 if previous is None else int(np.argmax(abs(v.T@previous)))
        previous=v[:,mode].copy()
        others=[i for i in range(len(w)) if i!=mode]
        history.append(dict(iteration=iteration,energy_hartree=f(q),gradient_max=float(max(abs(gradient))),
                            negative_eigenvalues=int(sum(w < -1.e-6))))
        if max(abs(gradient))<2.e-8 and min(w[others])>0.:break
        # Escape an exactly stationary higher-index structure in its descending
        # partition; no symmetry constraint is imposed by this acquisition.
        negative=[i for i in others if w[i]<-1.e-6]
        if negative and np.linalg.norm(gradient)<1.e-5:
            direction=v[:,negative[0]].copy()
            direction*=np.sign(direction[np.argmax(abs(direction))])
            q=q+.05*direction
            continue
        step=restricted_partitioned_rfo_step(w,v.T@gradient,mode,
            maximum_step_norm=.08,absolute_floor=1.e-5,maximum_condition=1.e8)
        q=q+v@step.step
    save(out/(name+'_LINK_PRFO.json'),dict(owner='matrix_link.saddle_rfo.restricted_partitioned_rfo_step',
        maximum_iterations=100,maximum_step_norm_A=.08,history=history,
        physical_Hessian_unmodified=True))
    return q


def stationary(pes, name, xyz, expected_index, out, *, seed_reference="Gao et al 2018, DOI 10.1021/jacs.7b12773, SI S17-S19"):
    destination=out/(name+'.json')
    if destination.exists():
        old=json.loads(destination.read_text())
        if old.get('qualified') and old['library_sha256']==hashlib.sha256(pes.path.read_bytes()).hexdigest():
            return old
    x=np.array(xyz); basis=transverse_basis(x,MASS)
    f=lambda q:pes(x+(basis@q).reshape(8,3))
    q0=np.zeros(18)
    checkpoint=out/(name+'_checkpoint.json')
    if checkpoint.exists():
        old=json.loads(checkpoint.read_text())
        if old['reference_xyz_A']==x.tolist():q0=np.array(old['q'])
    calls=0;started=time.time();best=[float('inf'),q0.copy()]
    def g(q):
        nonlocal calls
        value=grad(f,q);calls+=1
        norm=float(np.linalg.norm(value))
        if norm<best[0]:
            best[:]=[norm,q.copy()]
            save(checkpoint,dict(reference_xyz_A=x.tolist(),q=q.tolist(),gradient_norm=norm))
        return value
    if expected_index==0:
        sol=minimize(f,q0,jac=g,method='BFGS',options={'gtol':2.e-8,'maxiter':250})
    else:
        sol=root(g,q0,jac=lambda q:hess(f,q),method='hybr',options={'xtol':2.e-8,'maxfev':240})
    q=best[1] if best[0]<np.linalg.norm(grad(f,sol.x)) else sol.x
    if expected_index==1:
        w=np.linalg.eigvalsh(hess(f,q))
        if sum(w < -1.e-6)!=1 or max(abs(grad(f,q)))>2.e-8:
            q=refine_index_one(f,q,out,name)
            sol=root(g,q,jac=lambda z:hess(f,z),method='hybr',options={'xtol':2.e-8,'maxfev':120})
            q=sol.x
    geometry=x+(basis@q).reshape(8,3)
    # Full Cartesian gradient checks stationarity outside the frozen rigid complement too.
    gf=grad(lambda p:pes(p.reshape(8,3)),geometry.ravel())
    H=hess(lambda p:pes(p.reshape(8,3)),geometry.ravel())
    mw=H/np.sqrt(np.outer(np.repeat(MASS,3),np.repeat(MASS,3)))
    # Remove translations/rotations in mass-weighted coordinates for frequencies.
    rigid=np.zeros((24,6));center=np.average(geometry,axis=0,weights=MASS)
    for j,axis in enumerate(np.eye(3)):
        rigid[:,j]=(np.sqrt(MASS)[:,None]*axis).ravel()
        rigid[:,j+3]=(np.sqrt(MASS)[:,None]*np.cross(axis,geometry-center)).ravel()
    vib=null_space(rigid.T);ev=np.linalg.eigvalsh(vib.T@mw@vib)*BOHR_A**2
    freq=np.sign(ev)*np.sqrt(abs(ev))*5140.4871437158
    index=int(np.sum(freq < -10.))
    gsmall=grad(lambda p:pes(p.reshape(8,3)),geometry.ravel(),1.e-5)
    qualified=bool(max(abs(gf))<2.e-6 and index==expected_index and max(abs(gsmall-gf))<2.e-7)
    result=dict(label=name,compute_host=socket.getfqdn(),xyz_A=geometry.tolist(),
        energy_hartree=pes(geometry),signed_frequencies_cm=freq.tolist(),
        maximum_gradient_hartree_per_A=float(max(abs(gf))),
        gradient_half_step_change_hartree_per_A=float(max(abs(gsmall-gf))),
        imaginary_modes=index,expected_imaginary_modes=expected_index,
        optimizer_success=bool(sol.success),optimizer_message=str(sol.message),
        qualified=qualified,elapsed_s=time.time()-started,energy_calls=pes.calls,
        library_sha256=hashlib.sha256(pes.path.read_bytes()).hexdigest(),
        method='stationary root or BFGS in rigid-projected Cartesian displacement basis; mass-weighted projected Hessian',
        original_seed_reference=seed_reference)
    save(destination,result)
    np.savez_compressed(out/(name+'_hessian.npz'),xyz_A=geometry,hessian_hartree_per_A2=H,gradient_hartree_per_A=gf)
    print(name,qualified,'index',index,'E',result['energy_hartree'],'maxgrad',result['maximum_gradient_hartree_per_A'],flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--phase',choices=['source','stationary'],default='source');a=p.parse_args()
    host=socket.getfqdn()
    if host!='oracle.sns.it':raise RuntimeError('this acquisition plan is authorized on verified oracle.sns.it only')
    if os.environ.get('OPENBLAS_NUM_THREADS')!='1':raise RuntimeError('set OPENBLAS_NUM_THREADS=1')
    out=a.job/'output';out.mkdir(exist_ok=True)
    inputs=json.loads((a.job/'sources/stationary_seeds.json').read_text());seeds=inputs['seeds']
    pes=Surface(a.job/'runtime/checked.so');fast=Surface(a.job/'runtime/optimized.so')
    source_checks(pes,fast,seeds,out)
    if a.phase=='stationary':
        results={}
        for name,packet in seeds.items():
            if name=='reactants':continue
            results[name]=stationary(fast,name,packet['xyz_A'],0 if name=='RC' else 1,out)
        save(out/'stationary_summary.json',dict(compute_host=host,results=results,
            all_seeds_stationary=all(r['qualified'] for r in results.values()),
            rates_computed=False,reactant_asymptote_qualified=False,
            source_identity=json.loads((a.job/'sources/source_identity.json').read_text())))


if __name__=='__main__':main()
