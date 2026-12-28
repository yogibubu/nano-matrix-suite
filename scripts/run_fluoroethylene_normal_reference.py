"""PDVCI polynomial reference in source curvilinear normal coordinates.

This is the saved control operator, not the completed physical reference.
The unchanged nonpolynomial source residual must still be integrated.
Projection, eigensolution and symmetry reuse the existing PDVCI owners.
"""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path
import numpy as np
from full_metric_benchmark_common import require_compute_host, product_configurations
from matrix_trinity.native_pes_hamiltonian import harmonic_oscillator_quadrature
from matrix_pdvci.block_polynomial import project_saved_product_integrals
from matrix_pdvci import ProductSymmetry, DressedSelectionSettings, solve_dressed_selected_vci
from validate_coupled_adaptive_fluoroethylene import FiniteOperator


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--total',type=int,required=True,choices=(3,4,5,6))
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--roots',type=int,default=16)
    a=p.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();levels=a.total+1
    rows=product_configurations([levels]*12,a.total)
    source=np.load(a.control);powers=source['powers'];coef=source['coefficients']
    identity=dict(control_sha256=hashlib.sha256(a.control.read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        total=a.total,quadrature=24,levels=levels,roots=a.roots,
        physical_residual_included=False,source_DMS_exact=True)
    ip=a.output/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('preserve different checkpoint')
    ip.write_text(json.dumps(identity,indent=2)+'\n')
    x,f,d=harmonic_oscillator_quadrature(24,levels)
    local={};indices=np.arange(levels);m,n=np.meshgrid(indices,indices,indexing='ij')
    for degree in range(7):
        for bra,ket in ((0,0),(1,0),(0,1),(1,1)):
            v=(d if bra else f).T@(x[:,None]**degree*(d if ket else f))
            v[((m+n+degree+bra+ket)%2!=0)|(abs(m-n)>degree+bra+ket)]=0
            if degree==bra==ket==0:v=np.eye(levels)
            local[degree,bra,ket]=v
    dimensions=[levels]*12
    def factors(power,bra=None,ket=None):
        return tuple((i,local[int(degree),int(i==bra),int(i==ket)])
            for i,degree in enumerate(power) if degree or i==bra or i==ket)
    def project(name,coefficients,terms):
        path=a.output/(name+'.npy')
        if path.exists():print('RESUMED',name,flush=True);return np.load(path)
        print('PROJECT',name,'terms',len(terms),'basis',len(rows),flush=True)
        t=time.monotonic()
        out=project_saved_product_integrals(rows,coefficients,terms,dimensions,
            workers=a.workers,maximum_workspace_bytes=96*1024**3)
        with path.with_suffix('.tmp').open('wb') as stream:np.save(stream,out)
        path.with_suffix('.tmp').replace(path)
        print('PROJECTED',name,'seconds',time.monotonic()-t,flush=True)
        return out
    hp=a.output/'hamiltonian.npy'
    if hp.exists():h=np.load(hp)
    else:
        cs=[];fs=[]
        def add(coefficient,power,bra=None,ket=None):
            if coefficient!=0:cs.append(coefficient);fs.append(factors(power,bra,ket))
        for power,c in zip(source['potential_powers'],source['potential_coefficients']):add(float(c),power)
        for power,c in zip(powers,coef[:,-1]):add(float(c),power)
        for col,(i,j) in enumerate(zip(source['metric_upper_i'],source['metric_upper_j'])):
            if j>=12:continue
            for power,c in zip(powers,coef[:,col]):
                add(.5*float(c),power,int(i),int(j))
                if i!=j:add(.5*float(c),power,int(j),int(i))
        h=project('hamiltonian',cs,fs)
    hermitian=float(np.max(abs(h-h.T)))
    if hermitian>1e-8:raise ValueError(f'non-Hermitian control {hermitian}')
    parity=[1,-1,-1,1,-1,1,1,1,1,1,1,1]
    tables=tuple(tuple((s**n,) for n in range(levels)) for s in parity)
    symmetry=ProductSymmetry(tables)
    states=tuple(map(tuple,rows.tolist()));op=FiniteOperator(h,states,tuple(object() for _ in range(12)))
    cp=a.output/'states.pkl'
    if cp.exists():result=pickle.loads(cp.read_bytes())
    else:
        result=solve_dressed_selected_vci(op,states,states,
            settings=DressedSelectionSettings(roots=a.roots,workers=4),symmetry=symmetry)
        cp.write_bytes(pickle.dumps(result,protocol=pickle.HIGHEST_PROTOCOL))
    u=result.approximate_wavefunctions;e=result.energies_cm
    origins=e-e[0];res=np.linalg.norm(h@u-u*e,axis=0)
    print('CONTROL_ORIGINS',origins.tolist(),'residual',float(max(res)),flush=True)
    dip=[]
    for axis in range(3):
        cs=[];fs=[]
        for power,c in zip(source['dipole_powers'],source['dipole_coefficients'][:,axis]):
            if c!=0:cs.append(float(c));fs.append(factors(power))
        dip.append(project('dipole_'+str(axis),cs,fs))
    moments=np.array([u.conj().T@mat@u for mat in dip])
    strength=np.sum(abs(moments[:,0,:])**2,axis=0)
    report=dict(host=host,identity=identity,method='PDVCI complete-P polynomial control',
        candidates=len(rows),origins_cm=origins.tolist(),vibrational_strengths_D2=strength.tolist(),
        finite_candidate_residual_cm=res.tolist(),hermiticity_cm=hermitian,
        source_nonpolynomial_residual_included=False,molecular_intensity_accepted=False,
        seconds=time.monotonic()-started)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez(a.output/'projected_states.npz',configurations=rows,energies=e,vectors=u,moments=moments)
    print('CONTROL_STRENGTHS',strength.tolist(),flush=True)

if __name__=='__main__':main()
