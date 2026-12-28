"""Checkpoint-only S2 band character and matched-representation evidence audit."""
import hashlib
import json
from pathlib import Path
import resource
import socket
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_trinity.coupled_state_analysis import coupled_product_state_diagnostics
from matrix_trinity.kinetic_bath_response import _normal
from matrix_dvr.sine_galerkin import sine_product_quadrature

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    tick=perf_counter();fit=ROOT/'complete-conditional-bath-v4'
    path=fit/'basis-weighted-q6-E4000-v1/active24-bath6.npz';z=np.load(path)
    words=z['bath_occupations'];core=z['inversion_basis'];c=z['vectors'].reshape(core.shape[1],len(words),4)
    report=coupled_product_state_diagnostics(c,words)
    rule=sine_product_quadrature([[-3.5,3.5]],[len(core)],[len(z['quadrature_points_t'])])
    phi=rule['values']@core;t=rule['points'][:,0]
    parity=core.conj().T@(((-1.)**np.arange(len(core)))[:,None]*core)
    t2=phi.conj().T@(t[:,None]**2*phi)
    ref=np.load(fit/'conditional-reference.npz');obs=np.load(fit/'observations.npz')
    w,qmap,_=_normal(ref['kinetic_cm'][2,1:27,1:27],obs['hessian_cm'][2])
    xyz=obs['origin_angstrom'];normal=np.linalg.svd(xyz-xyz.mean(axis=0))[2][-1]
    displacements=(obs['transform_angstrom'][:,1:]@qmap).reshape(len(xyz),3,26)
    mass=obs['masses_amu']
    perpendicular=np.einsum('acm,c->am',displacements,normal)
    oop=np.sum(mass[:,None]*perpendicular**2,axis=0)/np.einsum('a,acm,acm->m',mass,displacements,displacements)
    optical=json.loads((fit/'optical-bath6-basis-weighted-q6-E4000-v1/result.json').read_text())['cases'][0]
    for k,row in enumerate(report['states']):
        rho=c[:,:,k]@c[:,:,k].conj().T
        row['inversion_parity_expectation']=float(np.trace(rho@parity).real)
        row['inversion_second_moment_t2']=float(np.trace(rho@t2).real)
        row['line_cm']=optical['line_wavenumbers_cm'][k]
        fc,ht,interference,fcht=[optical['strengths'][name][k] for name in ['FC','HT','interference','FCHT']]
        row['FCHT_over_incoherent_FC_plus_HT']=float(fcht/(fc+ht))
        row['signed_interference']=interference
        ids=np.argsort(row['mean_bath_occupations'])[::-1][:4]
        row['largest_bath_occupations']=[dict(mode_1based=int(i+1),frequency_cm=float(w[i]),
            mean_occupation=row['mean_bath_occupations'][i],
            mass_weighted_out_of_plane_fraction=float(oop[i])) for i in ids]
    report.update(host=socket.getfqdn(),new_electronic_points=0,new_eigensolves=0,
        parity_scope='Inversion reflection only, not a full molecular symmetry assignment',
        bath_reference_frequencies_cm=w.tolist(),bath_reference_out_of_plane_fractions=oop.tolist(),
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()},seconds=perf_counter()-tick)
    out=fit/'interpretation-v1';out.mkdir(exist_ok=True)
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    for i,row in enumerate(report['states']):print(i,json.dumps(row),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
