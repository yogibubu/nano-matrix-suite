"""FC/HT selected-line validation including excited conditional-bath channels.

Compare a mixed coordinate/Fock source with the resident full Gaussian TI
recurrence projected through a 1D HO expansion. Both use the same declared
ESALC tangent optical embedding and saved coupled nuclear eigenstates.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from matrix_smith import build_vibronic_esalc_chart,build_gic_b_matrix
from matrix_dvr.sine_galerkin import sine_product_quadrature
from matrix_trinity.kinetic_bath_response import _normal
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.gaussian_coordinate_source import (
    gaussian_mixed_coordinate_source,gaussian_vacuum_operator_coefficients)

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def strengths(fc,ht):
    return dict(FC=np.sum(abs(fc)**2,axis=-1),HT=np.sum(abs(ht)**2,axis=-1),
        interference=2*np.sum((fc.conj()*ht).real,axis=-1),FCHT=np.sum(abs(fc+ht)**2,axis=-1))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bath-total',type=int,choices=(2,3,4,5,6),default=3)
    parser.add_argument('--warm-checkpoint',action='store_true',help='Use separately preserved checkpoint-preconditioned eigenstates')
    parser.add_argument('--input-directory',help='Existing named basis-control directory below the fitted field')
    parser.add_argument('--maximum-HO-degree',type=int,choices=(64,96),default=96)
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    start=perf_counter();fit=ROOT/'complete-conditional-bath-v4'
    directory=args.input_directory or ('variational-warm-v1' if args.warm_checkpoint else 'variational-v1')
    if Path(directory).name!=directory:raise ValueError('Named checkpoint directory required')
    paths=sorted((fit/directory).glob(f'active*-bath{args.bath_total}.npz'))
    if not paths:raise ValueError('Completed saved nuclear states required')
    output=(f'optical-bath{args.bath_total}-{directory}' if args.input_directory else
        f'optical-bath{args.bath_total}-warm-v1' if args.warm_checkpoint else f'optical-bath{args.bath_total}-v1')
    out=fit/output;out.mkdir(exist_ok=True)
    if (out/'result.json').exists():return
    first=np.load(paths[0]);words=first['bath_occupations'];nb=len(words)
    chart=np.load(fit/'observations.npz');refs=np.load(fit/'conditional-reference.npz')
    w,q,p=_normal(refs['kinetic_cm'][2,1:27,1:27],chart['hessian_cm'][2])
    coordinate_map=np.zeros((27,27));coordinate_map[0,0]=.6;coordinate_map[1:,1:]=q
    definition=build_vibronic_esalc_chart(ROOT/'planar-chart.xyzin')
    B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=chart['origin_angstrom']).rows)
    old=ROOT/'anharmonic-optical-transfer-v1'
    embedding=np.load(old/'embedding.npz')['esalc_from_reference_q']
    saved=np.load(old/'absorption-model.npz')
    auxiliary=B@chart['transform_angstrom']@coordinate_map
    transport=np.linalg.solve(auxiliary,embedding)
    omega=np.r_[saved['wf'][0],w]
    mode_map=(transport@(np.sqrt(saved['wf'])[:,None]*saved['J']))/np.sqrt(omega)[:,None]
    model=HarmonicVibronicModel(saved['wi'],omega,mode_map,transport@saved['shift'],
        float(saved['gap']),saved['mu'],saved['gradient'])
    source=gaussian_mixed_coordinate_source(model,np.array([0]),np.arange(1,27),words)
    primitive_count=len(first['inversion_basis']);quadrature_count=len(first['quadrature_points_t'])
    bounds=np.asarray(first.get('inversion_bounds',[-3.5,3.5]),float)
    rule=sine_product_quadrature([bounds],[primitive_count],[quadrature_count]);t=rule['points'][:,0]
    mixed=source.evaluate((t/.6)[:,None])
    for key in mixed:mixed[key]/=np.sqrt(.6)
    maximum=args.maximum_HO_degree
    fullwords=np.column_stack([np.repeat(np.arange(maximum+1),nb),np.tile(words,(maximum+1,1))])
    coefficients=gaussian_vacuum_operator_coefficients(model,np.arange(27),fullwords,
        maximum_integrals=4000000)
    phi=np.empty((maximum+1,len(t)));x=t/.6
    phi[0]=np.pi**(-.25)*np.exp(-x*x/2)/np.sqrt(.6);phi[1]=np.sqrt(2)*x*phi[0]
    for n in range(2,len(phi)):phi[n]=np.sqrt(2/n)*x*phi[n-1]-np.sqrt((n-1)/n)*phi[n-2]
    report=dict(host=socket.getfqdn(),bath_total_quanta=args.bath_total,bath_words=nb,
        complete_spectrum_claimed=False,new_electronic_points=0,new_nuclear_eigensolves=0,
        embedding='fixed planar ESALC tangent, full harmonic S0 Gaussian, all retained bath Fock words',
        limitations=['Optical tangent transport is not a nonlinear all-coordinate wavefunction map',
            'Four selected accepting states do not establish full-spectrum strength closure'],
        source=source.diagnostics,cases=[],source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    for path in paths:
        z=np.load(path);core=z['inversion_basis'];active=core.shape[1]
        if not np.array_equal(z['bath_occupations'],words):raise ValueError('Mismatched bath ordering')
        inv=rule['values']@core;weighted=inv.T*np.sqrt(rule['weights'])[None,:]
        vectors=z['vectors']
        projections={key:(weighted@mixed[key].reshape(len(t),-1)).reshape(active,nb,3) for key in mixed}
        direct={key:vectors.conj().T@value.reshape(active*nb,3) for key,value in projections.items()}
        reference=[];direct_strength=strengths(direct['FC'],direct['HT'])
        scale=max(float(direct_strength['FCHT'].sum()),np.finfo(float).tiny)
        for cap in (value for value in (32,64,96) if value<=maximum):
            overlap=phi[:cap+1]@(np.sqrt(rule['weights'])[:,None]*inv)
            amplitudes={}
            for key in ('FC','HT'):
                bank=coefficients[key].reshape(maximum+1,nb,3)[:cap+1]
                projected=np.einsum('na,nbk->abk',overlap.conj(),bank)
                amplitudes[key]=vectors.conj().T@projected.reshape(active*nb,3)
            result=strengths(amplitudes['FC'],amplitudes['HT'])
            errors={key:float(max(abs(result[key]-direct_strength[key]))/scale) for key in result}
            reference.append(dict(HO_cap=cap,component_strength_errors_over_retained_FCHT=errors))
        norm=float(np.sum(abs(projections['FC']+projections['HT'])**2))
        row=dict(checkpoint=path.name,energies_cm=z['energies_cm'].tolist(),
            line_wavenumbers_cm=(float(saved['gap'])+z['energies_cm']-.5*sum(saved['wi'])).tolist(),
            strengths={k:v.tolist() for k,v in direct_strength.items()},reference=reference,
            finite_source_projection_strength=norm,
            retained_four_line_strength=float(direct_strength['FCHT'].sum()),
            passed=max(reference[-1]['component_strength_errors_over_retained_FCHT'].values())<1e-6)
        report['cases'].append(row)
        np.savez_compressed(out/(path.stem+'-moments.npz'),**direct)
    report['seconds']=perf_counter()-start
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
