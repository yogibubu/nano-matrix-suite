#!/usr/bin/env python3
"""Oracle verification and timing of the mode-extension algorithm before release."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np
from scipy.special import roots_hermite
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
from matrix_trinity.native_pes_extension import build_native_mode_extension,native_core_quadrature_coordinates


def direct_matrix(basis,frequencies,potential,counts):
    axes=[];functions=[]
    for mode,count in enumerate(counts):
        axis,weights=roots_hermite(count);axes.append(axis)
        p=np.empty((int(basis[:,mode].max())+1,count));p[0]=np.pi**(-.25)
        if len(p)>1:p[1]=np.sqrt(2)*axis*p[0]
        for n in range(2,len(p)):p[n]=np.sqrt(2/n)*axis*p[n-1]-np.sqrt((n-1)/n)*p[n-2]
        functions.append(p*np.sqrt(weights))
    matrix=np.diag((basis+.5)@frequencies);started=time.monotonic()
    for start in range(0,int(np.prod(counts)),128):
        flat=np.arange(start,min(start+128,int(np.prod(counts))))
        indices=np.array(np.unravel_index(flat,tuple(counts))).T
        q=np.column_stack([axis[indices[:,i]] for i,axis in enumerate(axes)])
        projection=np.ones((len(flat),len(basis)))
        for i,f in enumerate(functions):projection*=f[basis[:,i][None,:],indices[:,i,None]]
        residual=potential(q)-.5*np.sum(frequencies*q*q,axis=1)
        matrix+=projection.T@(residual[:,None]*projection)
    return matrix,time.monotonic()-started


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    import pytest
    test=ROOT/'verification/test_native_pes_extension.py'
    if not test.exists():test=ROOT/'tests/test_native_pes_extension.py'
    queue_test=test.with_name('test_native_mode_queue.py')
    code=pytest.main(['-q',str(test),str(queue_test)])
    if code:raise RuntimeError('Unit contracts failed')
    field_root=a.source_campaign/'zaff4-final-refinement1'
    manifest=json.loads((field_root/'paper-models/manifest.json').read_text())
    row=next(row for row in manifest['states'] if row['state']=='S0')
    path=Path(row['field']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=row['field_sha256']:raise ValueError('Frozen field identity mismatch')
    field=load_native_pic_field(path)
    with np.load(field_root/'final/S0/one-dimensional/frame.npz') as data:
        reference=data['reference_angstrom'];dx=data['displacements_angstrom'][[19,7]];w=data['frequencies_cm'][[19,7]]
    origin=field.energy(reference)
    def molecular(q):return (field.energies(reference+np.einsum('pm,mac->pac',q,dx))-origin)*CM_PER_HARTREE
    def parent_potential(q):return molecular(np.column_stack([q[:,0],np.zeros(len(q))]))
    parent=build_native_modal_hamiltonian(w[:1],parent_potential,potential_identifier=digest,
        maximum_total_quanta=4,maximum_harmonic_energy_cm=50000.,quadrature_points=12)
    _,native=build_native_mode_extension(parent,float(w[1]),molecular,
        core_potential_cm=parent_potential(native_core_quadrature_coordinates(parent)),
        maximum_extra_quanta=2,extra_quadrature_points=12,maximum_harmonic_energy_cm=50000.,
        potential_identifier=digest,extra_coordinate_identifier='S0 modes20/8 verification')
    full,_=direct_matrix(native.basis,native.frequencies_cm,molecular,[12,12])
    molecular_error=float(np.max(abs(full-native.matrix_cm.toarray())))
    if molecular_error>1e-7:raise ArithmeticError('Molecular direct/collapsed matrices disagree')
    frequencies=np.array([600.,900.,1400.,819.])
    def synthetic(q):return .5*(q*q)@frequencies+3*np.sum(q**4,axis=1)+12*q[:,0]**2*q[:,-1]**2+7*np.sin(q[:,1])*np.sin(q[:,-1])
    def synthetic_core(q):return synthetic(np.column_stack([q,np.zeros(len(q))]))
    parent=build_native_modal_hamiltonian(frequencies[:3],synthetic_core,potential_identifier='timing',
        maximum_total_quanta=8,maximum_harmonic_energy_cm=50000.,quadrature_points=16)
    core_values=synthetic_core(native_core_quadrature_coordinates(parent));timings=[];errors=[]
    for repeat in range(3):
        start=time.monotonic()
        _,native=build_native_mode_extension(parent,float(frequencies[-1]),synthetic,
            core_potential_cm=core_values,maximum_extra_quanta=2,extra_quadrature_points=8,
            maximum_harmonic_energy_cm=50000.,potential_identifier='timing',extra_coordinate_identifier='fourth coordinate')
        optimized=time.monotonic()-start
        full,direct=direct_matrix(native.basis,frequencies,synthetic,[16,16,16,8])
        error=float(np.max(abs(full-native.matrix_cm.toarray())))
        if error>1e-7:raise ArithmeticError('Timing matrices disagree')
        timings.append(dict(optimized_seconds=optimized,direct_seconds=direct));errors.append(error)
    source_names=['packages/matrix-trinity/src/matrix_trinity/native_pes_extension.py',
        'benchmarks/sati_4pyrone_composite/run_native_mode_increment.py',
        'benchmarks/sati_4pyrone_composite/run_native_all_mode_queue.py']
    report=dict(passed=True,execution_host=socket.gethostname(),memory_gib=128,threads=4,
        unit_contracts=9,molecular_field_sha256=digest,molecular_matrix_max_error_cm=molecular_error,
        synthetic_matrix_max_error_cm=max(errors),timings=timings,
        timing_speedup=float(np.median([r['direct_seconds'] for r in timings])/np.median([r['optimized_seconds'] for r in timings])),
        timing_scope='small 4D algorithm benchmark including inexpensive synthetic PES; not molecular rate throughput',
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_names})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
