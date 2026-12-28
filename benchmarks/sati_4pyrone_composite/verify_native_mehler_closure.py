#!/usr/bin/env python3
"""Qualify the exact Mehler fallback on an acquired four-mode initial state."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian,SparseSpectatorObservable
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states,gaussian_number_moment


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controls-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    import pytest
    tests=ROOT/'verification' if (ROOT/'verification/test_gaussian_moment_gram.py').exists() else ROOT/'tests'
    names=['test_gaussian_moment_gram.py','test_native_energy_plan.py','test_native_pes_extension.py','test_native_mode_queue.py']
    if pytest.main(['-q',*[str(tests/name) for name in names]]):raise RuntimeError('Numerical contracts failed')
    directory=a.controls_root/'controls/S0-E50000'
    with np.load(directory/'basis.npz') as d:
        final=SparseVibrationalHamiltonian(d['basis'],d['frequencies_cm'],load_npz(directory/'matrix.npz'),json.loads((directory/'hamiltonian.json').read_text()))
    initial_path=a.controls_root/'mode-convergence-fast/T1-mode22/initial-cap4.npz'
    with np.load(initial_path) as d:
        initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
    s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
    gap=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,
        gap,np.zeros(3),np.zeros((3,27)))
    initial=embed_variational_states(initial,t.harmonic_frequencies_cm,np.array([9,18,22,21]))
    provider=SparseSpectatorObservable(model,initial,final,np.array([19,21,22]),[46.6/CM_PER_HARTREE,0,0],
        gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),matrix_zero_tolerance=1e-5,workers=4,
        maximum_harmonic_pairs=25000000,maximum_grid_entries=512000000,maximum_moment_grid_entries=8000000)
    def moment(budget):
        return gaussian_number_moment(provider.kernel.matrix,provider.kernel.linear,np.log(provider.kernel.ground),
            initial,maximum_grid_entries=budget)
    start=time.monotonic();sparse=moment(8000000);sparse_seconds=time.monotonic()-start
    entries=sparse['cartesian_bounding_box_entries']
    if sparse.get('moment_algorithm')!='exact lowering-closure Gaussian Gram':
        raise ValueError('Qualification must exercise the large-grid fallback')
    if entries>100000000:raise MemoryError('Dense qualification reference exceeds its explicit 100M-entry guard')
    start=time.monotonic();dense=moment(max(entries,8000000));dense_seconds=time.monotonic()-start
    relative=abs(sparse['moment']-dense['moment'])/dense['moment']
    if relative>1e-10:raise ArithmeticError('Lowering closure changes the exact Gaussian moment')
    provider.close()
    parent_path=a.controls_root/'verification/compiled-native-energy.json'
    parent=json.loads(parent_path.read_text())
    for name in ['packages/matrix-architect/src/matrix_architect/native_energy_plan.py',
                 'benchmarks/sati_4pyrone_composite/run_native_mode_increment.py']:
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=parent['source_sha256'][name]:
            raise ValueError('Previously qualified compiled acquisition code changed')
    sources=['packages/matrix-architect/src/matrix_architect/native_energy_plan.py',
        'packages/matrix-trinity/src/matrix_trinity/gaussian_moment_gram.py',
        'packages/matrix-trinity/src/matrix_trinity/vibronic_variational.py',
        'packages/matrix-trinity/src/matrix_trinity/native_pes_extension.py',
        'benchmarks/sati_4pyrone_composite/run_native_mode_increment.py',
        'benchmarks/sati_4pyrone_composite/run_native_all_mode_queue.py']
    report=dict(passed=True,unit_contracts=19,execution_host=socket.gethostname(),memory_gib=128,
        sparse_moment=sparse,dense_moment=dense,relative_difference=relative,
        sparse_seconds=sparse_seconds,dense_seconds=dense_seconds,
        speedup=dense_seconds/sparse_seconds,initial_state_sha256=hashlib.sha256(initial_path.read_bytes()).hexdigest(),
        compiled_energy_verification_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,default=lambda x:x.tolist())+'\n')
    print(json.dumps(report,indent=2,default=lambda x:x.tolist()),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
