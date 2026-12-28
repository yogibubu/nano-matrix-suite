#!/usr/bin/env python3
"""Paired FGR control of two quadratures of one unchanged native potential."""
import argparse
import hashlib
import json
import os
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
from composite_frequency_fgr_proxy import RESULTS,S0_FCHK,T1_FCHK,aligned_model_inputs
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_trinity.vibronic_sparse import SparseSpectatorObservable,SparseVibrationalHamiltonian
from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coarse',type=Path,required=True)
    p.add_argument('--fine',type=Path,required=True)
    p.add_argument('--coarse-spectrum',type=Path,required=True)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--wait-pid',type=int)
    p.add_argument('--samples-per-replica',type=int,default=512)
    p.add_argument('--seed',type=int,default=20381024)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    if a.wait_pid is not None:
        while not (a.fine/'result.json').exists():
            try:os.kill(a.wait_pid,0)
            except ProcessLookupError:raise RuntimeError('Fine-quadrature job ended without its result')
            time.sleep(20)
    a.output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    hs=[];infos=[]
    for directory in (a.coarse,a.fine):
        info=json.loads((directory/'S0-hamiltonian.json').read_text());infos.append(info)
        with np.load(directory/'S0-basis.npz',allow_pickle=False) as data:
            hs.append(SparseVibrationalHamiltonian(data['basis'],data['frequencies_cm'],load_npz(directory/'S0-matrix.npz'),info))
    controls=('potential_identifier','maximum_total_quanta','maximum_harmonic_energy_cm')
    if (any(infos[0][key]!=infos[1][key] for key in controls)
            or infos[0]['quadrature_points_per_axis']>=infos[1]['quadrature_points_per_axis']
            or not np.array_equal(hs[0].frequencies_cm,hs[1].frequencies_cm)
            or set(map(tuple,hs[0].basis))!=set(map(tuple,hs[1].basis))):
        raise ValueError('Quadrature comparison requires the same potential and HO occupation set')
    with np.load(a.coarse/'T1-initial.npz',allow_pickle=False) as data:
        initial=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],data['frequencies_cm'],
                                       json.loads(str(data['diagnostics_json'])))
    s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
    gap=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    if not np.array_equal(initial.frequencies_cm,t.harmonic_frequencies_cm[[9,18,22]]):
        raise ValueError('Initial active modes differ')
    if not np.array_equal(hs[0].frequencies_cm,s.harmonic_frequencies_cm[[19,21,22]]):
        raise ValueError('Final active modes differ')
    initial=embed_variational_states(initial,t.harmonic_frequencies_cm,np.array([9,18,22]))
    model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,
        np.sqrt(t.harmonic_frequencies_cm)*k,gap,np.zeros(3),np.zeros((3,27)))
    pilot=json.loads(a.pilot.read_text())
    if a.seed==pilot['importance']['diagnostics']['seed']:raise ValueError('Independent seed required')
    means=np.maximum(pilot['importance']['estimates']['expanded']['weighted_occupation_means'],.02)
    defensive=np.maximum(pilot['importance']['diagnostics']['defensive_means'],means)
    providers=[]
    try:
        for label,h,directory in zip(('coarse','fine'),hs,(a.coarse_spectrum,a.fine/'prepared-spectrum')):
            providers.append(SparseSpectatorObservable(model,initial,h,np.array([19,21,22]),[46.6/CM_PER_HARTREE,0,0],
                gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),matrix_zero_tolerance=1e-5,workers=4,
                maximum_harmonic_pairs=25000000,maximum_grid_entries=512000000,maximum_moment_grid_entries=8000000,
                cache_gaussian_components=True,prepared_spectrum=load_gaussian_spectrum(directory),
                persistent_cache_path=a.output/(label+'-observables.sqlite')))
        if providers[0].persistent_model_key != pilot['diagnostics'][1]['persistent_model_key']:
            raise ValueError('Training native model differs from the coarse control')
        sampled=sample_integer_occupation_paired_difference(providers[0].frequencies_cm,np.zeros((24,24)),
            reference_observable=providers[0].anharmonic,expanded_observable=providers[1].anharmonic,
            proposal_means=means,defensive_means=defensive,defensive_fraction=.3,max_total_quanta=45,
            energy_max_cm=50000.,samples_per_replica=a.samples_per_replica,replicas=8,batch_size=8,seed=a.seed)
        rates={}
        for label,key in [('coarse','reference'),('fine','expanded')]:
            e=sampled['estimates'][key]
            rates[label]=dict(rate_s_1=e['mean']*GOLDEN_RULE_FACTOR,
                sampling_standard_error_s_1=max(e['standard_error'],e['iid_standard_error'])*GOLDEN_RULE_FACTOR)
        delta=sampled['difference']
        lookup={tuple(row):i for i,row in enumerate(hs[1].basis)}
        ix=np.array([lookup[tuple(row)] for row in hs[0].basis])
        difference=hs[1].matrix_cm[ix][:,ix]-hs[0].matrix_cm
        report=dict(schema='matrix.benchmark.native_quadrature_paired_control.v1',rates=rates,
            fine_minus_coarse_s_1=delta['mean']*GOLDEN_RULE_FACTOR,
            difference_sampling_standard_error_s_1=max(delta['standard_error'],delta['iid_standard_error'])*GOLDEN_RULE_FACTOR,
            maximum_matrix_element_difference_cm=float(np.max(abs(difference.data),initial=0)),
            maximum_absolute_row_sum_difference_cm=float(np.max(abs(difference).sum(axis=1))),
            quadrature_points=[info['quadrature_points_per_axis'] for info in infos],
            potential_identifier=infos[0]['potential_identifier'],same_initial_state=True,same_spectator_draws=True,
            pilot_sha256=hashlib.sha256(a.pilot.read_bytes()).hexdigest(),importance=sampled,
            diagnostics=[provider.diagnostics for provider in providers],full_molecular_rate_converged=False,
            execution_host=socket.gethostname(),memory_gib=128,elapsed_seconds=time.monotonic()-started)
        (a.output/'result.json').write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
        print(json.dumps(json_safe({key:report[key] for key in ('rates','fine_minus_coarse_s_1',
              'difference_sampling_standard_error_s_1','elapsed_seconds')})),flush=True)
    finally:
        for provider in providers:provider.close()


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
