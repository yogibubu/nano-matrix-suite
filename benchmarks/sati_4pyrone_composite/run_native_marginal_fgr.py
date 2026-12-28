#!/usr/bin/env python3
"""Reuse native Hamiltonians and exactly sum dominant harmonic spectators."""
from pathlib import Path
import argparse,json,resource,socket,sys,time
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,aligned_model_inputs
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian,SparseSpectatorObservable
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
from matrix_trinity.vibronic_spectator_rates import MarginalSpectatorObservable
from matrix_trinity.hdc_hamiltonian import _shell_basis
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
from run_wang_landau_fgr import json_safe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--spectrum',type=Path,required=True)
    p.add_argument('--proposal-from',type=Path,required=True)
    p.add_argument('--scalar-cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--summed-modes',nargs='+',type=int,default=[22])
    p.add_argument('--samples-per-replica',type=int,default=32)
    p.add_argument('--replicas',type=int,default=8)
    p.add_argument('--seed',type=int,default=20311024)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    a.output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    def write(name,d):
        (a.output/name).write_text(json.dumps(json_safe(d),indent=2,allow_nan=False)+'\n')
    info=json.loads((a.source/'S0-hamiltonian.json').read_text())
    with np.load(a.source/'S0-basis.npz',allow_pickle=False) as d:
        h=SparseVibrationalHamiltonian(d['basis'],d['frequencies_cm'],load_npz(a.source/'S0-matrix.npz'),info)
    with np.load(a.source/'T1-initial.npz',allow_pickle=False) as d:
        initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
    pilot=json.loads(a.proposal_from.read_text())
    if pilot['importance']['diagnostics']['seed']==a.seed:raise ValueError('disjoint pilot and production seeds required')
    initial_modes=np.asarray(pilot['initial_modes_1based'])-1
    final_modes=np.asarray(pilot['final_modes_1based'])-1
    if (initial.diagnostics['potential_identifier']!=pilot['fields']['T1']
            or info['potential_identifier']!=pilot['fields']['S0']):
        raise ValueError('native field identity differs from the pilot')
    s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
    model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,
        np.sqrt(t.harmonic_frequencies_cm)*k,pilot['electronic_gap_cm'],np.zeros(3),np.zeros((3,27)))
    initial=embed_variational_states(initial,t.harmonic_frequencies_cm,initial_modes)
    provider=SparseSpectatorObservable(model,initial,h,final_modes,[46.6/CM_PER_HARTREE,0,0],
        gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),matrix_zero_tolerance=1e-5,
        workers=4,maximum_harmonic_pairs=25000000,maximum_grid_entries=512000000,
        maximum_moment_grid_entries=8000000,cache_gaussian_components=True,
        prepared_spectrum=load_gaussian_spectrum(a.spectrum),persistent_cache_path=a.scalar_cache)
    if provider.persistent_model_key!=pilot['diagnostics']['persistent_model_key']:
        raise ValueError('reused native operator and Gaussian overlap model differ from the pilot')
    marginal=MarginalSpectatorObservable(provider,np.asarray(a.summed_modes)-1,
        max_spectator_quanta=45,energy_max_cm=50000.,maximum_inner_states=50000)
    learned=np.asarray(pilot['importance']['estimates']['expanded']['weighted_occupation_means'])
    positions=[list(provider.spectator_modes).index(m) for m in marginal.spectator_modes]
    means=learned[positions]
    known=_shell_basis(len(means),2)
    values=[]
    try:
        for start in range(0,len(known),8):
            batch=known[start:start+8]
            values.append(np.column_stack([marginal.harmonic(batch),marginal.anharmonic(batch)]))
            write('known-progress.json',dict(outer_states=min(start+8,len(known)),total_outer_states=len(known),
                elapsed_seconds=time.monotonic()-started,inner=marginal.diagnostics))
        values=np.concatenate(values)
        np.savez_compressed(a.output/'known-outer-support.npz',states=known,values=values)
        print('exact support prepared',len(known),marginal.diagnostics,flush=True)
        sample=sample_integer_occupation_paired_difference(marginal.frequencies_cm,
            np.zeros((len(means),len(means))),reference_observable=marginal.harmonic,
            expanded_observable=marginal.anharmonic,known_states=known,
            known_reference_values=values[:,0],known_expanded_values=values[:,1],
            proposal_means=means,defensive_means=np.maximum(2*means,.1),defensive_fraction=.2,
            max_total_quanta=45,energy_max_cm=50000.,samples_per_replica=a.samples_per_replica,
            replicas=a.replicas,batch_size=8,seed=a.seed)
        e=sample['estimates']['expanded']
        report=dict(schema='matrix.benchmark.native_marginal_fgr.v1',
            native_finite_model_rate_s_1=e['mean']*GOLDEN_RULE_FACTOR,
            native_sampling_standard_error_s_1=max(e['standard_error'],e['iid_standard_error'])*GOLDEN_RULE_FACTOR,
            fields=pilot['fields'],initial_modes_1based=pilot['initial_modes_1based'],
            final_modes_1based=pilot['final_modes_1based'],summed_spectator_modes_1based=a.summed_modes,
            same_finite_physical_model_as_pilot=True,importance=sample,
            provider_diagnostics=provider.diagnostics,marginal_diagnostics=marginal.diagnostics,
            exact_known_outer_support_size=len(known),new_native_energies_acquired=0,
            elapsed_seconds=time.monotonic()-started,memory_gib=128,execution_host=socket.gethostname(),
            full_molecular_convergence_demonstrated=False,
            scope='Identical native active Hamiltonian; exact inner spectator sum and sampled outer remainder')
        write('result.json',report);print(json.dumps(json_safe(report)),flush=True)
    finally:
        provider.close()


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
