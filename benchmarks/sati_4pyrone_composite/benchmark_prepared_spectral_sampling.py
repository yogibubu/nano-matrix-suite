#!/usr/bin/env python3
"""Compare bounded Gaussian backends on identical acquired FC configurations."""
import argparse
import json
from pathlib import Path
import resource
import socket
import sqlite3
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
from matrix_trinity.vibronic_local_states import truncate_local_ground_state_projection
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_sparse import build_sparse_quartic_hamiltonian,SparseSpectatorObservable
from matrix_trinity.vibronic_sparse import _filter_columns
from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from run_wang_landau_fgr import json_safe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--energy',type=int,required=True)
    p.add_argument('--spectrum',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expanded-initial',action='store_true')
    args=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':p.error('Oracle required')
    if args.output.exists():raise FileExistsError(args.output)
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    with np.load(RESULTS/'s0_active19_20_22_23_portable_field.npz') as d:
        field=SAMVPT2Field(**{k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files if k!='field_sha256'})
    with np.load(RESULTS/'sparse_sampling_harmonic_diagonals_original.npz') as d:
        diagonal=d[f'diagonal_{args.energy}']
    h=build_sparse_quartic_hamiltonian(field,maximum_total_quanta=40,
        maximum_harmonic_energy_cm=args.energy,maximum_states=50000,
        maximum_sparse_bytes=1024**3,prepared_harmonic_diagonal_cm=diagonal)
    s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
    model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,
        np.sqrt(t.harmonic_frequencies_cm)*k,26887.248070151978,np.zeros(3),np.zeros((3,27)))
    with np.load(RESULTS/'sparse_sampling_initial_original.npz') as d:
        initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
        moment=float(d['strength_moment'])
    if args.expanded_initial:
        with np.load(RESULTS/'t1_local_10_19_20_23_L6_grid47_ho12.npz') as d:
            initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
        initial=truncate_local_ground_state_projection(initial,8,maximum_projection_loss=1e-6)
        initial=embed_variational_states(initial,t.harmonic_frequencies_cm,np.array([9,18,19,22]))
        moment=None
    with np.load(RESULTS/'sparse_sampling_gaussian_generator_original.npz') as d:
        generator={k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files}
    spectrum=load_gaussian_spectrum(args.spectrum)
    def observer(prepared):
        return SparseSpectatorObservable(model,initial,h,np.array([18,19,21,22]),
            [46.6/CM_PER_HARTREE,0,0],gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),
            matrix_zero_tolerance=1e-5,maximum_grid_entries=512000000,
            maximum_harmonic_pairs=25000000,cache_gaussian_components=True,
            maximum_moment_grid_entries=64000000,
            workers=4,maximum_matvec_work=120000000000,prepared_gaussian_generator=generator,
            prepared_initial_strength_moment=moment,prepared_spectrum=prepared)
    old,new=observer(None),observer(spectrum)
    if old.persistent_model_key!=new.persistent_model_key:raise ValueError('accelerator changed physical model/cache identity')
    # Compile the actual real, readonly-CSR recurrence signature before timing.
    _filter_columns(h.matrix_cm,0.,1.,np.ones((2,4))*.01,
                    np.ones((len(h.basis),4)),4)
    connection=sqlite3.connect(f'file:{RESULTS/"s0_sparse_observables.sqlite"}?mode=ro',uri=True)
    stored=connection.execute('SELECT occupations,anharmonic,filter_error FROM sparse_spectator_values_v1 WHERE model=? ORDER BY anharmonic DESC',(old.persistent_model_key,)).fetchall();connection.close()
    if not stored:raise ValueError('completed scalar references required')
    selected=[stored[0]]
    for row in stored:
        occupation=np.frombuffer(row[0],dtype='<i8')
        if all(not np.array_equal(occupation,np.frombuffer(other[0],dtype='<i8')) for other in selected):
            selected.append(row)
        if len(selected)==4:break
    states=np.array([np.frombuffer(row[0],dtype='<i8') for row in selected],np.int64)
    timings={};values={};diagnostics={}
    for name,provider in (('chebyshev',old),('prepared',new)):
        start=time.monotonic();values[name]=provider.anharmonic(states)*GOLDEN_RULE_FACTOR
        timings[name]=time.monotonic()-start;diagnostics[name]=provider.diagnostics
        print(name,'seconds',timings[name],'rates',values[name].tolist(),flush=True)
    error=abs(values['chebyshev']-values['prepared'])
    bounds=(old.filter_error_bound(states)+new.filter_error_bound(states))*GOLDEN_RULE_FACTOR
    cached=np.array([row[1] for row in selected])*GOLDEN_RULE_FACTOR
    cached_bounds=(np.array([row[2] for row in selected])+new.filter_error_bound(states))*GOLDEN_RULE_FACTOR
    if np.any(error>bounds+1e-5) or np.any(abs(cached-values['prepared'])>cached_bounds+1e-5):
        raise ArithmeticError('prepared contraction differs beyond analytic bounds and roundoff allowance')
    replay=new.anharmonic(np.vstack([states[-1],states[0],states[-1]]))*GOLDEN_RULE_FACTOR
    if not np.array_equal(replay,values['prepared'][[-1,0,-1]]):raise ValueError('cache ordering/duplicate restoration failed')
    report=dict(schema='matrix.sati.prepared_spectral_speed.v1',execution_host=socket.gethostname(),
        energy_bound_cm=args.energy,basis_size=len(h.basis),level_count=len(spectrum.energies_cm),
        expanded_initial=args.expanded_initial,
        controls_passed=True,states=states,timings_seconds=timings,
        steady_batch_speed_ratio=timings['chebyshev']/timings['prepared'],
        rates_s_1=values,absolute_difference_s_1=error,combined_analytic_bounds_s_1=bounds,
        cached_reference_difference_s_1=abs(cached-values['prepared']),
        spectrum_diagnostics=spectrum.diagnostics,diagnostics=diagnostics,
        one_time_acquisition_not_included_in_batch_speed=True,
        recurrence_compilation_excluded_from_timings=True,
        full_molecular_rate_qualified=False,finite_basis_convergence_certified=False)
    args.output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
    print('Speed ratio',report['steady_batch_speed_ratio'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):main()
