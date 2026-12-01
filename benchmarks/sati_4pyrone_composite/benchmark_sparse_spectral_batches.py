#!/usr/bin/env python3
"""Qualify bounded spectral batches using saved dense/single-filter controls."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
from matrix_trinity.vibronic_sparse import build_sparse_quartic_hamiltonian,SparseSpectatorObservable
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_gf.harmonic import CM_PER_HARTREE
from run_wang_landau_fgr import json_safe


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--energy-bound',type=int,choices=(30,42),default=30);args=p.parse_args()
 if args.output.exists():raise FileExistsError(args.output)
 reference_path=RESULTS/('s0_sparse_filter_E30k_qualification.json' if args.energy_bound==30 else 's0_sparse_filter_E38k_qualification.json');reference=json.loads(reference_path.read_text())
 same_hamiltonian_reference=args.energy_bound==30
 if not reference['controls_passed']:raise ValueError('single-filter references not qualified')
 with np.load(RESULTS/'s0_active19_20_22_23_portable_field.npz',allow_pickle=False) as d:
  field=SAMVPT2Field(**{k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files if k!='field_sha256'})
 start=time.monotonic();hamiltonian=build_sparse_quartic_hamiltonian(field,maximum_total_quanta=40,maximum_harmonic_energy_cm=args.energy_bound*1000,maximum_states=29000);build_seconds=time.monotonic()-start
 s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
 gap=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
 model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,gap,np.zeros(3),np.zeros((3,27)))
 with np.load(RESULTS/'t1_local_10_19_23_L6_grid47_ho12.npz',allow_pickle=False) as d:
  initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
 initial=embed_variational_states(initial,t.harmonic_frequencies_cm,np.array([9,18,22]))
 observer=SparseSpectatorObservable(model,initial,hamiltonian,np.array([18,19,21,22]),[46.6/CM_PER_HARTREE,0,0],gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),matrix_zero_tolerance=1e-5,maximum_grid_entries=512000000,maximum_harmonic_pairs=15000000,cache_gaussian_components=True,workers=4,maximum_matvec_work=120000000000)
 rows=np.array([case['spectator_occupations'] for case in reference['large_controls']],int)
 # A duplicated row also checks that de-duplication restores the original order.
 rows=np.concatenate([rows,rows[:1]])
 start=time.monotonic();rates=observer.anharmonic(rows)*GOLDEN_RULE_FACTOR;seconds=time.monotonic()-start
 expected=np.array([case['dense_rate_s_1'] for case in reference['large_controls']]+[reference['large_controls'][0]['dense_rate_s_1']])
 bounds=observer.filter_error_bound(rows)*GOLDEN_RULE_FACTOR
 errors=abs(rates-expected)
 if same_hamiltonian_reference and not np.all(errors<=bounds+1e-5):raise ValueError('batched spectral filter differs from dense references')
 if rates[0]!=rates[-1]:raise ValueError('duplicated row/order check failed')
 single_seconds=sum(case['elapsed_seconds'] for case in reference['large_controls'])
 result=dict(schema='matrix.sati.sparse_spectral_batch_qualification.v1',controls_passed=True if same_hamiltonian_reference else None,
  same_hamiltonian_reference=same_hamiltonian_reference,basis_energy_bound_cm=args.energy_bound*1000,
  reference_basis_energy_bound_cm=reference['large_basis_energy_bound_cm'],
  density_basis_probe_only=not same_hamiltonian_reference,
  source_reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
  actual_reference_rates_s_1=expected,sparse_rates_s_1=rates,absolute_errors_s_1=errors,
  polynomial_bounds_s_1=bounds,unique_wavepackets=len(rows)-1,requested_rows=len(rows),
  sparse_build_seconds=build_seconds,batch_seconds=seconds,saved_single_filter_seconds=single_seconds,
  observed_single_over_batch_speed_ratio=single_seconds/seconds if same_hamiltonian_reference else None,
  final_eigensystem_loaded=False,diagnostics=observer.diagnostics,
  full_rate_sampling_completed=False,finite_basis_convergence_certified=False,
  implementation_sha256=hashlib.sha256((ROOT/'packages/matrix-trinity/src/matrix_trinity/vibronic_sparse.py').read_bytes()).hexdigest())
 args.output.write_text(json.dumps(json_safe(result),indent=2,allow_nan=False)+'\n')
 print('batch seconds',seconds,'single-reference seconds',single_seconds,flush=True)
 print('maximum absolute difference from reference',float(errors.max()),'same Hamiltonian',same_hamiltonian_reference,flush=True);print(args.output,flush=True)


if __name__=='__main__':
 with threadpool_limits(limits=4,user_api='blas'):main()
