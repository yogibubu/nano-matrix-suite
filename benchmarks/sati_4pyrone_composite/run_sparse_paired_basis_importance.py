#!/usr/bin/env python3
"""Bounded paired basis/initial-space sampling through general sparse tools."""
import argparse,hashlib,json,socket,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
from matrix_trinity.vibronic_local_states import truncate_local_ground_state_projection
from matrix_trinity.vibronic_sparse import build_sparse_quartic_hamiltonian,SparseSpectatorObservable
from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
from run_wang_landau_fgr import json_safe


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--reference-energy',type=int,default=38000);p.add_argument('--expanded-energy',type=int,default=42000)
 p.add_argument('--seed',type=int,default=852711);p.add_argument('--samples-per-replica',type=int,default=8)
 p.add_argument('--replicas',type=int,default=8);p.add_argument('--proposal-from',type=Path,required=True)
 p.add_argument('--transfer-proposal',action='store_true');p.add_argument('--maximum-elapsed-seconds',type=float,default=900)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--required-hostname',default='oracle',help='refuse expensive work on another host')
 p.add_argument('--prepared-gaussian-generator',type=Path)
 p.add_argument('--prepared-initial-state',type=Path)
 p.add_argument('--prepared-harmonic-diagonals',type=Path)
 p.add_argument('--prepared-spectrum',nargs=2,action='append',default=[],metavar=('ENERGY','DIRECTORY'))
 known=p.add_mutually_exclusive_group();known.add_argument('--known-support',type=Path);known.add_argument('--freeze-known-support',type=Path)
 p.add_argument('--training-seeds',type=int,nargs='+',default=[])
 p.add_argument('--diagnostic-replay',action='store_true')
 p.add_argument('--proposal-observable',default='absolute_change')
 p.add_argument('--proposal-statistic',choices=('full','residual'),default='full')
 p.add_argument('--reference-initial-state',type=Path)
 p.add_argument('--reference-initial-modes',type=int,nargs='+')
 p.add_argument('--reference-initial-qualification',type=Path)
 p.add_argument('--reference-initial-projection-cutoff',type=int)
 p.add_argument('--expanded-initial-state',type=Path)
 p.add_argument('--expanded-initial-modes',type=int,nargs='+')
 p.add_argument('--expanded-initial-qualification',type=Path)
 p.add_argument('--maximum-harmonic-pairs',type=int,default=25000000)
 p.add_argument('--maximum-moment-grid-entries',type=int,default=8000000)
 p.add_argument('--expanded-initial-projection-cutoff',type=int)
 args=p.parse_args()
 execution_host=socket.gethostname()
 if execution_host.split('.')[0].lower()!=args.required_hostname.split('.')[0].lower():
  p.error(f'heavy numerical work requires {args.required_hostname}; current host is {execution_host}')
 if args.output.exists():raise FileExistsError(args.output)
 initial_extension=args.expanded_initial_state is not None
 if initial_extension:
  if not (args.reference_energy==args.expanded_energy and args.reference_energy>0 and args.expanded_initial_modes and args.expanded_initial_qualification):
   raise ValueError('initial-space comparison needs equal positive S0 bounds, modes and qualification')
 elif not 0<args.reference_energy<args.expanded_energy:raise ValueError('ordered positive basis bounds required')
 elif args.expanded_initial_modes or args.expanded_initial_qualification or args.expanded_initial_projection_cutoff is not None:raise ValueError('expanded initial state required')
 if not np.isfinite(args.maximum_elapsed_seconds) or args.maximum_elapsed_seconds<=0:raise ValueError('positive wall-clock budget required')
 if args.reference_initial_state is not None:
  if not (initial_extension and args.reference_initial_modes and args.reference_initial_qualification):raise ValueError('custom initial reference needs a paired initial comparison, modes and qualification')
  if args.prepared_initial_state is not None:raise ValueError('legacy portable initial state cannot replace custom initial reference')
 elif args.reference_initial_modes or args.reference_initial_qualification or args.reference_initial_projection_cutoff is not None:raise ValueError('custom initial reference state required')
 start=time.monotonic();providers=[]
 try:
  with np.load(RESULTS/'s0_active19_20_22_23_portable_field.npz',allow_pickle=False) as d:
   field=SAMVPT2Field(**{k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files if k!='field_sha256'})
  s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
  reference=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())
  model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,reference['electronic_gap_cm-1'],np.zeros(3),np.zeros((3,27)))
  with np.load(RESULTS/'t1_local_10_19_23_L6_grid47_ho12.npz',allow_pickle=False) as d:
   initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
  initial=embed_variational_states(initial,t.harmonic_frequencies_cm,np.array([9,18,22]))
  prepared_moment=None
  if args.prepared_initial_state is not None:
   with np.load(args.prepared_initial_state,allow_pickle=False) as d:
    portable=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
    prepared_moment=float(d['strength_moment'])
   if (not np.array_equal(portable.basis,initial.basis) or not np.array_equal(portable.eigenvectors,initial.eigenvectors)
       or not np.array_equal(portable.frequencies_cm,initial.frequencies_cm)
       or not np.allclose(portable.energies_cm,initial.energies_cm,rtol=64*np.finfo(float).eps,atol=0)):
    raise ValueError('portable initial state differs from the declared local state')
   initial=portable
  initial_states=[initial,initial];initial_evidence=None
  if initial_extension:
   qualification=json.loads(args.expanded_initial_qualification.read_text())
   state_sha=hashlib.sha256(args.expanded_initial_state.read_bytes()).hexdigest()
   modes=np.asarray(args.expanded_initial_modes,np.int64)-1
   if (not qualification.get('local_state_numerical_controls_passed',False)
       or qualification['active_t1_modes_1based']!=args.expanded_initial_modes
       or args.expanded_initial_state.name not in qualification['accepted_local_state_files']
       or not any(case['file']==args.expanded_initial_state.name and case['state_sha256']==state_sha for case in qualification['cases'])):
    raise ValueError('expanded initial local-state qualification mismatch')
   with np.load(args.expanded_initial_state,allow_pickle=False) as d:
    if str(d['field_sha256'])!=qualification['field_sha256']:raise ValueError('expanded initial field hash mismatch')
    expanded=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
   if args.expanded_initial_projection_cutoff is not None:
    expanded=truncate_local_ground_state_projection(expanded,args.expanded_initial_projection_cutoff)
   initial_states[1]=embed_variational_states(expanded,t.harmonic_frequencies_cm,modes)
   initial_evidence=dict(file=str(args.expanded_initial_state),sha256=state_sha,modes_1based=args.expanded_initial_modes,
    qualification_file=str(args.expanded_initial_qualification),qualification_sha256=hashlib.sha256(args.expanded_initial_qualification.read_bytes()).hexdigest(),
    projection_cutoff=args.expanded_initial_projection_cutoff,projected_state_diagnostics=expanded.diagnostics)
  reference_initial_evidence=None
  if args.reference_initial_state is not None:
   qualification=json.loads(args.reference_initial_qualification.read_text())
   state_sha=hashlib.sha256(args.reference_initial_state.read_bytes()).hexdigest()
   if (not qualification.get('local_state_numerical_controls_passed',False)
       or qualification['active_t1_modes_1based']!=args.reference_initial_modes
       or args.reference_initial_state.name not in qualification['accepted_local_state_files']
       or not any(case['file']==args.reference_initial_state.name and case['state_sha256']==state_sha for case in qualification['cases'])):
    raise ValueError('reference initial local-state qualification mismatch')
   with np.load(args.reference_initial_state,allow_pickle=False) as d:
    if str(d['field_sha256'])!=qualification['field_sha256']:raise ValueError('reference initial field hash mismatch')
    custom=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
   if args.reference_initial_projection_cutoff is not None:
    custom=truncate_local_ground_state_projection(custom,args.reference_initial_projection_cutoff)
   initial_states[0]=embed_variational_states(custom,t.harmonic_frequencies_cm,np.asarray(args.reference_initial_modes,np.int64)-1)
   reference_initial_evidence=dict(file=str(args.reference_initial_state),sha256=state_sha,modes_1based=args.reference_initial_modes,
    qualification_file=str(args.reference_initial_qualification),qualification_sha256=hashlib.sha256(args.reference_initial_qualification.read_bytes()).hexdigest(),
    projection_cutoff=args.reference_initial_projection_cutoff,projected_state_diagnostics=custom.diagnostics)
  prepared_generator=None
  if args.prepared_gaussian_generator is not None:
   with np.load(args.prepared_gaussian_generator,allow_pickle=False) as d:
    prepared_generator={k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files}
  prepared_diagonals={}
  if args.prepared_harmonic_diagonals is not None:
   with np.load(args.prepared_harmonic_diagonals,allow_pickle=False) as d:
    prepared_diagonals={int(key.split('_')[-1]):d[key] for key in d.files if key.startswith('diagonal_')}
  spectra={};spectrum_evidence={}
  for energy,directory in args.prepared_spectrum:
   energy=int(energy)
   if energy in spectra:raise ValueError('duplicate prepared spectrum energy bound')
   spectra[energy]=load_gaussian_spectrum(directory)
   metadata=Path(directory)/'metadata.json'
   spectrum_evidence[energy]=dict(directory=directory,metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),hamiltonian_sha256=spectra[energy].hamiltonian_sha256)
  hamiltonians={}
  for energy,emitting_state in zip((args.reference_energy,args.expanded_energy),initial_states):
   if energy not in hamiltonians:
    hamiltonians[energy]=build_sparse_quartic_hamiltonian(field,maximum_total_quanta=40,maximum_harmonic_energy_cm=energy,maximum_states=50000,maximum_sparse_bytes=768*1024**2,prepared_harmonic_diagonal_cm=prepared_diagonals.get(energy))
   h=hamiltonians[energy]
   providers.append(SparseSpectatorObservable(model,emitting_state,h,np.array([18,19,21,22]),[46.6/CM_PER_HARTREE,0,0],gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),matrix_zero_tolerance=1e-5,maximum_grid_entries=512000000,maximum_harmonic_pairs=args.maximum_harmonic_pairs,maximum_moment_grid_entries=args.maximum_moment_grid_entries,cache_gaussian_components=True,workers=4,maximum_matvec_work=120000000000,maximum_batch_size=8,persistent_cache_path=RESULTS/'s0_sparse_observables.sqlite',prepared_gaussian_generator=prepared_generator,prepared_initial_strength_moment=prepared_moment if emitting_state is initial else None,prepared_spectrum=spectra.get(energy)))
   print('Prepared sparse basis',energy,'rows',len(h.basis),'initial rows',len(emitting_state.basis),'storage MB',h.diagnostics['sparse_storage_bytes']/1e6,flush=True)
  pilot=json.loads(args.proposal_from.read_text());pilotseed=pilot['importance']['diagnostics']['seed']
  if pilotseed==args.seed:raise ValueError('pilot and production seeds must differ')
  keys=[v.persistent_model_key for v in providers]
  source_keys=pilot.get('model_keys')
  if source_keys!=keys and not args.transfer_proposal:raise ValueError('proposal transfer requires --transfer-proposal')
  statistic_key='residual_weighted_occupation_means' if args.proposal_statistic=='residual' else 'weighted_occupation_means'
  means=pilot['importance']['estimates'][args.proposal_observable][statistic_key]
  if means is None:raise ValueError('selected proposal statistic has no positive sampled weight')
  wide=pilot['importance']['diagnostics']['proposal_means']
  proposal_evidence=dict(file=str(args.proposal_from),sha256=hashlib.sha256(args.proposal_from.read_bytes()).hexdigest(),source_model_keys=source_keys,pilot_seed=pilotseed,pilot_samples_used_in_production=False,transfer_authorized=args.transfer_proposal,observable=args.proposal_observable,statistic=args.proposal_statistic)
  known_controls,known_evidence = {},None
  known_path = args.known_support
  if args.freeze_known_support is not None:
   if not args.training_seeds or args.seed in args.training_seeds:raise ValueError('frozen support needs explicit disjoint training seeds')
   if args.freeze_known_support.exists():raise FileExistsError(args.freeze_known_support)
   # Deterministic vacuum anchor, plus the already acquired pilot support.
   anchor=np.zeros((1,len(providers[0].spectator_modes)),int)
   for provider in providers:provider.anharmonic(anchor)
   tables=[]
   for provider in providers:
    tables.append({row[0]:row[1:] for row in provider.persistent_cache.execute(
     'SELECT occupations,anharmonic,harmonic,filter_error FROM sparse_spectator_values_v1 WHERE model=?',(provider.persistent_model_key,))})
   common=sorted(set(tables[0])&set(tables[1]))
   rows=np.array([np.frombuffer(key,dtype='<i8') for key in common],np.int64)
   edge=reference['importance']['diagnostics']['energy_max_cm']
   mask=(rows.sum(axis=1)<=45)&(rows@providers[0].frequencies_cm<edge)
   common=[key for key,valid in zip(common,mask) if valid];rows=rows[mask]
   with args.freeze_known_support.open('xb') as stream:
    np.savez_compressed(stream,states=rows,reference_values=np.array([tables[0][key][0] for key in common]),expanded_values=np.array([tables[1][key][0] for key in common]),reference_filter_errors=np.array([tables[0][key][2] for key in common]),expanded_filter_errors=np.array([tables[1][key][2] for key in common]),model_keys=np.array(keys),training_seeds=np.array(args.training_seeds,np.int64))
   known_path=args.freeze_known_support
  if known_path is not None:
   with np.load(known_path,allow_pickle=False) as data:
    if data['model_keys'].tolist()!=keys:raise ValueError('frozen support physical model mismatch')
    training=data['training_seeds'].tolist()
    if args.seed in training:raise ValueError('frozen support and production seeds overlap')
    known_controls=dict(known_states=data['states'],known_reference_values=data['reference_values'],known_expanded_values=data['expanded_values'])
   known_evidence=dict(file=str(known_path),sha256=hashlib.sha256(known_path.read_bytes()).hexdigest(),training_seeds=training,frozen_support_size=len(known_controls['known_states']),frozen_before_production_draws=True)
   print('Frozen known support',known_evidence,flush=True)
  def callback(provider):
   def evaluate(rows):
    if time.monotonic()-start>args.maximum_elapsed_seconds:raise TimeoutError('wall-clock budget reached before next observable batch; partial scalar cache preserved, no partial rate inferred')
    begin=time.monotonic();values=provider.anharmonic(rows)
    print('Evaluated basis',provider.final.diagnostics['maximum_harmonic_energy_cm'],'requested',len(rows),'cumulative unique',provider.evaluated_spectators,'persistent hits',provider.persistent_cache_hits,'batch seconds',round(time.monotonic()-begin,2),flush=True)
    return values
   return evaluate
  z=reference['importance']['diagnostics']
  sample=sample_integer_occupation_paired_difference(providers[0].frequencies_cm,np.zeros((len(providers[0].frequencies_cm),)*2),reference_observable=callback(providers[0]),expanded_observable=callback(providers[1]),proposal_means=means,defensive_means=wide,defensive_fraction=.2,max_total_quanta=45,energy_max_cm=z['energy_max_cm'],samples_per_replica=args.samples_per_replica,replicas=args.replicas,batch_size=8,seed=args.seed,**known_controls)
  d=sample['difference'];error=max(d['standard_error'],d['iid_standard_error'])
  rates={name:dict(rate_s_1=sample['estimates'][name]['mean']*GOLDEN_RULE_FACTOR,standard_error_s_1=max(sample['estimates'][name]['standard_error'],sample['estimates'][name]['iid_standard_error'])*GOLDEN_RULE_FACTOR) for name in ('reference','expanded')}
  difference=dict(rate_change_s_1=d['mean']*GOLDEN_RULE_FACTOR,standard_error_s_1=error*GOLDEN_RULE_FACTOR,absolute_change_ess=d['absolute_change_effective_sample_size'],maximum_absolute_change_fraction=d['maximum_absolute_change_fraction'])
  report=dict(execution_host=execution_host,comparison_kind='initial active space' if initial_extension else 'S0 basis',expanded_initial_evidence=initial_evidence,reference_initial_evidence=reference_initial_evidence,schema='matrix.sati.sparse_paired_basis_importance.v1',status='cache reproducibility control; not independent production' if args.diagnostic_replay else 'completed bounded sampling; convergence unqualified',diagnostic_replay_only=args.diagnostic_replay,basis_bounds_cm=[args.reference_energy,args.expanded_energy],rates=rates,difference=difference,importance=sample,model_keys=keys,diagnostics=[v.diagnostics for v in providers],proposal_evidence=proposal_evidence,known_support_evidence=known_evidence,elapsed_seconds=time.monotonic()-start,filter_error_bound_on_exact_full_domain_difference_s_1=sum(v.total_filter_tolerance_s_1 for v in providers),filter_bound_includes_roundoff=False,domain=dict(max_spectator_quanta=45,energy_max_cm=z['energy_max_cm']),physical_potential_changed=False,final_eigensystems_loaded=bool(spectra),prepared_spectrum_evidence=spectrum_evidence,finite_basis_convergence_certified=False,full_molecular_rate_qualified=False,implementation_sha256=hashlib.sha256((ROOT/'packages/matrix-trinity/src/matrix_trinity/vibronic_sparse.py').read_bytes()).hexdigest())
  print(json.dumps(difference),flush=True)
 except (ValueError,MemoryError,FloatingPointError,RuntimeError,TimeoutError) as error:
  report=dict(status='incomplete; no rate inferred',failure=f'{type(error).__name__}: {error}',controls={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},elapsed_seconds=time.monotonic()-start,diagnostics=[v.diagnostics for v in providers])
  print(report['failure'],flush=True)
 finally:
  for provider in providers:provider.close()
 args.output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n');print(args.output,flush=True)
 return 0 if 'difference' in report else 1


if __name__=='__main__':
 with threadpool_limits(limits=4,user_api='blas'):raise SystemExit(main())
