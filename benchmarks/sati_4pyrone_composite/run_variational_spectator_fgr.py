#!/usr/bin/env python3
"""Sum excited harmonic spectators around genuine variational active blocks."""
from __future__ import annotations

import argparse
import hashlib
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(path) for path in (ROOT/'packages').glob('*/src')]

from composite_frequency_fgr_proxy import (
    S0_FCHK, T1_FCHK, B3_S0_FCHK, B3_T1_FCHK, RESULTS, aligned_model_inputs,
)
from run_variational_overlaps import projected_field
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_trinity.vibronic_variational import FiniteVibrationalStates, solve_quartic_variational, embed_variational_states
from matrix_trinity.vibronic_local_states import truncate_local_ground_state_projection
from matrix_trinity.vibronic_spectator_rates import (
    VariationalSpectatorObservable, variational_spectator_nonradiative_rate,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--active-s0', type=int, nargs='+', default=[23])
    parser.add_argument('--active-t1', type=int, nargs='+', help='independent T1 active space; default: dominant one-to-one partners')
    parser.add_argument('--initial-cutoff', type=int, default=24)
    parser.add_argument('--initial-local-state', type=Path)
    parser.add_argument('--initial-projection-cutoff', type=int)
    parser.add_argument('--local-state-qualification', type=Path)
    parser.add_argument('--final-cutoff', type=int, default=48)
    parser.add_argument('--levels', type=int)
    parser.add_argument('--final-energy-cutoff', type=float)
    parser.add_argument('--maximum-dense-mib', type=int, default=512)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--real-arithmetic', action='store_true')
    parser.add_argument('--final-state', type=Path)
    parser.add_argument('--save-final-state', type=Path)
    parser.add_argument('--maximum-states', type=int, default=4096)
    parser.add_argument('--exact-control-quanta', type=int, nargs='+', default=[0, 4, 8])
    parser.add_argument('--max-spectator-quanta', type=int, default=33)
    parser.add_argument('--min-spectator-quanta', type=int, default=0)
    parser.add_argument('--energy-max', type=float)
    parser.add_argument('--proposal-energy-tilt', type=float)
    parser.add_argument('--proposal-from-report', type=Path)
    parser.add_argument('--proposal-statistic', choices=('total', 'residual'), default='total')
    parser.add_argument('--proposal-frequency-power', type=float, default=0.)
    parser.add_argument('--proposal-target-quanta', type=float)
    parser.add_argument('--defensive-fraction', type=float, default=0.1)
    parser.add_argument('--persistent-cache', type=Path)
    parser.add_argument('--known-support', type=Path)
    parser.add_argument('--samples-per-replica', type=int, default=64)
    parser.add_argument('--replicas', type=int, default=4)
    parser.add_argument('--pilot-rounds', type=int, default=0)
    parser.add_argument('--pilot-samples-per-replica', type=int, default=16)
    parser.add_argument('--matrix-zero-tolerance', type=float, default=1e-5)
    parser.add_argument('--maximum-grid-entries', type=int, default=8_000_000)
    parser.add_argument('--maximum-control-grid-entries', type=int, default=32_000_000)
    parser.add_argument('--maximum-harmonic-pairs', type=int, default=2_000_000)
    parser.add_argument('--cache-gaussian-components', action='store_true')
    parser.add_argument('--seed', type=int, default=61453)
    parser.add_argument('--output', type=Path, default=RESULTS/'variational_spectator_fgr_mode23.json')
    args = parser.parse_args()
    if args.proposal_statistic == 'residual' and args.proposal_from_report is None:
        parser.error('--proposal-statistic residual requires --proposal-from-report')
    controls = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    source_paths = [S0_FCHK, T1_FCHK, B3_S0_FCHK, B3_T1_FCHK,
                    B3_S0_FCHK.parent/'4pyrone_S0_B3LYP_631plusGd_opt_vpt2.log',
                    B3_T1_FCHK.parent/'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log']
    try:
        s0, t1, b0, b1 = [read_gaussian_fchk(path) for path in source_paths[:4]]
        active0 = np.asarray(args.active_s0, int)-1
        if np.any(active0 < 0) or np.any(active0 >= 27) or len(np.unique(active0)) != len(active0):
            raise ValueError('unique S0 mode indices from 1 to 27 required')
        j, k, *_ = aligned_model_inputs(s0, t1)
        rows, columns = linear_sum_assignment(-abs(j[:, active0]))
        active1 = rows[np.argsort(columns)]
        if args.active_t1 is not None:
            active1 = np.asarray(args.active_t1, int)-1
            if np.any(active1 < 0) or np.any(active1 >= 27) or len(np.unique(active1)) != len(active1):
                raise ValueError('unique T1 mode indices from 1 to 27 required')
        gap = json.loads((RESULTS/'b3lyp_harmonic_fgr_audit.json').read_text())['model_inputs']['electronic_gap_cm']
        model = HarmonicVibronicModel(s0.harmonic_frequencies_cm, t1.harmonic_frequencies_cm,
                                      j, np.sqrt(t1.harmonic_frequencies_cm)*k, gap,
                                      np.zeros(3), np.zeros((3, 27)))
        f0, transport0 = projected_field(b0, s0, source_paths[4], active0)
        f1, transport1 = projected_field(b1, t1, source_paths[5], active1)
        count = args.levels or min(comb(len(active0)+args.final_cutoff, len(active0)),
                                  32 if len(active0) == 1 else 240)
        if args.initial_local_state is not None:
            if args.local_state_qualification is None:
                raise ValueError('local initial state requires its numerical qualification report')
            qualification = json.loads(args.local_state_qualification.read_text())
            fingerprint = hashlib.sha256(f1.cubic_cm.tobytes()+f1.quartic_cm.tobytes()+f1.frequencies_cm.tobytes()).hexdigest()
            if (not qualification['local_state_numerical_controls_passed']
                    or qualification['field_sha256'] != fingerprint
                    or qualification['active_t1_modes_1based'] != (active1+1).tolist()
                    or args.initial_local_state.name not in qualification['accepted_local_state_files']):
                raise ValueError('local initial state qualification does not match the active field')
            evidence = next(c for c in qualification['cases'] if c['file']==args.initial_local_state.name)
            if hashlib.sha256(args.initial_local_state.read_bytes()).hexdigest() != evidence['state_sha256']:
                raise ValueError('local initial state checksum differs from the qualified file')
            with np.load(args.initial_local_state, allow_pickle=False) as data:
                if str(data['field_sha256']) != fingerprint:
                    raise ValueError('cached local state field checksum mismatch')
                local = FiniteVibrationalStates(data['basis'], data['energies_cm'], data['eigenvectors'],
                    data['frequencies_cm'], json.loads(str(data['diagnostics_json'])))
        else:
            if args.local_state_qualification is not None:
                raise ValueError('local state qualification supplied without a local state')
            local = solve_quartic_variational(f1, maximum_total_quanta=args.initial_cutoff, level_count=1)
        if args.initial_projection_cutoff is not None:
            if args.initial_local_state is None:
                raise ValueError('a saved qualified local state is required for a reduced projection')
            local = truncate_local_ground_state_projection(local, args.initial_projection_cutoff)
        initial = embed_variational_states(local, t1.harmonic_frequencies_cm, active1)
        final_fingerprint = hashlib.sha256(f0.cubic_cm.tobytes()+f0.quartic_cm.tobytes()+f0.frequencies_cm.tobytes()).hexdigest()
        if args.final_state is not None:
            with np.load(args.final_state, allow_pickle=False) as data:
                if str(data['field_sha256']) != final_fingerprint:
                    raise ValueError('cached final state field checksum mismatch')
                final_local = FiniteVibrationalStates(data['basis'], data['energies_cm'], data['eigenvectors'],
                    data['frequencies_cm'], json.loads(str(data['diagnostics_json'])))
            info = final_local.diagnostics
            if (info['maximum_total_quanta'] != args.final_cutoff
                    or info['maximum_harmonic_energy_cm'] != args.final_energy_cutoff
                    or len(final_local.energies_cm) != count):
                raise ValueError('cached final basis/level controls mismatch')
        else:
            final_local = solve_quartic_variational(f0, maximum_total_quanta=args.final_cutoff, level_count=count,
                maximum_harmonic_energy_cm=args.final_energy_cutoff,
                maximum_states=args.maximum_states,
                maximum_dense_bytes=args.maximum_dense_mib*1024**2, workers=args.workers,
                real_arithmetic=args.real_arithmetic)
        if args.save_final_state is not None:
            if args.save_final_state.exists():
                raise ValueError('refusing to overwrite a saved final state')
            saved_vectors = (final_local.eigenvectors.real if not np.any(final_local.eigenvectors.imag)
                             else final_local.eigenvectors)
            np.savez_compressed(args.save_final_state, basis=final_local.basis, energies_cm=final_local.energies_cm,
                eigenvectors=saved_vectors, frequencies_cm=final_local.frequencies_cm,
                diagnostics_json=np.array(json.dumps(json_safe(final_local.diagnostics))),
                field_sha256=np.array(final_fingerprint))
        final = embed_variational_states(final_local, s0.harmonic_frequencies_cm, active0)
        coupling = [46.6/CM_PER_HARTREE, 0, 0]
        sigma = 50/(2*np.sqrt(2*np.log(2)))
        # Compare thresholded and exact kernels on fixed controls, never use
        # these deterministic checks as production importance samples.
        exact = VariationalSpectatorObservable(model, final, initial, coupling,
            gaussian_sigma_cm=sigma, maximum_grid_entries=args.maximum_control_grid_entries,
            cache_gaussian_components=args.cache_gaussian_components,
            maximum_harmonic_pairs=args.maximum_harmonic_pairs)
        truncated = VariationalSpectatorObservable(model, final, initial, coupling,
            gaussian_sigma_cm=sigma, matrix_zero_tolerance=args.matrix_zero_tolerance,
            cache_gaussian_components=args.cache_gaussian_components,
            maximum_harmonic_pairs=args.maximum_harmonic_pairs,
            maximum_grid_entries=args.maximum_grid_entries)
        oriented = model.emission_model()
        largest = int(np.argmax(oriented.final_shift_dimensionless[exact.spectator_modes]**2))
        checks = []
        for n in args.exact_control_quanta:
            state = np.zeros((1, len(exact.spectator_modes)), int)
            state[0, largest] = n
            try:
                e = np.array([exact.anharmonic(state)[0], exact.harmonic(state)[0]])
            except MemoryError as error:
                checks.append(dict(spectator_occupations=state[0].tolist(),
                                   status='control not evaluated', failure=str(error)))
                continue
            a = np.array([truncated.anharmonic(state)[0], truncated.harmonic(state)[0]])
            relative = np.divide(abs(a-e), abs(e), out=np.zeros(2), where=e != 0)
            checks.append(dict(spectator_modes_1based=(exact.spectator_modes+1).tolist(),
                               spectator_occupations=state[0].tolist(),
                               exact_coupling_density=e, thresholded_coupling_density=a,
                               relative_errors=relative,
                               absolute_rate_errors_s_1=abs(a-e)*GOLDEN_RULE_FACTOR))
        print('exact-kernel control maximum absolute rate error:',
              max((float(np.max(c['absolute_rate_errors_s_1'])) for c in checks
                   if 'absolute_rate_errors_s_1' in c), default=None), 's-1', flush=True)
        overlap_checks = []
        for n in (0, 2):
            state = np.zeros(len(exact.spectator_modes), int)
            state[np.argmin(abs(oriented.final_shift_dimensionless[exact.spectator_modes]))] = n
            try:
                e = exact.kernel.evaluate(exact.spectator_modes, state)
            except MemoryError as error:
                overlap_checks.append(dict(spectator_occupations=state.tolist(),
                    status='control not evaluated', failure=str(error)))
                continue
            a = truncated.kernel.evaluate(exact.spectator_modes, state)
            overlap_checks.append(dict(spectator_occupations=state.tolist(),
                maximum_absolute_amplitude_error=float(np.max(abs(a-e))),
                relative_overlap_frobenius_error=float(np.linalg.norm(a-e)/np.linalg.norm(e))
                    if np.linalg.norm(e) > 0 else None))
        print('exact overlap control maximum amplitude error:',
              max((c['maximum_absolute_amplitude_error'] for c in overlap_checks
                   if 'maximum_absolute_amplitude_error' in c), default=None), flush=True)
        fitted, wide, proposal_evidence = None, None, None
        if args.proposal_from_report is not None:
            pilot = json.loads(args.proposal_from_report.read_text())
            pilot_axes = pilot['diagnostics']['spectator_modes']
            target_axes = truncated.spectator_modes.tolist()
            if not set(target_axes).issubset(pilot_axes) or pilot['importance']['diagnostics']['seed'] == args.seed:
                raise ValueError('external pilot must contain spectator axes and have a different seed')
            proposal_axis_map = [pilot_axes.index(mode) for mode in target_axes]
            fitted = pilot['importance']['estimates']['anharmonic']['weighted_occupation_means']
            if args.proposal_statistic == 'residual':
                estimate = pilot['importance']['estimates']['anharmonic']
                fitted = estimate.get('residual_weighted_occupation_means')
                if fitted is None and estimate.get('residual_mean', 0) > 0:
                    evidence = pilot['known_support_evidence']
                    support_path = Path(evidence['file'])
                    if hashlib.sha256(support_path.read_bytes()).hexdigest() != evidence['sha256']:
                        raise ValueError('pilot support checksum mismatch')
                    with np.load(support_path, allow_pickle=False) as support:
                        moments = support['anharmonic'] @ support['states']
                    fitted = (estimate['mean'] * np.asarray(estimate['weighted_occupation_means'])
                              - moments) / estimate['residual_mean']
                    if np.any(fitted < -1e-10):
                        raise ValueError('invalid reconstructed residual occupation means')
                    fitted = np.maximum(fitted, 0)
            if fitted is None:
                raise ValueError('external pilot has no nonzero observable weights')
            wide = pilot['importance']['diagnostics']['proposal_means']
            fitted = np.asarray(fitted)[proposal_axis_map]
            wide = np.asarray(wide)[proposal_axis_map]
            fitted = fitted * oriented.final_frequencies_cm[truncated.spectator_modes]**args.proposal_frequency_power
            if args.proposal_target_quanta is not None:
                if not np.isfinite(args.proposal_target_quanta) or args.proposal_target_quanta <= 0:
                    raise ValueError('positive finite proposal target quanta required')
                fitted *= args.proposal_target_quanta / fitted.sum()
            proposal_evidence = dict(file=str(args.proposal_from_report),
                sha256=hashlib.sha256(args.proposal_from_report.read_bytes()).hexdigest(),
                pilot_effective_sample_size=pilot['rates']['anharmonic']['effective_sample_size'],
                proposal_statistic=args.proposal_statistic,
                pilot_spectator_axis_subset=pilot_axes != target_axes,
                pilot_samples_used_in_rate=False)
        known_states, known_values, known_key, known_evidence = None, None, None, None
        if args.known_support is not None:
            with np.load(args.known_support, allow_pickle=False) as data:
                known_states = data['states'].copy()
                known_values = {key:data[key].copy() for key in ('anharmonic','harmonic')}
                known_key = str(data['model_key'])
                training_seeds = data['training_seeds'].tolist()
            if args.seed in training_seeds:
                raise ValueError('known support and production must use disjoint seed streams')
            known_evidence = dict(file=str(args.known_support),
                sha256=hashlib.sha256(args.known_support.read_bytes()).hexdigest(),
                training_seeds=training_seeds, frozen_support_size=len(known_states))
        result = variational_spectator_nonradiative_rate(
            model, final, initial, coupling, gaussian_sigma_cm=sigma,
            max_spectator_quanta=args.max_spectator_quanta,
            min_spectator_quanta=args.min_spectator_quanta,
            energy_max_cm=args.energy_max, proposal_energy_tilt_inverse_cm=args.proposal_energy_tilt,
            samples_per_replica=args.samples_per_replica, replicas=args.replicas,
            pilot_rounds=args.pilot_rounds, pilot_samples_per_replica=args.pilot_samples_per_replica,
            seed=args.seed, matrix_zero_tolerance=args.matrix_zero_tolerance,
            cache_gaussian_components=args.cache_gaussian_components,
            persistent_cache_path=args.persistent_cache,
            proposal_means=fitted, defensive_proposal_means=wide,
            defensive_fraction=args.defensive_fraction,
            known_support_states=known_states, known_support_values=known_values,
            known_support_model_key=known_key,
            maximum_harmonic_pairs=args.maximum_harmonic_pairs,
            maximum_grid_entries=args.maximum_grid_entries)
        report = {
            **result, 'status': 'finite active-block and spectator-domain estimate; full rate unqualified',
            'controls': controls, 'active_s0_modes_1based': (active0+1).tolist(),
            'active_t1_modes_1based': (active1+1).tolist(),
            'transport_s0': transport0, 'transport_t1': transport1,
            'initial_solver_diagnostics': initial.diagnostics,
            'final_solver_diagnostics': final.diagnostics,
            'exact_kernel_controls': checks,
            'exact_overlap_controls': overlap_checks,
            'electronic_gap_cm-1': gap, 'SOC_cm-1': 46.6, 'gaussian_FWHM_cm-1': 50.0,
            'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
            'local_initial_state_evidence': None if args.initial_local_state is None else dict(
                state=str(args.initial_local_state), qualification=str(args.local_state_qualification),
                state_sha256=hashlib.sha256(args.initial_local_state.read_bytes()).hexdigest(),
                qualification_sha256=hashlib.sha256(args.local_state_qualification.read_bytes()).hexdigest()),
            'external_proposal_evidence': proposal_evidence,
            'known_support_evidence': known_evidence,
            'final_state_evidence': None if args.final_state is None else dict(
                file=str(args.final_state), sha256=hashlib.sha256(args.final_state.read_bytes()).hexdigest()),
        }
    except (ValueError, MemoryError, FloatingPointError) as error:
        report = dict(status='incomplete; no rate inferred', controls=controls,
                      failure=f'{type(error).__name__}: {error}')
        args.output.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False)+'\n')
        print(report['failure'])
        return 1
    args.output.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False)+'\n')
    for name, rate in result['rates'].items():
        print(name, rate['rate_s_1'], '+/-', rate['standard_error_s_1'], 's-1')
    print('paired anharmonic/harmonic ratio:', result['anharmonic_to_harmonic_ratio'])
    print('saved', args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
