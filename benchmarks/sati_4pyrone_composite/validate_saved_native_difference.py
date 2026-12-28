#!/usr/bin/env python3
"""Independent residual validation of two saved S0 occupation cutoffs.

The existing potentials, matrices, spectra and physical domain are unchanged.
Frozen paired cache entries are summed exactly; only their complement is sampled.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import sqlite3
import sys
import time

import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controls-root', type=Path, required=True)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--lower-control', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--overlay', type=Path, required=True)
    a = p.parse_args()
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    a.output.mkdir(parents=True, exist_ok=False)
    r = a.controls_root
    sys.path[:0] = [str(a.overlay)]+[str(d) for d in (r/'packages').glob('*/src')]
    sys.path.insert(1, str(r/'benchmarks/sati_4pyrone_composite'))
    from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian, SparseSpectatorObservable
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates, embed_variational_states
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
    from matrix_trinity.vibronic_convergence import (
        validate_convergence_protocol, assess_paired_convergence, reserve_convergence_comparison)
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK, T1_FCHK, RESULTS, aligned_model_inputs
    from run_wang_landau_fgr import json_safe
    started = time.monotonic()
    def write(name, value):
        path = a.output/name
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False)+'\n')
        temporary.replace(path)
    protocol_path = r/'convergence-protocol.json'
    protocol = validate_convergence_protocol(json.loads(protocol_path.read_text()))
    infos = [json.loads((d/'hamiltonian.json').read_text()) for d in (a.lower_control, a.control)]
    cap = infos[1]['maximum_extra_quanta']
    if (infos[0]['maximum_extra_quanta'] != cap-1
            or infos[0]['potential_identifier'] != infos[1]['potential_identifier']
            or infos[0]['extra_coordinate_identifier'] != infos[1]['extra_coordinate_identifier']):
        raise ValueError('Same field, same coordinate and successive cutoffs required')
    mode = int(infos[1]['extra_coordinate_identifier'].rsplit(':', 1)[1])
    labels = ['native'+str(cap-1), 'native'+str(cap)]
    caches = [a.control/(label+'.sqlite') for label in labels]
    db = sqlite3.connect('file:'+str(caches[0])+'?mode=ro', uri=True)
    db.execute('attach database ? as paired', ('file:'+str(caches[1])+'?mode=ro',))
    keys = [db.execute('select distinct model from '+schema+'.sparse_spectator_values_v1').fetchall()
            for schema in ('main', 'paired')]
    if any(len(k) != 1 for k in keys):
        raise ValueError('One identified model per cache required')
    records = db.execute('select a.occupations,a.anharmonic,b.anharmonic '
        'from main.sparse_spectator_values_v1 a join paired.sparse_spectator_values_v1 b '
        'on a.occupations=b.occupations').fetchall()
    db.close()
    if not records:
        raise ValueError('Nonempty paired known support required')
    support = np.stack([np.frombuffer(row[0], dtype='<i8') for row in records])
    values = np.array([row[1:] for row in records])
    np.savez_compressed(a.output/'frozen-support.npz', states=support, values=values)
    support_sha = hashlib.sha256((a.output/'frozen-support.npz').read_bytes()).hexdigest()
    s, t = map(read_gaussian_fchk, (S0_FCHK, T1_FCHK))
    rotation, shift, *_ = aligned_model_inputs(s, t)
    gap = json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    model = HarmonicVibronicModel(s.harmonic_frequencies_cm, t.harmonic_frequencies_cm,
        rotation, np.sqrt(t.harmonic_frequencies_cm)*shift, gap, np.zeros(3), np.zeros((3, 27)))
    with np.load(r/'controls/T1-initial.npz') as data:
        initial = FiniteVibrationalStates(data['basis'], data['energies_cm'], data['eigenvectors'],
            data['frequencies_cm'], json.loads(str(data['diagnostics_json'])))
    initial = embed_variational_states(initial, t.harmonic_frequencies_cm, np.array([9, 18, 22]))
    providers = []
    try:
        for i, (directory, info, label) in enumerate(zip((a.lower_control, a.control), infos, labels)):
            with np.load(directory/'basis.npz') as data:
                h = SparseVibrationalHamiltonian(data['basis'], data['frequencies_cm'],
                    load_npz(directory/'native-matrix.npz'), info)
            provider = SparseSpectatorObservable(model, initial, h, np.array([19, 21, 22, mode]),
                [46.6/CM_PER_HARTREE, 0, 0], gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),
                matrix_zero_tolerance=1e-5, workers=4, maximum_harmonic_pairs=25000000,
                maximum_grid_entries=512000000, maximum_moment_grid_entries=8000000,
                cache_gaussian_components=True, prepared_spectrum=load_gaussian_spectrum(directory/(label+'-spectrum')),
                persistent_cache_path=a.output/(label+'.sqlite'))
            providers.append(provider)
            if provider.persistent_model_key != keys[i][0][0]:
                raise ValueError('Saved scalar observable identity differs')
            write('progress.json', dict(stage='loaded saved model', model=label,
                known_support_size=len(support), elapsed_seconds=time.monotonic()-started))
        providers[0].reuse_wavepackets_from(providers[1])
        # Original three-mode pilot transferred only its proposal means. Preserve
        # these exactly; a completed look supplies the same proposal definition.
        training_path = a.control/'basis-validation-look1.json'
        training = json.loads(training_path.read_text())['importance']['diagnostics']
        seed = 64500000+10*(mode+1)+cap
        for p in a.control.glob('basis-validation-look*.json'):
            old_seed = json.loads(p.read_text())['importance']['diagnostics']['seed']
            if old_seed in [seed+100000000*k for k in range(protocol['maximum_looks'])]:
                raise ValueError('Independent validation seeds required')
        reserve_convergence_comparison(r/'validation-ledger.json',
            'frozen-residual:'+str(mode+1)+':'+str(cap)+':'+support_sha, protocol)
        write('request.json', dict(known_support_size=len(support), known_support_sha256=support_sha,
            seed=seed, frozen_before_validation=True, field_sha256=infos[1]['potential_identifier'],
            protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
            source_cache_models=[k[0][0] for k in keys], modules={
                name:hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
                for name in ('matrix_trinity.vibronic_sparse', 'matrix_trinity.vibronic_spectator_rates')}))
        setup_seconds = time.monotonic()-started
        for look, size in enumerate(protocol['samples_per_replica']):
            begin = time.monotonic()
            sample = sample_integer_occupation_paired_difference(providers[0].frequencies_cm,
                np.zeros((len(training['proposal_means']),)*2),
                reference_observable=providers[0].anharmonic, expanded_observable=providers[1].anharmonic,
                known_states=support, known_reference_values=values[:, 0], known_expanded_values=values[:, 1],
                proposal_means=training['proposal_means'], defensive_means=training['defensive_means'],
                defensive_fraction=training['defensive_fraction'], max_total_quanta=45, energy_max_cm=50000.,
                samples_per_replica=size, replicas=protocol['replicas'], batch_size=8,
                seed=seed+100000000*look)
            delta = sample['difference']
            rate = delta['mean']*GOLDEN_RULE_FACTOR
            se = max(delta['standard_error'], delta['iid_standard_error'])*GOLDEN_RULE_FACTOR
            assessment = assess_paired_convergence(rate, se, protocol=protocol, component='basis',
                replicas=protocol['replicas'], independent_validation=True,
                absolute_change_ess=delta['absolute_change_effective_sample_size'],
                maximum_change_fraction=delta['maximum_absolute_change_fraction'])
            report = dict(completed_look=look+1, rate_difference_s_1=rate, standard_error_s_1=se,
                assessment=assessment, importance=sample, setup_seconds=setup_seconds,
                look_seconds=time.monotonic()-begin, elapsed_seconds=time.monotonic()-started,
                known_support_sha256=support_sha, all_mode_rate_converged=False,
                diagnostics=[provider.diagnostics for provider in providers])
            write('validation-look'+str(look+1)+'.json', report)
            print(json.dumps({k:v for k,v in report.items() if k not in ('importance', 'diagnostics')}), flush=True)
            if assessment['decision'] != 'sampling_unresolved':
                break
        write('result.json', dict(report, completed=True))
    finally:
        for provider in providers:
            provider.close()


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
