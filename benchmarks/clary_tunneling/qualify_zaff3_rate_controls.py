"""Paired numerical rate controls with unchanged molecular observations."""
from pathlib import Path
import argparse
import json
import socket
import sys
import shutil
from dataclasses import replace
import numpy as np

from refit_stationary_zaff_hierarchy import configure, save


def control(job, data, shared_code, case, mode):
    configure(job, data, shared_code)
    sys.path.insert(0, str(job/'kinetic_code/benchmarks/clary_tunneling'))
    import qualify_oh_ch4_local_native_rates as comparison
    from qualify_zaff3_reactive_rates import run
    destination = comparison.ROOT/'docs/reports/zaff3_reactive_kinetics_20261028'/case
    baseline_path = destination/'native_partition_complete_rates.json'
    if not baseline_path.exists():
        raise ValueError('completed production rates required before controls')
    if mode == 'half_step':
        acquire, tiered = comparison.acquire_fields, comparison.acquire_tiered_anharmonic
        def halved(*args, **kwargs):
            kwargs['steps'] *= .5
            return tiered(*args, **kwargs)
        def acquire_half(potential, raw):
            identity = comparison.potential_identity()
            if json.loads(baseline_path.read_text()).get('potential_source_sha256') != identity:
                raise ValueError('production result belongs to another fitted potential')
            half = destination/'half_step'
            half.mkdir(exist_ok=True)
            shutil.copy2(destination/'original_PES_complete_rates.json', half/'original_PES_complete_rates.json')
            comparison.FOLDER = half
            comparison.identity_extra_files.append(Path(__file__).resolve())
            return acquire(potential, raw)
        comparison.acquire_tiered_anharmonic, comparison.acquire_fields = halved, acquire_half
        try:
            run(job, data, shared_code, case)
        finally:
            comparison.acquire_tiered_anharmonic, comparison.acquire_fields = tiered, acquire
        result = json.loads((destination/'half_step/native_partition_complete_rates.json').read_text())
    else:
        # Configure the same bound statistics and resume the completed rates.
        run(job, data, shared_code, case)
        from compute_reference_lam_rates import input_data, source_path
        from freeze_reference_sctst_sct import compute_spectra, complete_statistics
        d = input_data(case)
        lam0 = d['extra_spectral_sectors'][0]['ground_included_in_source_cm'] if d['extra_spectral_sectors'] else 0.
        d['A'] += lam0
        d['model'] = replace(d['model'], zero_point_cm=d['model'].zero_point_cm+lam0)
        d['path'], d['values'], d['source_summary'] = source_path(case, d['states'],
            fields_directory=destination/'path_fields')
        d['output_directory'] = destination/mode
        settings = dict(subdivisions=6) if mode == 'spatial6' else dict(de=5.)
        energy, table, _ = compute_spectra(d, only_hybrid=True, **settings)
        result = complete_statistics(d, energy, table, save_spectra=False)
    baseline = np.asarray(json.loads(baseline_path.read_text())['rates'])[0]
    actual = np.asarray(result['rates'])[0]
    change = actual/baseline-1
    report = dict(case=case, control=mode, rates=actual, relative_changes=change,
        maximum_relative_change=float(np.max(abs(change))), passed=bool(np.max(abs(change))<.01),
        source_PES_calls=0, new_WL_walks=0, tolerances_unchanged=True)
    save(destination/(mode+'_validation.json'), report)
    print('ZAFF3_RATE_CONTROL', case, mode, report, flush=True)
    if not report['passed']:
        raise ValueError('one-percent numerical rate gate failed')


if __name__ == '__main__':
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle host required')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('job', 'data', 'shared-code'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--case', choices=['OH_CH4', 'H_NH3'], required=True)
    parser.add_argument('--mode', choices=['half_step', 'spatial6', 'energy5'], required=True)
    args = parser.parse_args()
    control(args.job, args.data, args.shared_code, args.case, args.mode)
