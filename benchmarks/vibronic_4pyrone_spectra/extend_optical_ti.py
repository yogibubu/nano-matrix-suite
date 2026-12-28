"""Extend a saved optical model with the general checkpointed adaptive TI tool."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, PHASE_PER_CM_FS
from matrix_trinity.vibronic_ti_adaptive import harmonic_vibronic_ti_adaptive
from matrix_trinity.vibronic_workflow import vibronic_json_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=5000000)
    parser.add_argument('--integrals', type=int, default=15000000)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle required')
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output/f'result-budget{args.budget}.json'
    if destination.exists():
        print(destination.read_text(), flush=True)
        return
    source_result = json.loads((args.source/'result.json').read_text())
    with np.load(args.source/'model.npz', allow_pickle=False) as saved:
        model = HarmonicVibronicModel(saved['wi'], saved['wf'], saved['J'],
            saved['shift'], float(saved['gap']), saved['mu'], saved['gradient'])
    checkpoint = args.output/'adaptive-checkpoint.npz'
    started = monotonic()
    last = [started-30.]

    def progress(value):
        if monotonic()-last[0] >= 30.:
            print(json.dumps(dict(elapsed_seconds=monotonic()-started, **value)), flush=True)
            last[0] = monotonic()

    ti = harmonic_vibronic_ti_adaptive(model, kind=source_result['kind'],
        operator='FCHT', target_fraction=.99, maximum_states=args.budget,
        maximum_transitions=args.budget, maximum_integrals=args.integrals,
        workers=args.workers, selection_batch_size=1024, line_format='columns',
        checkpoint_path=checkpoint, resume=checkpoint.exists(),
        checkpoint_interval_seconds=60., progress_callback=progress)
    seconds = monotonic()-started
    columns = ti.pop('line_columns')
    ti.pop('lines', None)
    np.savez_compressed(args.output/f'ti-budget{args.budget}.npz', **columns)
    # Direct diagnostic at a bounded subset of the existing complete TD times.
    # The positive omitted-strength bound controls this difference at every time.
    with np.load(args.source/'td.npz', allow_pickle=False) as td:
        indices = np.unique(np.linspace(0, len(td['times_fs'])-1, 33).astype(int))
        times = td['times_fs'][indices]
        reference = td['correlation'][indices]
    correlation = np.zeros(len(times), complex)
    for start in range(0, len(columns['wavenumber_cm']), 8192):
        stop = start+8192
        correlation += np.exp(-1j*PHASE_PER_CM_FS*times[:, None]
            *columns['wavenumber_cm'][None, start:stop]) @ columns['weighted_strength_au2'][start:stop]
    error = float(np.max(abs(correlation-reference)))
    bound = ti['diagnostics']['omitted_strength_bound_au2']
    if error > bound+1e-9*ti['diagnostics']['strength_sum_rule']['total']:
        raise RuntimeError('TI/TD correlation discrepancy exceeds omitted positive strength')
    np.savez_compressed(args.output/f'comparison-budget{args.budget}.npz',
        times_fs=times, ti_correlation=correlation, td_correlation=reference)
    report = dict(host=socket.getfqdn(), source=str(args.source),
        source_model_sha256=hashlib.sha256((args.source/'model.npz').read_bytes()).hexdigest(),
        initial_result_preserved=True, electronic_and_td_calculations_reused=True,
        initial_selector_checkpoint_available=False, seconds=seconds, ti=ti,
        maximum_sampled_correlation_error_au2=error,
        comparison_time_points=len(times), correlation_error_within_omitted_bound=True,
        renormalized=False)
    destination.write_text(json.dumps(vibronic_json_value(report), indent=2)+'\n')
    print(destination.read_text(), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
