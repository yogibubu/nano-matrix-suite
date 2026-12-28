"""Bounded matched-model experiments; neither changes production TI."""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import get_num_threads, set_num_threads
from threadpoolctl import threadpool_limits
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, harmonic_gaussian_generator, harmonic_strength_sum_rule
from matrix_trinity.vibronic_selection import ConditionalOccupationTree, PackedHermiteCache
from matrix_trinity.vibronic_kernels import transition_amplitudes
from matrix_trinity.gaussian_prefix_selection import GaussianOperatorPrefixMass
from matrix_trinity.gaussian_operator_marginals import gaussian_operator_number_moments
from matrix_trinity.gaussian_loop_hafnian import loop_hafnian_operator_amplitudes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--experiment', choices=['prefix', 'hafnian'], required=True)
    p.add_argument('--line-counts', nargs='+', type=int, default=[32, 128, 512])
    a = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified compute host required')
    a.output.mkdir(parents=True, exist_ok=True)
    target = a.output/(a.experiment+'.json')
    if target.exists():
        print(target.read_text()); return
    z = np.load(a.source/'model.npz')
    model = HarmonicVibronicModel(z['wi'], z['wf'], z['J'], z['shift'], float(z['gap']), z['mu'], z['gradient'])
    g = harmonic_gaussian_generator(model); n = len(model.initial_frequencies_cm)
    total = harmonic_strength_sum_rule(model, 0., operator='FCHT')['total']
    constant = model.transition_dipole_au+g['ht_constant']; h = g['ht_linear']
    report = dict(host=socket.getfqdn(), model_sha256=hashlib.sha256((a.source/'model.npz').read_bytes()).hexdigest(),
        experiment=a.experiment, temperature_K=0., operator='FCHT', production_checkpoint_modified=False,
        total_strength_au2=total, numba_threads=get_num_threads(), blas_threads=1, trials=[])
    def physical(rows):
        cache = PackedHermiteCache(g, h, 2000000, 128)
        ids, exhausted = cache.evaluate(rows)
        if exhausted:
            raise MemoryError('bounded reference cache exhausted')
        out = np.empty((len(rows), 5))
        transition_amplitudes(0, len(rows), rows, ids, cache.values,
                              model.transition_dipole_au, g['ht_constant'], h, out)
        return out
    if a.experiment == 'prefix':
        # Initial vacuum is fixed exactly at T=0; retain all 27 final modes.
        m, r, hh = g['matrix'][n:, n:], g['linear'][n:], h[:, n:]
        moments = gaussian_operator_number_moments(m, r, g['log_ground'], constant, hh)
        order = np.argsort(-moments['mean'], kind='stable')
        prefix = GaussianOperatorPrefixMass(m, r, g['log_ground'], constant, hh, order=order)
        started = perf_counter()
        result = prefix.best_first(maximum_lines=100, maximum_nodes=1000,
                                  maximum_per_mode=12, maximum_seconds=45.)
        rows = np.column_stack([np.zeros_like(result['states']), result.pop('states')])
        strengths = result.pop('strengths')
        if len(rows):
            exact = physical(rows)[:, 4]
            report['maximum_line_strength_error_au2'] = float(max(abs(strengths-exact)))
        else:
            report['maximum_line_strength_error_au2'] = None
        report['prefix'] = {**result, 'emitted_lines': len(rows), 'wall_seconds': perf_counter()-started,
            'mode_order_1based': (order+1).tolist(), 'mass_evaluations': prefix.evaluations}
        # Matched emitted-line budget; a zero-leaf outcome is recorded explicitly.
        count = max(1, len(rows)); start = perf_counter()
        tree = ConditionalOccupationTree(model, 0., 128, count, qi=0, qf=128, maximum_class=n)
        standard_rows = tree.batch(count); exact = physical(standard_rows)
        report['default'] = dict(lines=len(standard_rows), seconds=perf_counter()-start,
                                captured_fraction=float(exact[:, 4].sum()/total))
    else:
        # Warm both kernels explicitly; then fresh caches for every measured run.
        warm = np.zeros((1, 2*n), int); warm[0, n] = 2
        start = perf_counter(); physical(warm)
        report['recurrence_warmup_seconds'] = perf_counter()-start
        start = perf_counter(); loop_hafnian_operator_amplitudes(g['matrix'], g['linear'], g['log_ground'], constant, h, warm)
        report['hafnian_warmup_seconds'] = perf_counter()-start
        for count in a.line_counts:
            tree = ConditionalOccupationTree(model, 0., 128, count, qi=0, qf=128, maximum_class=n)
            rows = tree.batch(count); recurrence_times = []; hafnian_times = []
            for repeat in range(3):
                start = perf_counter(); reference = physical(rows)
                recurrence_times.append(perf_counter()-start)
                start = perf_counter()
                amplitudes = loop_hafnian_operator_amplitudes(g['matrix'], g['linear'], g['log_ground'], constant, h, rows)
                hafnian_times.append(perf_counter()-start)
            error = float(np.max(abs(np.sum(abs(amplitudes)**2, axis=1)-reference[:, 4])))
            if error > 1e-10*total:
                raise ArithmeticError('FC+HT hafnian result fails matched amplitude qualification')
            row = dict(lines=len(rows), maximum_total_quanta=int(rows.sum(axis=1).max()),
                recurrence_seconds=recurrence_times, hafnian_seconds=hafnian_times,
                recurrence_median_seconds=float(np.median(recurrence_times)),
                hafnian_median_seconds=float(np.median(hafnian_times)), maximum_strength_error_au2=error)
            report['trials'].append(row)
            target.write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(row), flush=True)
    target.write_text(json.dumps(report, indent=2)+'\n'); print(target.read_text(), flush=True)


if __name__ == '__main__':
    set_num_threads(1)
    with threadpool_limits(limits=1):
        main()
