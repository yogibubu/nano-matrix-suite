"""Compare algebraic REWL with direct sums over an existing resolved reference."""
from pathlib import Path
import argparse
import json
import sys
from time import perf_counter

import numpy as np
from scipy.constants import c, h, k
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.gvpt2_rate_model import EffectiveQuantumRateModel
from matrix_trinity.gvpt2_rates import GVPT2RateReference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--temperatures', type=float, nargs='+', default=[1500., 2000., 2500.])
    args = p.parse_args()
    directory = args.directory
    model = EffectiveQuantumRateModel.load(directory/'model.json')
    reference = GVPT2RateReference.load(directory/'reference.json')
    n, pairs = reference.occupations, reference.pairs
    beta = h*c*100/(k*np.asarray(args.temperatures))
    energy = model.energies(n)
    left, right = pairs.T
    rates = model.rates(n[left], n[right], allowed=reference.allowed)
    totals = np.bincount(left, weights=rates, minlength=len(n))
    reference_totals = np.bincount(left, weights=reference.rates_s_inverse, minlength=len(n))
    exact_weights = np.exp(-energy[:, None]*beta)
    reference_weights = np.exp(-reference.energies_cm[:, None]*beta)
    exact_q, reference_q = exact_weights.sum(axis=0), reference_weights.sum(axis=0)
    exact_mean_a = np.sum(exact_weights*totals[:, None], axis=0)/exact_q
    reference_mean_a = np.sum(reference_weights*reference_totals[:, None], axis=0)/reference_q

    def channels(occupations, *, sectors, branches):
        total = np.zeros(len(occupations))
        for mode in range(occupations.shape[1]):
            mask = occupations[:, mode] > 0
            final = occupations.copy()
            final[mask, mode] -= 1
            total += model.rates(occupations, final, allowed=mask,
                initial_sectors=sectors, final_sectors=sectors,
                initial_branches=branches, final_branches=branches)
        energies = model.energies(occupations, sectors=sectors, branches=branches)
        return np.exp(-energies[:, None]*beta)*total[:, None]

    controls = dict(inverse_temperatures=beta, energy_bins=4096, ladders=8,
        adaptation_steps=2000000, measurement_steps=1048576, burn_in_steps=16384,
        block_steps=512, target_log_modification_factor=1e-4,
        partition_relative_standard_error=.02, seed=91217,
        observables={'boltzmann_weighted_one_quantum_rate': channels})
    checkpoint_path = directory/'sampler_checkpoint.npz'
    if checkpoint_path.exists():
        payload = np.load(checkpoint_path, allow_pickle=True)
        controls['resume'] = payload['checkpoint'].item()
        print('Resuming saved sampler checkpoint', flush=True)
    start = perf_counter()
    result = model.sample_wang_landau(**controls)
    np.savez_compressed(checkpoint_path, checkpoint=np.array(result.checkpoint, object))
    if result.diagnostics['total_domain_states'] != len(n):
        raise ValueError('reference table does not cover the sampled domain')
    properties = result.microcanonical_properties.get('boltzmann_weighted_one_quantum_rate')
    sampled_mean_a = None
    if properties is not None:
        populated = properties['sample_count'] > 0
        if np.any((result.density_of_states > 0) & ~populated):
            raise ValueError('insufficient snapshot coverage of populated energy cells')
        sampled_mean_a = (np.sum(result.density_of_states[populated, None]*
            properties['mean'][populated].real, axis=0)/result.partition_sums)
    rows = [dict(temperature_K=float(t), exact_model_partition=float(eq),
        sampled_model_partition=float(sq), partition_relative_error=float(sq/eq-1),
        partition_relative_standard_error=float(se/sq),
        gvpt2_partition=float(rq), model_vs_gvpt2_partition_relative_error=float(eq/rq-1),
        exact_model_mean_subset_rate_s_inverse=float(ea),
        sampled_mean_subset_rate_s_inverse=None if sampled_mean_a is None else float(sampled_mean_a[i]),
        rate_sampling_relative_error=None if sampled_mean_a is None else float(sampled_mean_a[i]/ea-1),
        exact_gvpt2_mean_subset_rate_s_inverse=float(ra),
        model_vs_gvpt2_mean_subset_rate_relative_error=float(ea/ra-1))
        for i, (t, eq, sq, se, rq, ea, ra) in enumerate(zip(args.temperatures, exact_q,
            result.partition_sums, result.partition_standard_error, reference_q, exact_mean_a, reference_mean_a))]
    def encode(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    regression = dict(
        sampler_converged=bool(result.diagnostics['converged']),
        partition_agrees=all(abs(row['partition_relative_error']) <=
            max(.01, 3*row['partition_relative_standard_error']) for row in rows),
        selected_rates_agree=sampled_mean_a is not None and
            all(abs(row['rate_sampling_relative_error']) < .02 for row in rows))
    (directory/'sampling_report.json').write_text(json.dumps(dict(rows=rows, regression=regression,
        diagnostics=result.diagnostics, elapsed_seconds=perf_counter()-start,
        scope='Finite four-quanta domain; subset one-quantum rates, not full thermal or radiative completeness'),
        indent=2, allow_nan=False, default=encode)+'\n')
    print(json.dumps(rows, indent=2), flush=True)
    print('Sampling', result.diagnostics['converged'], round(perf_counter()-start, 2), 's', flush=True)
    if not all(regression.values()):
        raise ArithmeticError('finite-domain sampling regression failed; checkpoint retained')


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
