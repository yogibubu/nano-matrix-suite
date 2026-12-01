"""Weight existing exact-low/kernel-high rate predictions on a common finite support."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.constants import h, c, k

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.gvpt2_rates import GVPT2RateReference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--exact-quanta', type=int, default=2)
    parser.add_argument('--temperatures', type=float, nargs='+', default=[300, 500, 1000, 1500, 2000, 2500])
    args = parser.parse_args()
    temperatures = np.asarray(args.temperatures)
    if not np.all(np.isfinite(temperatures)) or np.any(temperatures <= 0):
        parser.error('finite positive temperatures required')
    d = args.directory
    out = d/f'hybrid_rates_q{args.exact_quanta}'
    ref = GVPT2RateReference.load(d/'reference.json')
    hybrid = np.load(out/'predictions.npz')
    previous = np.load(d/'transitionwise_rates/predictions.npz')
    base_energy = np.load(d/'conditional_rates/predictions.npz')['predicted_energies']
    a, b = ref.pairs.T
    high = np.where(ref.energies_cm[a] > ref.energies_cm[b], a, b)
    gaps = abs(ref.energies_cm[a]-ref.energies_cm[b])
    exact_pairs, low_states = hybrid['exact_pairs'], hybrid['exact_states']
    rows = []
    for temperature in temperatures:
        beta = h*c*100/(k*temperature)
        weights = np.exp(-beta*(ref.energies_cm-ref.energies_cm.min()))
        weights /= weights.sum()
        contribution = weights[high]*ref.rates_s_inverse
        total_rate = float(contribution.sum())
        total_power = float(np.dot(contribution, gaps))
        values = {}
        for name, rates, energies in (
                ('previous', previous['predicted_rates'], base_energy),
                ('hybrid', hybrid['predicted_rates'], hybrid['energies_cm'])):
            model_weights = np.exp(-beta*(energies-energies.min()))
            model_weights /= model_weights.sum()
            errors = weights[high]*abs(rates-ref.rates_s_inverse)
            values[name] = dict(
                reference_population_weighted_rate_relative_l1=float(errors.sum()/total_rate),
                excluded_high_pairs_error_over_total_reference_rate=float(errors[hybrid['held_out_pairs']].sum()/total_rate),
                self_consistent_mean_rate_relative_difference=float(np.dot(model_weights[high], rates)/total_rate-1))
        rows.append(dict(temperature_K=float(temperature), low_state_population_fraction=float(weights[low_states].sum()),
            exact_low_pair_rate_fraction=float(contribution[exact_pairs].sum()/total_rate),
            exact_low_pair_radiated_power_fraction=float(np.dot(contribution[exact_pairs], gaps[exact_pairs])/total_power),
            reference_mean_listed_rate_s_inverse=total_rate, comparisons=values))
    report = dict(exact_quanta=args.exact_quanta, rows=rows,
        scope='Operational finite-support weighting over all supplied states and listed channels, including calibration. Not independent prediction validation or full thermal/domain convergence. Equilibrium Boltzmann weights do not represent arbitrary nonthermal cascades.')
    (out/'thermal_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
