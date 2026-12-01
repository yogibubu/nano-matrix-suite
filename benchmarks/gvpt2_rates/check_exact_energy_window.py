"""Attach and check an initial-energy window using saved GVPT2 results only."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity import GVPT2RateReference, HybridQuantumRateModel, with_exact_energy_window
from matrix_sentinel._effective_quantum_wl_cpu import model_energy
from matrix_sentinel.effective_quantum_rewl import _domains, _energy_enclosure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--initial-energy-cm', type=float, required=True)
    parser.add_argument('--half-width-cm', type=float, required=True)
    parser.add_argument('--exact-quanta', type=int, default=2)
    args = parser.parse_args()
    d = args.directory
    reference = GVPT2RateReference.load(d/'reference.json')
    original = HybridQuantumRateModel.load(d/f'hybrid_rates_q{args.exact_quanta}'/'model.json')
    model = with_exact_energy_window(original, reference,
        initial_energy_cm=args.initial_energy_cm, half_width_cm=args.half_width_cm)
    out = d/f'hybrid_rates_q{args.exact_quanta}'/'exact_energy_window'
    out.mkdir(exist_ok=True)
    model.save(out/'model.json')
    model = HybridQuantumRateModel.load(out/'model.json')
    n = reference.occupations
    labels = dict(sectors=reference.sectors, branches=reference.branches)
    energies = model.energies(n, **labels)
    source = abs(reference.energies_cm-args.initial_energy_cm) <= args.half_width_cm
    a, b = reference.pairs.T
    high = np.where(reference.energies_cm[a] >= reference.energies_cm[b], a, b)
    low = np.where(high == a, b, a)
    exact_pairs = source[high]
    selected = source.copy()
    selected[reference.pairs[exact_pairs].ravel()] = True
    rates = model.rates(n[high], n[low], allowed=reference.allowed,
        initial_sectors=tuple(reference.sectors[i] for i in high),
        final_sectors=tuple(reference.sectors[i] for i in low),
        initial_branches=tuple(reference.branches[i] for i in high),
        final_branches=tuple(reference.branches[i] for i in low))
    cats, lo, hi, caps, matrices, moduli, residues, sizes, offsets, counts = _domains(model, None, 1000000, False)
    extension = model.compiled_energy_extension(cats)
    compiled = np.array([model_energy(row, cats.index((s, b)), model.scales,
        np.asarray(model.mode_pairs, np.int64).reshape(-1, 2), model.latent_parameters,
        offsets, model.energy_coefficients_cm, extension)
        for row, s, b in zip(n, reference.sectors, reference.branches)])
    enclosure = _energy_enclosure(model, lo, hi, offsets, extension)
    report = dict(window=model.energy_window,
        exact_window_energy_max_error_cm=float(abs(energies[selected]-reference.energies_cm[selected]).max()),
        exact_window_rate_max_error_s_inverse=float(abs(rates[exact_pairs]-reference.rates_s_inverse[exact_pairs]).max()),
        compiled_energy_max_difference_cm=float(abs(compiled-energies).max()),
        compiled_inside_enclosure=bool(np.all((compiled > enclosure[0]) & (compiled < enclosure[1]))),
        scope='Exact cache and compiled-energy checks only; supplied window data are not prediction-validation cases. Full outgoing inventory completeness is not asserted.')
    if (report['exact_window_energy_max_error_cm'] != 0 or report['exact_window_rate_max_error_s_inverse'] != 0
            or report['compiled_energy_max_difference_cm'] > 1e-8 or not report['compiled_inside_enclosure']):
        raise ArithmeticError('exact energy-window comparison failed')
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
