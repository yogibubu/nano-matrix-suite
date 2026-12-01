"""Fit calibrated positive rate kernels, then evaluate the unchanged external split."""
from pathlib import Path
import argparse, hashlib, json, sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.gvpt2_rates import GVPT2RateReference
from matrix_trinity.gvpt2_rate_model import EffectiveQuantumRateModel
from matrix_trinity.gvpt2_conditional_rates import fit_conditional_quantum_rates, ConditionalQuantumRateModel
from matrix_trinity.gvpt2_rate_selection import prediction_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    args = p.parse_args()
    d = args.directory
    ref = GVPT2RateReference.load(d/'calibration.json')
    base = EffectiveQuantumRateModel.load(d/'regularized_selection/model.json')
    start = perf_counter()
    model = fit_conditional_quantum_rates(ref, base_model=base)
    out = d/'conditional_rates'
    out.mkdir(exist_ok=True)
    model.save(out/'model.json')
    model = ConditionalQuantumRateModel.load(out/'model.json')
    # The external table is opened only after the fitted artifact is frozen.
    reference = GVPT2RateReference.load(d/'reference.json')
    split = np.load(d/'predictions.npz')
    held, pheld = split['held_out_states'], split['held_out_pairs']
    metrics = dict(calibration=prediction_metrics(model, reference, ~held, ~pheld),
                   held_out=prediction_metrics(model, reference, held, pheld))
    n = reference.occupations
    a, b = reference.pairs.T
    rates = model.rates(n[a], n[b], allowed=reference.allowed)
    np.savez_compressed(out/'predictions.npz', occupations=n, pairs=reference.pairs,
        reference_rates=reference.rates_s_inverse, predicted_rates=rates,
        reference_energies=reference.energies_cm, predicted_energies=model.energies(n),
        held_out_states=held, held_out_pairs=pheld)
    baseline = json.loads((d/'regularized_selection/report.json').read_text())['metrics']['held_out']
    report = dict(schema='matrix.conditional-quantum-rate-development.v1', metrics=metrics,
        comparison_baseline=baseline, diagnostics=model.diagnostics, fit_seconds=perf_counter()-start,
        kernel_diagnostics={key: {k: v for k, v in head.items() if k not in
            ('centers', 'alpha', 'trend', 'trend_columns')} for key, head in model.heads.items()},
        source_sha256={str(p.relative_to(CODE)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), CODE/'packages/matrix-trinity/src/matrix_trinity/gvpt2_conditional_rates.py')},
        scope='Development comparison on the existing outer split; not a fresh blind validation')
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(metrics, indent=2), flush=True)
    print('Fit seconds',round(report['fit_seconds'],3),'likelihood convergence',model.diagnostics['likelihood_converged'],flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
