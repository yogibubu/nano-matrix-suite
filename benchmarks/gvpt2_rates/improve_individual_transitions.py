"""Select positive response links using calibration only; assess the fixed outer split."""
from pathlib import Path
import argparse, json, sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.gvpt2_rates import GVPT2RateReference
from matrix_trinity.gvpt2_rate_model import EffectiveQuantumRateModel
from matrix_trinity.gvpt2_conditional_rates import fit_transitionwise_quantum_rates, ConditionalQuantumRateModel
from matrix_trinity.gvpt2_rate_selection import prediction_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    args = p.parse_args()
    d = args.directory
    calibration = GVPT2RateReference.load(d/'calibration.json')
    base = EffectiveQuantumRateModel.load(d/'regularized_selection/model.json')
    start = perf_counter()
    model = fit_transitionwise_quantum_rates(calibration, base_model=base)
    out = d/'transitionwise_rates'
    out.mkdir(exist_ok=True)
    model.save(out/'model.json')
    model = ConditionalQuantumRateModel.load(out/'model.json')
    reference = GVPT2RateReference.load(d/'reference.json')
    split = np.load(d/'predictions.npz')
    held, pheld = split['held_out_states'], split['held_out_pairs']
    metrics = prediction_metrics(model, reference, held, pheld)
    n = reference.occupations
    left, right = reference.pairs.T
    rates = model.rates(n[left], n[right], allowed=reference.allowed)
    old = np.load(d/'conditional_rates/predictions.npz')['predicted_rates']
    comparison = {}
    for name, values in (('previous', old), ('transitionwise', rates)):
        target = reference.rates_s_inverse[pheld]
        error = abs(values[pheld]-target)/np.maximum(target, 1e-12)
        comparison[name] = dict(median_relative_error=float(np.median(error)),
            p90_relative_error=float(np.quantile(error, .9)),
            fraction_within_25_percent=float(np.mean(error < .25)),
            fraction_within_10_percent=float(np.mean(error < .1)),
            mean_symmetric_error=float(np.mean(2*abs(values[pheld]-target)/(values[pheld]+target+1e-12))))
    report = dict(held_out=metrics, individual_transition_comparison=comparison,
        seconds=perf_counter()-start, diagnostics=model.diagnostics,
        scope='Same development split; links chosen on internal calibration folds only')
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(out/'predictions.npz', occupations=n, pairs=reference.pairs,
        reference_rates=reference.rates_s_inverse, predicted_rates=rates, held_out_pairs=pheld)
    print(json.dumps(dict(metrics=metrics, individual=comparison), indent=2), flush=True)
    print('Links', [h.get('link', 'log') for h in model.heads.values()], 'seconds',round(report['seconds'],2),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
