"""Refit existing calibration data, using internal validation only for selection."""
from pathlib import Path
import argparse
import json
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.gvpt2_rates import GVPT2RateReference
from matrix_trinity.gvpt2_rate_selection import fit_selected_gvpt2_rate_model, prediction_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    args = p.parse_args()
    directory = args.directory
    calibration = GVPT2RateReference.load(directory/'calibration.json')
    start = perf_counter()
    model = fit_selected_gvpt2_rate_model(calibration)
    output = directory/'regularized_selection'
    output.mkdir(exist_ok=True)
    model.save(output/'model.json')
    # Open the outer reference/split only after selecting and freezing the model.
    reference = GVPT2RateReference.load(directory/'reference.json')
    split = np.load(directory/'predictions.npz')
    held = split['held_out_states']
    pair_held = split['held_out_pairs']
    report = dict(metrics={
        'calibration': prediction_metrics(model, reference, ~held, ~pair_held),
        'held_out': prediction_metrics(model, reference, held, pair_held)},
        fit_diagnostics=model.diagnostics, elapsed_seconds=perf_counter()-start)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report['metrics'], indent=2), flush=True)
    print('Selected', model.diagnostics['internal_model_selection']['selected_candidate'],
          'elapsed',round(perf_counter()-start,2),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
