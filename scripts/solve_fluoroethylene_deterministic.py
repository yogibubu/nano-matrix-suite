"""Checkpointed tensor variational states from the exact native molecular SOP.

The compressed MPO is a variational basis generator. Final molecular
matrix elements must additionally be qualified against the original SOP.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import quimb.tensor as qtn
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.vibrational_dmrg import solve_vibrational_dmrg, TensorTrainSettings


def evaluate_state(operator, state):
    """Contract lazily before truncating, avoiding a product of MPO/MPS bonds."""
    network = operator.apply(state, contract=False)
    image = qtn.tensor_network_1d_compress(network, method='zipup',
               max_bond=max(32, 4*state.max_bond()), cutoff=1e-20,
               cutoff_mode='sum2', optimize='greedy')
    image = image.view_like(state)
    norm = float(np.real(state.overlap(state)))
    energy = float(np.real(state.overlap(image))/norm)
    residual = image.add_MPS(state*(-energy))
    residual.left_canonize()
    value = float(np.linalg.norm(residual[-1].data)/np.sqrt(norm))
    return dict(energy_cm=energy, residual_norm_cm=value,
                allowed_domain_probability=1., residual_image_maximum_bond=image.max_bond())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--bonds', nargs='+', type=int, default=[4, 8, 16, 32, 64])
    a = p.parse_args()
    host = require_compute_host()
    construction = pickle.loads((a.model/'mpo_construction.pkl').read_bytes())
    if construction['next_site'] != 12:
        raise ValueError('Wait for the preserved complete MPO construction')
    operator = qtn.MatrixProductOperator(construction['arrays'], shape='lrud')
    model = pickle.loads((a.model/'modal_operators.pkl').read_bytes())
    level = model['input_id']['levels']
    initial = qtn.MPS_product_state([np.eye(level)[0] for _ in range(12)])
    start = time.monotonic()
    def progress(record):
        if record.get('site') in (0, 10):
            print('LOCAL', json.dumps(record, default=str), flush=True)
    def measure(state):
        t0 = time.monotonic()
        result = evaluate_state(operator, state)
        print('MEASURE', state.max_bond(), result, 'seconds', time.monotonic()-t0, flush=True)
        return result
    result = solve_vibrational_dmrg(operator, initial,
               settings=TensorTrainSettings(bond_dimensions=tuple(a.bonds), sweeps_per_rank=8,
                         warmup_sweeps=2, energy_tolerance_cm=1e-7, residual_tolerance_cm=1e-5,
                         truncation_cutoff=1e-13, ground_local_tolerance=1e-11),
               checkpoint=a.model/'ground.pkl', state_evaluator=measure, local_callback=progress)
    print('GROUND_RESULT', host, result['converged'], result['history'],
          'seconds', time.monotonic()-start, flush=True)


if __name__ == '__main__':
    main()
