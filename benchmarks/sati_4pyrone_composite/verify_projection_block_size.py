#!/usr/bin/env python3
"""Compare unchanged GH rank updates at several block sizes on Oracle."""
import argparse
import json
from pathlib import Path
import resource
import socket
import time

import numpy as np
from scipy.linalg.blas import dsyrk
from scipy.special import roots_hermite
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    with np.load(args.campaign/'controls/S0-E50000/basis.npz') as data:
        basis = data['basis']
    axis, weights = roots_hermite(48)
    poly = np.empty((int(basis.max())+1, 48)); poly[0] = np.pi**(-.25)
    poly[1] = np.sqrt(2)*axis*poly[0]
    for n in range(2, len(poly)):
        poly[n] = np.sqrt(2/n)*axis*poly[n-1]-np.sqrt((n-1)/n)*poly[n-2]
    functions = poly*np.sqrt(weights)
    flat = np.linspace(0, 48**3-1, 2048, dtype=int)
    indices = np.array(np.unravel_index(flat, (48,)*3)).T
    projection = np.ones((len(flat), len(basis)))
    for mode in range(3):
        projection *= functions[basis[:, mode][None, :], indices[:, mode, None]]
    residual = np.load(args.campaign/'mode-convergence-fast/S0-mode08/residual-cache/residual.npy', mmap_mode='r').reshape(-1, 8)
    _, extra_weights = roots_hermite(8)
    collapsed = residual[flat]@(extra_weights/np.sqrt(np.pi))
    results = {str(width): dict(timings=[], maximum_difference_cm=0.) for width in (128, 512, 1024)}
    reference = None
    with threadpool_limits(limits=4):
        for order in ((128, 512, 1024), (1024, 128, 512), (512, 1024, 128)):
            for width in order:
                started = time.perf_counter()
                matrix = np.zeros((len(basis),)*2, order='F')
                for start in range(0, len(flat), width):
                    values = collapsed[start:start+width]
                    block = projection[start:start+width]
                    for sign in (1., -1.):
                        selected = sign*values > 0
                        if not np.any(selected):
                            continue
                        left = np.asfortranarray(block[selected]*np.sqrt(abs(values[selected, None])))
                        matrix = dsyrk(sign, left, beta=1., c=matrix, trans=1, lower=0, overwrite_c=1)
                results[str(width)]['timings'].append(time.perf_counter()-started)
                if reference is None:
                    reference = matrix.copy()
                error = float(np.max(abs(matrix-reference)))
                if error > 1e-8:
                    raise ArithmeticError('Reblocked projection differs')
                results[str(width)]['maximum_difference_cm'] = max(error, results[str(width)]['maximum_difference_cm'])
    for result in results.values():
        result['median_seconds'] = float(np.median(result['timings']))
    report = dict(passed=True, execution_host=socket.gethostname(), memory_gib=128, threads=4,
        basis_size=len(basis), sampled_core_nodes=len(flat), results=results,
        timing_order='128/512/1024, 1024/128/512, 512/1024/128',
        scope='One complete diagonal extra-occupation block at 2048 distributed acquired S0 nodes; not total Hamiltonian or FGR throughput')
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
