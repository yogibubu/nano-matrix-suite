#!/usr/bin/env python3
"""Oracle timing of exact residual qualification on an acquired native matrix."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import socket
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--module', type=Path, required=True)
    parser.add_argument('--tests', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Run numerical qualification on Oracle')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    sys.path[:0] = [str(p) for p in (args.campaign/'packages').glob('*/src')]
    name = 'matrix_trinity.vibronic_spectral_cache'
    spec = importlib.util.spec_from_file_location(name, args.module)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module; spec.loader.exec_module(module)
    import pytest
    with threadpool_limits(limits=4):
        if pytest.main(['-q', *map(str, args.tests)]):
            raise RuntimeError('Numerical contracts failed')
        parent = args.campaign/'controls/S0-E50000'
        h = SimpleNamespace(matrix_cm=load_npz(parent/'matrix.npz'))
        energies = np.load(parent/'prepared-spectrum/energies_cm.npy', mmap_mode='r')[:512]
        vectors = np.load(parent/'prepared-spectrum/eigenvectors.npy', mmap_mode='r')[:, :512]
        results = {}; timings = {}
        for label, budget in [('sparse', 1), ('adaptive', 128*1024**3)]:
            timings[label] = []
            for _ in range(3):
                started = time.perf_counter()
                results[label] = module._qualify(h, energies, vectors, workers=4,
                                                 maximum_workspace_bytes=budget)
                timings[label].append(time.perf_counter()-started)
    report = dict(passed=True, execution_host=socket.gethostname(), memory_gib=128,
        threads=4, matrix_shape=h.matrix_cm.shape, matrix_nnz=h.matrix_cm.nnz,
        qualified_levels=len(energies), results=results, timings=timings,
        median_speedup=float(np.median(timings['sparse'])/np.median(timings['adaptive'])),
        scope='Residual and full orthogonality checks for first 512 acquired S0 eigenpairs; includes dense conversion; not total spectrum acquisition or FGR throughput',
        source_sha256=hashlib.sha256(args.module.read_bytes()).hexdigest())
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
