"""Compare shared and direct modal products on identical saved Oracle draws."""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_pdvci.block_quadrature import BlockProductQuadrature


def core_cache_check(root):
    from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
    from matrix_architect.native_pic_field import load_native_pic_field
    from matrix_gf.harmonic import CM_PER_HARTREE
    field = Path('/local/scratch/home/enzo/matrix_jobs/sati_native_zaff4_repair_20261023/zaff4-final-refinement1/paper-models/S0/native-field.json')
    meta = json.loads((root/'preparation.json').read_text())
    if hashlib.sha256(field.read_bytes()).hexdigest() != meta['field_hashes']['S0']:
        raise ValueError('frozen field changed')
    plan = CompiledNativeEnergyPlan(load_native_pic_field(field))
    z = np.load(root/'common-native-cuts.npz')
    ref = json.loads((root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    core = np.array(ref['modes_1based'])-1
    midpoint = sum(-np.linalg.solve(z[s+'_kq_cm'], z[s+'_linear_cm']) for s in ('S0','T1'))/2
    xyz = z['reference_angstrom']+np.einsum('m,mac->ac', midpoint, z['displacement_angstrom'])
    folder = root/'selected-coupled-acceptors/k1187-q64'
    with np.load(folder/'prepared.npz') as p: axis = p['core_axis']
    with np.load(folder/'p16-s20261112-residual.npz') as p: ids = p['indices'][:8192, -1]
    # Warm the compiled energy evaluator before either measurement.
    plan.energies(xyz[None], workers=8)
    q = np.zeros((len(ids),27)); q[:,core] = axis[np.array(np.unravel_index(ids,(64,)*3)).T]
    full = xyz+np.einsum('pm,mac->pac', q,z['displacement_angstrom'])
    nodes, inverse = np.unique(ids, return_inverse=True)
    compact = axis[np.array(np.unravel_index(nodes,(64,)*3)).T]
    compact_xyz = xyz+np.einsum('pm,mac->pac',compact,z['displacement_angstrom'][core])
    direct_times = []; cached_times = []
    for repeat in range(3):
        started = perf_counter(); direct = plan.energies(full,workers=8)
        direct_times.append(perf_counter()-started)
        started = perf_counter(); cached = plan.energies(compact_xyz,workers=8)[inverse]
        cached_times.append(perf_counter()-started)
    error = float(np.max(abs(direct-cached))*CM_PER_HARTREE)
    if error > 5e-7: raise ArithmeticError('cached core grid changed native potential values')
    return dict(samples=len(ids), unique_core_geometries=len(nodes),
        direct_seconds=direct_times, cold_unique_cache_seconds=cached_times,
        maximum_difference_cm=error,
        scope='core potential evaluation only; warm persistent cache needs no repeat PES evaluation')


def run(root):
    results = []
    for size in (128, 512, 1187):
        folder = root/f'selected-coupled-acceptors/k{size}-q64'
        with np.load(folder/'prepared.npz') as p:
            model = BlockProductQuadrature([p[f'functions_{i}'] for i in range(25)], p['rows'])
        with np.load(folder/'p16-s20261112-residual.npz') as p:
            ids, residual = p['indices'], p['residual']
        plan = model.product_plan
        matrices = {}; times = {}
        for name, selected_plan in [('direct', None), ('shared', plan), ('shared_symmetric', plan)]:
            model.product_plan = selected_plan
            symmetric = name == 'shared_symmetric'
            model.project(ids[:128], residual[:128], workers=16, symmetric_projection=symmetric)
            elapsed = []
            for repeat in range(3):
                start = perf_counter()
                matrix, gram = model.project(ids, residual, workers=16, symmetric_projection=symmetric)
                elapsed.append(perf_counter()-start)
            matrices[name] = matrix, gram
            times[name] = elapsed
        error = max(float(np.max(abs(matrices['direct'][0]-matrices[name][0])))
                    for name in ('shared', 'shared_symmetric'))
        scale = max(float(np.max(abs(matrices['direct'][0]))), 1.)
        if error > 1e-12*scale: raise ArithmeticError('shared modal products changed the projected operator')
        results.append(dict(products=size, samples=len(ids), projection_seconds=times,
            median_speedup=float(np.median(times['direct'])/np.median(times['shared'])),
            symmetric_median_speedup=float(np.median(times['direct'])/np.median(times['shared_symmetric'])),
            maximum_matrix_difference_cm=error,
            maximum_gram_difference=float(np.max(abs(matrices['direct'][1]-matrices['shared'][1]))),
            product_nodes=int(plan[-1]), direct_factor_loads=25*size))
        print(json.dumps(results[-1]), flush=True)
    report = dict(host=socket.getfqdn(), product_workers=16, blas_threads=16,
        scope='individual kernels; identical saved draws and residual, no changed model or sampling',
        runs=results, core_potential_cache=core_cache_check(root))
    (root/'selected-coupled-acceptors/projection-optimization.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle host required')
    with threadpool_limits(16): run(args.root)
