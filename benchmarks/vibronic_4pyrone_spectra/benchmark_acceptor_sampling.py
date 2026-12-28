"""Qualify binary cumulative searches against the saved linear sampler."""
import argparse
import hashlib
import importlib.util
import json
import socket
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import qmc
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from matrix_pdvci.block_quadrature import BlockProductQuadrature


def large_checkpoint_check(root):
    folder = root/'selected-coupled-acceptors/k1187-q64'
    with np.load(folder/'prepared.npz') as p: data = {k:p[k] for k in p.files}
    model = BlockProductQuadrature([data[f'functions_{i}'] for i in range(25)],data['rows'])
    with np.load(folder/'p20-s20261112-residual.npz') as p:
        saved,residual = p['indices'],p['residual']
    draws = qmc.Sobol(model.uniform_dimensions,scramble=True,seed=20261112).random_base2(20)
    start = perf_counter(); indices = model.sample(draws); sampling_seconds = perf_counter()-start
    if not np.array_equal(indices,saved): raise ArithmeticError('million-point checkpoint changed')
    start = perf_counter(); correction,gram = model.project(indices,residual,workers=16)
    projection_seconds = perf_counter()-start
    matrix = np.diag(data['diagonal'])+data['mixed']+correction
    start = perf_counter(); energies,vectors = eigh(matrix,check_finite=False)
    diagonalization_seconds = perf_counter()-start
    with np.load(folder/'p20-s20261112.npz') as p:
        energy_difference = float(np.max(abs(energies-p['energies'])))
    if energy_difference > 1e-7: raise ArithmeticError('cached native Hamiltonian eigenvalues changed')
    result = dict(samples=len(indices),products=len(data['rows']),sampling_seconds=sampling_seconds,
        projection_seconds=projection_seconds,diagonalization_seconds=diagonalization_seconds,
        sampled_indices_identical=True,maximum_eigenvalue_difference_cm=energy_difference,
        scope='replay on cached native residual; excludes potential evaluation, input/output and preparation',
        full_molecular_rate_converged=False)
    print(json.dumps(result),flush=True)
    return result


def potential_batch_check(root):
    from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
    from matrix_architect.native_pic_field import load_native_pic_field
    from matrix_gf.harmonic import CM_PER_HARTREE
    field=Path('/local/scratch/home/enzo/matrix_jobs/sati_native_zaff4_repair_20261023/zaff4-final-refinement1/paper-models/S0/native-field.json')
    meta=json.loads((root/'preparation.json').read_text())
    if hashlib.sha256(field.read_bytes()).hexdigest()!=meta['field_hashes']['S0']:raise ValueError('frozen field changed')
    plan=CompiledNativeEnergyPlan(load_native_pic_field(field));z=np.load(root/'common-native-cuts.npz')
    ref=json.loads((root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    core=np.array(ref['modes_1based'])-1;bath=np.setdiff1d(np.arange(27),core)
    folder=root/'selected-coupled-acceptors/k1187-q64'
    with np.load(folder/'prepared.npz') as p: a,b=p['core_axis'],p['bath_axis']
    with np.load(folder/'p16-s20261112-residual.npz') as p: ids=p['indices'][:8192]
    q=np.zeros((len(ids),27));q[:,core]=a[np.array(np.unravel_index(ids[:,-1],(64,)*3)).T]
    q[:,bath]=b[ids[:,:24]]
    midpoint=sum(-np.linalg.solve(z[s+'_kq_cm'],z[s+'_linear_cm']) for s in ('S0','T1'))/2
    geometry=z['reference_angstrom']+np.einsum('pm,mac->pac',q+midpoint,z['displacement_angstrom'])
    plan.energies(geometry[:128],workers=8)
    times={};values={}
    for batch,workers in [(2048,8),(8192,16)]:
        name=f'batch{batch}-workers{workers}';elapsed=[]
        for repeat in range(3):
            started=perf_counter()
            values[name]=np.concatenate([plan.energies(geometry[start:start+batch],workers=workers)
                                        for start in range(0,len(geometry),batch)])
            elapsed.append(perf_counter()-started)
        times[name]=elapsed
    error=float(np.max(abs(values['batch2048-workers8']-values['batch8192-workers16']))*CM_PER_HARTREE)
    if error>1e-8:raise ArithmeticError('potential batching changed native energies')
    return dict(geometries=len(ids),seconds=times,maximum_difference_cm=error,
                scope='full native potential evaluation only, identical geometries and frozen field')


def run(root,large_only=False):
    report_path = root/'selected-coupled-acceptors/sampling-optimization.json'
    if large_only:
        report = json.loads(report_path.read_text())
        if 'million_point_replay' not in report: report['million_point_replay'] = large_checkpoint_check(root)
        report['potential_batching'] = potential_batch_check(root)
        report_path.write_text(json.dumps(report,indent=2)+'\n'); return
    reference = root/'block_quadrature_before_sampling.py'
    spec = importlib.util.spec_from_file_location('matrix_pdvci._linear_sampler_reference', reference)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    folder = root/'selected-coupled-acceptors/k1187-q64'
    with np.load(folder/'prepared.npz') as p:
        tables = [p[f'functions_{i}'] for i in range(25)]; rows = p['rows']
    reports = []
    for tensor in (False, True):
        shapes = [(255,)]*24+[(64,)*3] if tensor else None
        models = dict(linear=module.BlockProductQuadrature(tables, rows, grid_shapes=shapes),
                      binary=BlockProductQuadrature(tables, rows, grid_shapes=shapes))
        draws = qmc.Sobol(models['binary'].uniform_dimensions, scramble=True, seed=20261112).random_base2(16)
        timings = {}; results = {}
        for name, model in models.items():
            model.sample(draws[:128])
            elapsed = []
            for repeat in range(3):
                start = perf_counter(); results[name] = model.sample(draws)
                elapsed.append(perf_counter()-start)
            timings[name] = elapsed
        if not np.array_equal(results['linear'], results['binary']):
            raise ArithmeticError('binary lookup changed sampled nodes')
        saved = root/('selected-coupled-acceptors/k1187-q64'+('-tensor' if tensor else ''))/'p16-s20261112-residual.npz'
        with np.load(saved) as p:
            if not np.array_equal(p['indices'], results['binary']):
                raise ArithmeticError('binary sampler differs from production checkpoint')
        reports.append(dict(tensor_conditional_core_sampling=tensor, products=len(rows), samples=len(draws),
            seconds=timings, median_speedup=float(np.median(timings['linear'])/np.median(timings['binary'])),
            sampled_indices_identical=True, production_checkpoint_identical=True))
        print(json.dumps(reports[-1]), flush=True)
    report = dict(host=socket.getfqdn(), reference_commit='2a777637',
        reference_file_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
        scope='sampling only; same uniforms, tables and joint distribution; no model or point changes', runs=reports)
    report_path.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--large-check-only',action='store_true')
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle compute host required')
    with threadpool_limits(16): run(args.root,args.large_check_only)
