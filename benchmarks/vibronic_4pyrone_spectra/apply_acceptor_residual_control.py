"""Replay saved accepting samples with an independently frozen cubic control.

The full analytic ZAFF residual is retained. The control is integrated exactly
in the selected product basis and subtracted only from the sampled integrand.
"""
import argparse
import hashlib
import json
import socket
import re
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from matrix_pdvci.block_quadrature import BlockProductQuadrature
from matrix_pdvci.residual_control import CubicResidualControl


def run(root, powers, acceptor_label='source-aware'):
    control_path = root/'acceptor-residual-control/degree3-control.npz'
    control_hash = hashlib.sha256(control_path.read_bytes()).hexdigest()
    with np.load(control_path) as p:
        control = CubicResidualControl(**{key: p[key] for key in p.files})
    validation = json.loads((control_path.parent/'validation.json').read_text())
    if validation['pilot_seed'] in (20261112, 20261113):
        raise ValueError('control pilot must be independent of production replicas')
    meta = json.loads((root/'preparation.json').read_text())
    if validation['field_hashes'] != meta['field_hashes']: raise ValueError('control pilot fields differ')
    base_root = root/'selected-coupled-acceptors'
    largest = base_root/f'k2525-q64-{acceptor_label}'
    with np.load(largest/'prepared.npz') as p:
        data = {key: p[key] for key in p.files}
    core = np.array([13, 20, 22]); bath = np.setdiff1d(np.arange(27), core)
    order = np.r_[bath, core]
    reordered = CubicResidualControl(control.center[order], control.scale[order], control.constant,
        control.linear[order], control.quadratic[np.ix_(order, order)], control.cubic[np.ix_(order, order, order)])
    cache = control_path.parent/'selected-control-matrix.npz'
    identity = hashlib.sha256((str(data['identity'])+control_hash).encode()).hexdigest()
    if cache.exists():
        with np.load(cache) as p:
            if str(p['identity']) != identity: raise ValueError('control projection cache changed')
            exact_control = p['matrix']
    else:
        axes = [data['bath_axis'][:, None]]*24
        axes.append(data['core_axis'][np.array(np.unravel_index(np.arange(64**3), (64,)*3)).T])
        started = perf_counter()
        exact_control = reordered.project_blocks([data[f'functions_{i}'] for i in range(25)], axes,
            data['rows'], maximum_workspace_bytes=4*1024**3)
        np.savez_compressed(cache, matrix=exact_control, identity=identity,
                            projection_seconds=perf_counter()-started)
        print(json.dumps(dict(control_projection_seconds=perf_counter()-started)), flush=True)
    full_configurations = data['original_configurations'].copy()
    del data
    for count in (2525, 2211):
        source = base_root/f'k{count}-q64-{acceptor_label}'
        if not source.exists(): continue
        output = base_root/f'k{count}-q64-{acceptor_label}-cubic'; output.mkdir(exist_ok=True)
        with np.load(source/'prepared.npz') as p:
            data = {key: p[key] for key in p.files}
        if not np.array_equal(data['original_configurations'], full_configurations[:count]):
            raise ValueError('control matrix requires identical nested physical product configurations')
        link = output/'prepared.npz'
        if not link.exists(): link.symlink_to(source/'prepared.npz')
        rule = BlockProductQuadrature([data[f'functions_{i}'] for i in range(25)], data['rows'])
        def coordinates(ids):
            q = np.empty((len(ids), 27))
            q[:, bath] = data['bath_axis'][ids[:, :24]]
            q[:, core] = data['core_axis'][np.array(np.unravel_index(ids[:, -1], (64,)*3)).T]
            return q
        for power in powers:
            for seed in (20261112, 20261113):
                destination = output/f'p{power}-s{seed}.npz'
                if destination.exists():
                    old = json.loads(destination.with_suffix('.json').read_text())
                    if old['control_hash'] != control_hash: raise ValueError('saved control differs')
                    continue
                started = perf_counter()
                with np.load(source/f'p{power}-s{seed}-residual.npz') as p:
                    if str(p['identity']) != str(data['identity']): raise ValueError('production sample identity differs')
                    ids, residual = p['indices'], p['residual']
                remaining = residual.copy()
                for start in range(0, len(ids), 8192):
                    remaining[start:start+8192] -= control.values(coordinates(ids[start:start+8192]), workers=16)
                correction, gram = rule.project(ids, remaining, workers=16)
                matrix = np.diag(data['diagonal'])+data['mixed']+exact_control[:count, :count]+correction
                energies, vectors = eigh(matrix, check_finite=False)
                report = dict(host=socket.getfqdn(), field_hashes=meta['field_hashes'], products=count,
                    samples=len(ids),acceptor_label=acceptor_label,
                    sample_power=power, seed=seed, control_hash=control_hash,
                    preparation_identity=str(data['identity']), pilot_seed=validation['pilot_seed'],
                    exact_control_integrated=True, full_native_residual_retained=True,
                    full_molecular_rate_converged=False,
                    original_RMS_cm=float(np.sqrt(np.mean(residual**2))),
                    controlled_RMS_cm=float(np.sqrt(np.mean(remaining**2))),
                    maximum_eigen_residual_cm=float(np.linalg.norm(matrix@vectors-vectors*energies, axis=0).max()),
                    gram_diagonal_range=[float(gram.min()), float(gram.max())], seconds=perf_counter()-started)
                np.savez_compressed(destination, energies=energies, vectors=vectors,
                                    original_configurations=data['original_configurations'])
                destination.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
                print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, required=True)
    p.add_argument('--acceptor-label', default='source-aware')
    p.add_argument('--powers', type=int, nargs='+', default=[18, 20, 21]); args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle compute host required')
    if any(power not in (16, 18, 19, 20, 21) for power in args.powers): raise ValueError('bounded saved sample powers required')
    if re.fullmatch('[a-z0-9-]{1,48}', args.acceptor_label) is None: raise ValueError('bounded accepting-space label required')
    with threadpool_limits(16): run(args.root, args.powers, args.acceptor_label)
