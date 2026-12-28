"""Paired core comparison over a full coupled frozen occupation trace.

Reuse coercive HDC energies, native channel transmission and fitted LAM levels.
Positive unit-transmission bounds limit omitted SAM and LAM work explicitly.
Every completed state is checkpointed; no PES or electronic evaluator exists.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
from matrix_sentinel.occupation_regularization import radial_tangent_energies
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.reaction_path_core import ReactionAsymmetricCore, PathLengthShearedCore
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_kinetics.quartic_path_core import constant_mass_coordinate
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
from qualify_frozen_reaction_cores import frozen_channel_thermal, serial
from compute_hch4_comparison import _grid

_WORK = None
NAMES = ['SCT', 'symmetric', 'constrained']


def polynomial(n, coefficients):
    e0, nu, x = coefficients
    return e0+n@nu+(n*(n-1))@np.diag(x)+.5*np.einsum('bi,ij,bj->b', n, x-np.diag(np.diag(x)), n)


def initialize(input_path, output, subdivisions, energy_nodes):
    global _WORK
    p = pickle.loads(Path(input_path).read_bytes())
    q, qw = np.polynomial.legendre.leggauss(energy_nodes)
    x = constant_mass_coordinate(p['path'])
    _WORK = dict(p=p, output=Path(output), nodes=(q+1)/2, weights=qw/2,
                 beta=1.438776877/p['T'], subdivisions=subdivisions, x=x,
                 grid=_grid(np.r_[x, 0.], subdivisions), scale=np.sqrt(2/kinetic_scale_cm()))


def state_values(p, state):
    n = np.asarray(state, np.int64)[None, :]
    energy = radial_tangent_energies(n, p['nu'], p['x_matrix'], eta=p['eta'])[0]
    raw = polynomial(n, (0., p['nu'], p['x_matrix']))[0]
    values = np.array([radial_tangent_energies(n, nu, x, eta=p['eta'])[0]
                       for nu, x in zip(p['path_nu'], p['path_x'])])+p['ground_values']
    return energy, raw, values


def one_state(index):
    w = _WORK
    p = w['p']
    target = w['output']/'states'/f'{index:07d}.npz'
    if target.exists():
        return index
    state = p['states'][index]
    energy, raw, values = state_values(p, state)
    n = state[None, :]
    A = p['saddle_zero']+energy
    B, C = [float(polynomial(n, p[key])[0]) for key in ('B_polynomial', 'C_polynomial')]
    fallback = B <= 0 or C <= 0 or abs(energy-raw) > 1e-7
    levels = p['LAM_levels']
    saddle = int(np.argmin(abs(w['x'])))
    all_values = values[:, None]+levels-levels[saddle, 0]
    floors = np.maximum(np.maximum(all_values[0], all_values[-1]), p['R0'])
    upper = np.exp(-w['beta'][None, :]*(floors[:, None]-p['origin']))/w['beta']
    remaining = np.cumsum(upper[::-1], axis=0)[::-1]
    total = np.zeros((len(NAMES), len(p['T'])))
    rest = remaining[0]
    prepared = []
    if not fallback:
        initial = replace(p['path'], adiabatic_potential_cm=all_values[:, 0], allow_endpoint_maximum=True)
        abc = (A, B, C)
        asymmetric = ReactionAsymmetricCore(*abc, reaction_energy_cm=p['reaction_energy_cm'])
        constrained = PathLengthShearedCore(asymmetric, left_length=-w['x'][0], right_length=w['x'][-1])
        for core in (ActionEquivalentEckartCore(*abc), constrained):
            model = SwitchedPathContinuation(initial, core)
            grid = _grid(np.r_[w['x'], 0., -np.array(model.windows[0]), model.windows[1]], w['subdivisions'])
            prepared.append(model.prepare_potential(grid))
    for j in range(levels.shape[1]):
        v = all_values[:, j]
        source_interpolator = PchipInterpolator(w['x'], v)
        source = source_interpolator(w['grid'])
        flux = frozen_channel_thermal(w['grid'], source, w['nodes'], w['weights'],
                    w['beta'], p['origin'], p['R0'], w['scale'])
        total[0] += flux
        if fallback:
            total[1:] += flux
        else:
            for method, prepared_core in enumerate(prepared, 1):
                grid = prepared_core.grid
                potential = prepared_core.combine_source_samples(source_interpolator(grid),
                    core_energy_shift_cm=float(levels[saddle, j]-levels[saddle, 0]))
                total[method] += frozen_channel_thermal(grid, potential, w['nodes'], w['weights'],
                    w['beta'], p['origin'], p['R0'], w['scale'])
        rest = remaining[j+1] if j+1 < len(remaining) else np.zeros(len(p['T']))
        if np.all(rest < p['LAM_tolerance']*np.min(total, axis=0)):
            break
    temporary = target.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, occupation=state, thermal=total/p['LAM_symmetry'],
                        omitted_LAM_upper=rest/p['LAM_symmetry'], LAM_channels=j+1, SCT_fallback=fallback)
    temporary.replace(target)
    return index


def collect(indices):
    w = _WORK
    p = w['p']
    flux = np.zeros((p['weights'].shape[1], len(NAMES), len(p['T'])))
    bound = np.zeros((p['weights'].shape[1], len(p['T'])))
    for i in indices:
        a = np.load(w['output']/'states'/f'{i:07d}.npz')
        if not np.array_equal(a['occupation'], p['states'][i]):
            raise ValueError('occupation checkpoint mismatch')
        flux += p['weights'][i, :, None, None]*a['thermal'][None, :, :]
        bound += p['weights'][i, :, None]*a['omitted_LAM_upper'][None, :]
    return flux*p['rate_factor'], bound*p['rate_factor']


def execute(indices, args):
    jobs = [int(i) for i in indices if not (args.output/'states'/f'{i:07d}.npz').exists()]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
          initargs=(args.input, args.output, args.subdivisions, args.energy_nodes)) as pool:
        for count, _ in enumerate(pool.map(one_state, jobs, chunksize=4)):
            if count % 100 == 0:
                print('STATES', count+1, '/', len(jobs), flush=True)


def omission_bounds(p, indices, beta, chunk=1024):
    """Positive channel bounds need only endpoint fields, evaluated in blocks."""
    out = np.empty((len(indices), len(beta)))
    center = int(np.argmin(abs(p['path'].arc_bohr_sqrt_amu)))
    levels = p['LAM_levels'][[0, -1]]-p['LAM_levels'][center, 0]
    for start in range(0, len(indices), chunk):
        ids = indices[start:start+chunk]
        states = p['states'][ids]
        values = np.stack([radial_tangent_energies(states, p['path_nu'][j], p['path_x'][j],
                          eta=p['eta'])+p['ground_values'][j] for j in (0, -1)])
        floors = np.maximum(np.max(values[:, :, None]+levels[:, None, :], axis=0), p['R0'])
        flux = np.exp(-beta[None, None, :]*(floors[:, :, None]-p['origin'])).sum(axis=1)
        flux /= beta*p['LAM_symmetry']
        out[start:start+len(ids)] = p['weights'][ids].max(axis=1)[:, None]*flux*p['rate_factor']
    return out*(1+1e-12)


def run(args):
    host = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if host != 'Mac Studio di Vincenzo':
        raise RuntimeError('verified Mac Studio required')
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'states').mkdir(exist_ok=True)
    identity = dict(input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                    driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    subdivisions=args.subdivisions, energy_nodes=args.energy_nodes,
                    SAM_bound_tolerance=args.SAM_bound_tolerance)
    target = args.output/'identity.json'
    if target.exists() and json.loads(target.read_text()) != identity:
        raise ValueError('preserved full occupation trace identity changed')
    target.write_text(json.dumps(identity, indent=2)+'\n')
    initialize(args.input, args.output, args.subdivisions, args.energy_nodes)
    p = _WORK['p']
    exact = np.flatnonzero(p['exact_low_band'])
    execute(exact, args)
    low, _ = collect(exact)
    lower = np.min(low, axis=(0, 1))
    if np.any(lower <= 0):
        raise ValueError('positive exact-band lower rate required for bounded pruning')
    others = np.flatnonzero(~p['exact_low_band'])
    upper = omission_bounds(p, others, _WORK['beta'])
    order = np.argsort(np.max(upper/lower[None, :], axis=1))
    cumulative = np.cumsum(upper[order], axis=0)
    count = int(np.sum(np.all(cumulative <= args.SAM_bound_tolerance*lower[None, :], axis=1)))
    omitted = others[order[:count]]
    retained = others[order[count:]]
    omitted_bound = np.zeros(len(p['T'])) if count == 0 else cumulative[count-1]
    print('EXACT', len(exact), 'RETAINED', len(retained), 'BOUNDED_OMITTED', count, flush=True)
    np.savez_compressed(args.output/'selection.npz', exact=exact, retained=retained, omitted=omitted,
                        omitted_rate_upper=omitted_bound, exact_rate_lower=lower)
    execute(retained, args)
    replicas, lam_bound = collect(np.r_[exact, retained])
    rates = replicas.mean(axis=0)
    result = dict(temperatures_K=p['T'], methods=NAMES, rates=rates, replica_rates=replicas,
        sampling_relative_standard_error=replicas.std(axis=0, ddof=1)/np.sqrt(len(replicas))/rates,
        omitted_SAM_rate_upper=omitted_bound, omitted_SAM_relative_upper=omitted_bound/rates,
        omitted_LAM_relative_upper=lam_bound.max(axis=0)/rates,
        reaction_energy_cm=p['reaction_energy_cm'], energy_constraint_source=p['energy_constraint_source'],
        exact_band_states=len(exact), retained_sampled_states=len(retained), omitted_sampled_states=len(omitted),
        all_mixed_occupation_terms_retained=True, new_source_evaluations=0, compute_host=host,
        elapsed_s=time.monotonic()-start, identity=identity)
    (args.output/'rates.json').write_text(json.dumps(serial(result), indent=2)+'\n')
    print('RATES', rates.tolist(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--subdivisions', type=int, default=8)
    p.add_argument('--energy-nodes', type=int, default=384)
    p.add_argument('--SAM-bound-tolerance', type=float, default=.0005)
    run(p.parse_args())
