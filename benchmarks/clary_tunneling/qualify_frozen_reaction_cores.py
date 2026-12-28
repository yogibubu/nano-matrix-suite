"""Compare local-core constraints on a frozen complete statistical input.

The input is the dictionary consumed by freeze_reference_sctst_sct's shared
statistical owner, plus a signed product-minus-reactant ground energy. No
PES, electronic, DVR acquisition or statistical resampling is performed.
Per-channel checkpoints permit interruption without repeating completed work.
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
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.reaction_path_core import ReactionAsymmetricCore, PathLengthShearedCore
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_kinetics.quartic_path_core import constant_mass_coordinate
from freeze_reference_sctst_sct import complete_statistics
from compute_hch4_comparison import uniform_probabilities

_WORK = None
NAMES = ['symmetric', 'reaction_energy', 'reaction_energy_and_IRC_geometry']


def oriented_input(d, reactant_side):
    """Orient the spatial representation using the declared chemical endpoint.

    Endothermicity is not an orientation criterion. Scalar action coefficients
    and the statistical measure are invariant under this spatial reflection.
    """
    if reactant_side not in (-1, 1):
        raise ValueError('explicit reactant side -1 or +1 required')
    if reactant_side == -1:
        return dict(d)
    p = d['path']
    path = replace(p, arc_bohr_sqrt_amu=-p.arc_bohr_sqrt_amu[::-1],
                   adiabatic_potential_cm=p.adiabatic_potential_cm[::-1],
                   effective_mass_ratio=p.effective_mass_ratio[::-1],
                   turning_distance_bohr_sqrt_amu=p.turning_distance_bohr_sqrt_amu[::-1],
                   curvature_norm=p.curvature_norm[::-1])
    return dict(d, path=path, values=d['values'][::-1])


def verified_host():
    host = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if host != 'Mac Studio di Vincenzo':
        raise RuntimeError('verified Mac Studio required for numerical production')
    return host


def initialize(input_path, output, subdivisions, energy_nodes, geometry_nodes, allocation):
    global _WORK
    packet = pickle.loads(Path(input_path).read_bytes())
    d = oriented_input(packet['input'], packet['reactant_side'])
    q, qw = np.polynomial.legendre.leggauss(energy_nodes)
    _WORK = dict(d=d, reaction_energy_cm=packet['reaction_energy_cm'], output=Path(output),
                 x=constant_mass_coordinate(d['path']), nodes=(q+1)/2, weights=qw/2,
                 beta=1.438776877/d['T'], subdivisions=subdivisions,
                 geometry_nodes=geometry_nodes, allocation=allocation,
                 scale=np.sqrt(2/kinetic_scale_cm()))


def geometric_core(core, path, allocation, geometry_nodes):
    if allocation == 'equal-energy':
        return PathLengthShearedCore.from_reaction_path(core, path, geometry_nodes=geometry_nodes)
    if allocation != 'lengths':
        raise ValueError('declared geometric allocation required')
    x = constant_mass_coordinate(path)
    return PathLengthShearedCore(core, left_length=-x[0], right_length=x[-1])


def frozen_channel_thermal(grid, potential, nodes, weights, beta, origin, threshold, scale):
    """Integrate the resident transmission with the actual reactant threshold.

    Open quadrature is split at the barrier top; the unit-transmission end is
    analytic. A finite IRC endpoint below the separated reactants never opens
    an energetically closed incident channel.
    """
    top = float(np.max(potential))
    lead = float(max(potential[0], potential[-1]))
    floor = max(lead, threshold)
    end = max(floor, 2*top-lead)
    total = np.exp(-beta*(end-origin))/beta
    edges = np.unique(np.r_[floor, np.clip(top, floor, end), end])
    for left, right in zip(edges[:-1], edges[1:]):
        energy = left+(right-left)*nodes
        probability = uniform_probabilities(grid, potential, energy, scale)
        total += (right-left)*np.sum(weights[:, None]*probability[:, None]
                    *np.exp(-beta[None, :]*(energy[:, None]-origin)), axis=0)
    return total


def one_channel(j):
    w = _WORK
    d = w['d']
    destination = w['output']/'channels'/f'{j:07d}.npz'
    if destination.exists():
        return j
    path = replace(d['path'], adiabatic_potential_cm=d['values'][:, j],
                   allow_endpoint_maximum=d.get('allow_endpoint_maximum', False))
    abc = [float(d[key][j]) for key in ('A', 'B', 'C')]
    asymmetric = ReactionAsymmetricCore(*abc, reaction_energy_cm=w['reaction_energy_cm'])
    cores = [ActionEquivalentEckartCore(*abc), asymmetric,
             geometric_core(asymmetric, path, w['allocation'], w['geometry_nodes'])]
    flux = []
    for core in cores:
        model = SwitchedPathContinuation(path, core)
        edges = np.unique(np.r_[w['x'], 0., -np.array(model.windows[0]), model.windows[1]])
        grid = np.unique(np.r_[edges[-1], (edges[:-1, None] + np.diff(edges)[:, None]
                                         *np.arange(w['subdivisions'])/w['subdivisions']).ravel()])
        flux.append(frozen_channel_thermal(grid, model.potential(grid), w['nodes'], w['weights'],
                                          w['beta'], d['origin'], d['R0'], w['scale']))
    temporary = destination.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, thermal=np.array(flux), occupation=d['states'][j])
    temporary.replace(destination)
    return j


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    return value


def run(args):
    host = verified_host()
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'channels').mkdir(exist_ok=True)
    identity = dict(input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                    driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    subdivisions=args.subdivisions, energy_nodes=args.energy_nodes,
                    geometry_nodes=args.geometry_nodes, allocation=args.allocation)
    target = args.output/'identity.json'
    if target.exists() and json.loads(target.read_text()) != identity:
        raise ValueError('input or numerical identity changed; preserve existing checkpoints')
    target.write_text(json.dumps(identity, indent=2)+'\n')
    initialize(args.input, args.output, args.subdivisions, args.energy_nodes, args.geometry_nodes, args.allocation)
    d = _WORK['d']
    indices = np.flatnonzero(d['keep'])
    # Construction must qualify for every retained occupation before production.
    failures = []
    for j in indices:
        path = replace(d['path'], adiabatic_potential_cm=d['values'][:, j],
                       allow_endpoint_maximum=d.get('allow_endpoint_maximum', False))
        try:
            core = ReactionAsymmetricCore(*[float(d[k][j]) for k in ('A', 'B', 'C')],
                                          reaction_energy_cm=_WORK['reaction_energy_cm'])
            geometric_core(core, path, args.allocation, args.geometry_nodes)
        except ValueError as error:
            failures.append(dict(channel=int(j), occupation=d['states'][j].tolist(), reason=str(error)))
    (args.output/'construction.json').write_text(json.dumps(dict(channels=len(indices), failures=failures), indent=2)+'\n')
    if failures:
        raise ValueError(f'{len(failures)} unqualified geometric allocations; no state omitted')
    if args.construction_only:
        return
    pending = [int(j) for j in indices if not (args.output/'channels'/f'{j:07d}.npz').exists()]
    print(d['case'], 'channels', len(indices), 'pending', len(pending), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.input, args.output, args.subdivisions, args.energy_nodes, args.geometry_nodes, args.allocation)) as pool:
        for count, _ in enumerate(pool.map(one_channel, pending, chunksize=4)):
            if count % 100 == 0:
                print(d['case'], 'completed', count+1, '/', len(pending), flush=True)
    thermal = np.zeros((len(d['states']), len(NAMES), len(d['T'])))
    for j in indices:
        packet = np.load(args.output/'channels'/f'{j:07d}.npz')
        if not np.array_equal(packet['occupation'], d['states'][j]):
            raise ValueError('checkpoint occupation mismatch')
        thermal[j] = packet['thermal']
    result = complete_statistics(d, np.array([d['origin'], d['origin']+10]),
                                 np.zeros((len(d['states']), len(NAMES), 2)),
                                 save_spectra=False, thermal_integrals=thermal)
    result.update(temperatures_K=d['T'], names=NAMES, case=d['case'], units=d['units'],
                  reaction_energy_cm=_WORK['reaction_energy_cm'], compute_host=host,
                  allocation=args.allocation,
                  identity=identity, source_evaluations=0, statistical_inputs_unchanged=True,
                  elapsed_s=time.monotonic()-started)
    (args.output/'rates.json').write_text(json.dumps(serial(result), indent=2)+'\n')
    np.savez_compressed(args.output/'thermal.npz', thermal=thermal)
    print(json.dumps(serial(result['rates'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--subdivisions', type=int, default=8)
    parser.add_argument('--energy-nodes', type=int, default=384)
    parser.add_argument('--geometry-nodes', type=int, default=65)
    parser.add_argument('--allocation', choices=['lengths', 'equal-energy'], default='lengths')
    parser.add_argument('--construction-only', action='store_true')
    run(parser.parse_args())
