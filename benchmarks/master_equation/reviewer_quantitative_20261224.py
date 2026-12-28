"""Checkpointed reviewer tests using frozen inputs and unchanged numerical owners.

Run only on the verified Mac Studio or Oracle. No electronic acquisition,
fit, collision prescription, state-counting algorithm, or solver is changed.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_host():
    if socket.getfqdn().lower() == 'oracle.sns.it':
        return {'fqdn': socket.getfqdn(), 'architecture': platform.machine()}
    if platform.system() == 'Darwin':
        name = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
        if name == 'Mac Studio di Vincenzo' and platform.machine() == 'arm64':
            return {'fqdn': socket.getfqdn(), 'computer_name': name, 'architecture': platform.machine()}
    raise SystemExit('Numerical execution requires verified MAC-STUDIO or Oracle; laptop forbidden')


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + f'.{os.getpid()}.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def setup(args):
    host = verify_host()
    root = args.root.resolve()
    sys.path[:0] = [str(p) for p in sorted((root / 'packages').glob('*/src'))]
    sys.path.insert(0, str(root / 'benchmarks/master_equation'))
    args.output.mkdir(parents=True, exist_ok=True)
    versions = {str(p.relative_to(root)): digest(p) for directory in (
        'packages/matrix-kinetics/src/matrix_kinetics/master_equation',
        'packages/matrix-rovib/src/matrix_rovib',
    ) for p in sorted((root / directory).glob('*.py'))}
    binding = {'host': host, 'driver_sha256': digest(__file__), 'owner_sha256': versions,
               'new_electronic_jobs': 0, 'new_DVR_acquisitions': 0}
    receipt = args.output / 'identity.json'
    if receipt.exists() and json.loads(receipt.read_text()) != binding:
        raise ValueError('Completed output is bound to another implementation; use a new directory')
    write_json(receipt, binding)
    return root


def propagation(root, out):
    import numpy as np
    from scipy.linalg import expm
    from matrix_kinetics.master_equation import evolve
    from matrix_kinetics.master_equation.network import ChemicalMasterEquation
    from compare_mess_molecular_snapshot import prepare_snapshot_problem

    path = root / 'qualification/cn_ethylene_source_20261107/snapshot_300K_0.001atm.dat'
    chemical, bath, sources = prepare_snapshot_problem(path)
    eq = ChemicalMasterEquation(chemical.blocks, chemical.generator + bath,
                               chemical.sink_rates, chemical.temperature_K)
    matrix = eq.generator.toarray()
    maximum_departure = float(max(-np.diag(matrix)))
    # Fixed bounded observations spanning eight orders of dimensionless time.
    times = np.r_[0., np.array([1e-6, 1e-4, .01, 1., 10., 100.]) / maximum_departure]
    initial = np.zeros(eq.size)
    initial[int(np.argmax(np.concatenate([b.energy_cm for b in eq.blocks])))] = 1.
    source = sources[:, 0] / sources[:, 0].sum()
    names = tuple(eq.sink_rates)
    n = eq.size
    augmented = np.zeros((n + len(names) + 1, n + len(names) + 1))
    augmented[:n, :n] = matrix
    augmented[:n, -1] = source
    augmented[n:n + len(names), :n] = np.stack([eq.sink_rates[k] for k in names])
    start = np.r_[initial, np.zeros(len(names)), 1.]
    expected = np.stack([expm(augmented * t) @ start for t in times])
    rows = []
    for method in ('taylor', 'rational'):
        for subdivisions in (1, 2, 4):
            refined = np.unique(np.concatenate([np.linspace(a, b, subdivisions + 1)
                                                for a, b in zip(times[:-1], times[1:])]))
            result = evolve(eq, initial, refined, source=source, method=method)
            ids = np.searchsorted(refined, times)
            actual = np.column_stack([result.populations[ids],
                *[result.integrated_observables[k][ids, 0] for k in names]])
            difference = abs(actual - expected[:, :-1])
            meaningful = abs(expected[:, :-1]) >= 1e-10
            row = {'method': method, 'subdivisions': subdivisions,
                   'maximum_absolute_error': float(difference.max()),
                   'maximum_population_L1_error': float(difference[:, :n].sum(axis=1).max()),
                   'maximum_product_absolute_error': float(difference[:, n:].max()),
                   'maximum_relative_error_above_1e_10': float((difference[meaningful] / abs(expected[:, :-1][meaningful])).max()),
                   'conservation_error': result.maximum_conservation_error,
                   'maximum_linear_residual': result.maximum_linear_residual,
                   'implementation': result.propagation_method,
                   'product_yields': {k: result.integrated_observables[k][ids, 0].tolist() for k in names}}
            row['passed'] = bool(row['maximum_absolute_error'] < 1e-7 and
                                 row['maximum_relative_error_above_1e_10'] < 1e-5 and
                                 row['conservation_error'] < 1e-8)
            rows.append(row)
            print('PROPAGATION', method, subdivisions, row['maximum_absolute_error'], row['passed'], flush=True)
    return {'system': 'archived CN + ethylene, 300 K, 0.001 atm', 'states': n,
            'input_sha256': digest(path), 'times_s': times.tolist(),
            'maximum_departure_s1': maximum_departure,
            'reference': 'independent dense scipy.linalg.expm of the full augmented matrix; no grain grouping',
            'rows': rows, 'passed': all(r['passed'] for r in rows)}


def stiff_propagation(root, out):
    import numpy as np
    from scipy.special import logsumexp
    from matrix_kinetics.master_equation import StateMeasure, MasterEquationBuilder, BathCoupledEquation, ExponentialDownOperator, evolve

    rows = []
    for frequency in (1., 1e6, 1e12, 1e18):
        block = StateMeasure('A', [50., 150., 250.], [100.] * 3, np.log([1., 2., 3.]),
                             'exact uniform-exit reference', ('test states',))
        chemical = MasterEquationBuilder([block], 300.).add_sink('A', 'P', [2.] * 3).build()
        eq = BathCoupledEquation(chemical, [('A', ExponentialDownOperator(block, 300., 80., frequency))])
        logs = block.thermal_log_weights(300.)
        initial = np.exp(logs - logsumexp(logs))
        times = np.array([0., .1, 1., 10.])
        result = evolve(eq, initial, times)
        expected = np.exp(-2 * times[:, None]) * initial
        products = -np.expm1(-2 * times)
        row = dict(collision_frequency_s1=frequency, chemical_loss_s1=2.,
            maximum_population_absolute_error=float(abs(result.populations - expected).max()),
            maximum_product_absolute_error=float(abs(result.integrated_observables['P'][:, 0] - products).max()),
            conservation_error=float(result.maximum_conservation_error),
            maximum_linear_residual=float(result.maximum_linear_residual), method=result.propagation_method)
        row['passed'] = bool(row['maximum_population_absolute_error'] < 2e-12 and
                             row['maximum_product_absolute_error'] < 2e-12)
        rows.append(row)
    return dict(reference='exact thermal initial population with uniform chemical exit; unchanged original stiff-propagation regression problem',
                times_s=times.tolist(), rows=rows, passed=all(r['passed'] for r in rows))


def clustered_modes(root, out):
    import numpy as np
    from scipy.linalg import eigh
    from matrix_kinetics.master_equation import (
        StateMeasure, MasterEquationBuilder, BathCoupledEquation, ExponentialDownOperator,
        low_eigenvalue_reduction,
    )
    from matrix_kinetics.master_equation.states import C_CM_S

    rows = []
    for nw, ng in ((4, 64), (16, 96)):
        energy = np.arange(ng) * 50. + 25.
        counts = 1. + np.arange(ng) / ng
        blocks = tuple(StateMeasure(str(i), energy, np.full(ng, 50.), np.log(counts),
                                    'manufactured reversible reference', ('test states',)) for i in range(nw))
        builder = MasterEquationBuilder(blocks, 300.)
        macro = np.zeros((nw, nw))
        exchange = 1e-5
        for i in range(nw):
            j = (i + 1) % nw
            builder.add_isomerization(str(i), str(j), np.arange(ng), np.arange(ng),
                                      exchange * counts / (C_CM_S * 50.))
            macro[i, j] += exchange
            macro[j, i] += exchange
            macro[i, i] -= exchange
            macro[j, j] -= exchange
        losses = 1. + np.arange(nw) * 1e-7
        branching = np.linspace(.2, .8, nw)
        for i in range(nw):
            builder.add_sink(str(i), 'P', np.full(ng, losses[i] * branching[i]))
            builder.add_sink(str(i), 'Q', np.full(ng, losses[i] * (1 - branching[i])))
            macro[i, i] -= losses[i]
        chemical = builder.build()
        baths = [(b.well, ExponentialDownOperator(b, 300., 200., 1e5)) for b in blocks]
        eq = BathCoupledEquation(chemical, baths)
        expected = eigh(macro, eigvals_only=True)[::-1]
        full = eq.chemical_modes()
        reduced = low_eigenvalue_reduction(eq, order=1)
        row = {'wells': nw, 'grains_per_well': ng, 'states': nw * ng,
               'exact_chemical_eigenvalues_s1': expected.tolist(),
               'relative_chemical_cluster_width': float(np.ptp(expected) / min(abs(expected))),
               'full_valid': bool(full.valid), 'full_reason': full.reason,
               'full_eigen_residual': float(full.eigen_residual),
               'full_projection_condition': float(full.population_condition_number),
               'full_separation_ratio': float(full.separation_ratio),
               'full_eigenvalue_relative_error': float(max(abs(full.eigenvalues_s1[:nw] / expected - 1))),
               'reduced_valid': bool(reduced.valid), 'reduced_reason': reduced.reason,
               'reduced_eigenvalue_relative_error': float(max(abs(reduced.eigenvalues_s1[:nw] / expected - 1)))}
        if full.rates_s1 is not None:
            row['full_rate_matrix_maximum_absolute_error_s1'] = float(abs(full.rates_s1 - macro).max())
        if reduced.rates_s1 is not None:
            row['reduced_rate_matrix_maximum_absolute_error_s1'] = float(abs(reduced.rates_s1 - macro).max())
        source = np.zeros(nw * ng)
        source[ng - 1] = 1.
        response = eq.stationary(source)
        macro_population = np.linalg.solve(-macro, np.eye(nw)[:, 0])
        expected_yields = np.array([losses * branching, losses * (1 - branching)]) @ macro_population
        actual = np.array([response.sink_flux[k] for k in ('P', 'Q')])
        row.update(stationary_product_yields=actual.tolist(),
                   exact_product_yields=expected_yields.tolist(),
                   stationary_relative_yield_error=float(max(abs(actual / expected_yields - 1))),
                   stationary_relative_residual=float(response.relative_residual))
        row['passed'] = bool(full.valid and reduced.valid and
            row['full_eigenvalue_relative_error'] < 1e-7 and
            row['reduced_eigenvalue_relative_error'] < 1e-7 and
            row['stationary_relative_yield_error'] < 1e-7)
        rows.append(row)
        print('CLUSTER', nw, nw * ng, row['passed'], flush=True)
    return {'scope': 'manufactured connected reversible multiwell networks, not a molecular reaction',
            'construction': 'identical intrawell collision blocks; weak ring exchange; energy-independent exits; exact invariant thermal subspace',
            'reference': 'analytic invariant well-population matrix; all requested chemical modes, not one stationary rate',
            'rows': rows, 'passed': all(r['passed'] for r in rows)}


def angular(root, out):
    import numpy as np
    from scipy.special import logsumexp
    from matrix_kinetics.master_equation import StateMeasure, MasterEquationBuilder, BathCoupledEquation
    from matrix_kinetics.master_equation.states import rates_from_crp, association_from_shared_crp
    from matrix_kinetics.master_equation.workflow import _bath_templates
    from matrix_kinetics.master_equation.collisions import ResolvedBath, ExponentialDownOperator, bath_collision_frequency
    from scipy.sparse import csc_matrix
    # Reuse the exact module distributed with the submitted manuscript.
    # The original compute snapshot predates that one archived module.
    import importlib.util
    projection_path = root / 'packages/matrix-kinetics/src/matrix_kinetics/master_equation/adaptive_grains.py'
    if not projection_path.exists():
        projection_path = Path(__file__).parent / 'archived_adaptive_grains.py'
    if digest(projection_path) != '4964a6f020dc0e8623071adc7d33e06fb901da5b6655689d8bd7049fd8339e8e':
        raise ValueError('Projection owner differs from the submitted software archive')
    spec = importlib.util.spec_from_file_location('matrix_kinetics.master_equation._reviewer_projection', projection_path)
    projection_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = projection_module
    spec.loader.exec_module(projection_module)
    _project = projection_module._project
    from dataclasses import replace

    path = root.parent / 'me-final-capture-20261120/request.json.gz'
    request = json.loads(gzip.decompress(path.read_bytes()))
    w = request['wells'][0]
    block = StateMeasure(w['well'], w['energy_cm'], w['width_cm'], w['log_counts'],
                         request['energy_reference'], tuple(w['included_sectors']), w['J'])
    unique, inverse = np.unique(block.energy_cm, return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    rows = []
    for temperature in (298., 500.):
        ti = request['temperatures_K'].index(temperature)
        builder = MasterEquationBuilder((block,), temperature)
        for channel in request['product_channels']:
            builder.add_sink(block.well, channel['name'], rates_from_crp(block, channel['crp']))
        capture, incoming, reverse = association_from_shared_crp(block, request['capture']['crp'],
            temperature, reactant_log_partition_per_cm3=request['capture']['reactant_log_partition_per_cm3'][ti])
        builder.add_sink(block.well, 'return_to_reactants', reverse)
        chemical = builder.build()
        templates = _bath_templates(request, (block,), temperature)
        for pressure in (0., 1e5):
            condition_path = out / f'angular_T{temperature:g}_P{pressure:g}.json'
            if condition_path.exists():
                rows.append(json.loads(condition_path.read_text()))
                continue
            coarse, projection, lift = _project(chemical, chemical.generator, groups)
            coarse = replace(coarse, blocks=tuple(replace(b, j=None) for b in coarse.blocks))
            matrix = coarse.generator.toarray()
            assembly_error = 0.
            if pressure:
                pars = request['well_bath_parameters'][block.well]['N2']
                assert pars['energy_model'] == 'bin_integrated' and pars['angular_frequency_fraction'] == 0
                nu = bath_collision_frequency(temperature, pressure, 1.,
                    well_mass_amu=pars['well_mass_amu'], bath_mass_amu=28.0134,
                    collision_diameter_angstrom=pars['collision_diameter_angstrom'])
                alpha = pars['alpha_300_cm'] * (temperature / 300.) ** pars['alpha_exponent']
                # Assemble the SAME positive collision coefficients with the
                # owner's bounded dense reference; no clipping or change of law.
                for label in np.unique(block.j):
                    ix = np.flatnonzero(block.j == label)
                    local = StateMeasure(block.well, block.energy_cm[ix], block.width_cm[ix],
                        block.log_counts[ix], block.reference, block.sectors)
                    kernel = ExponentialDownOperator(local, temperature, alpha, nu)
                    dense = kernel.dense_matrix(maximum_states=local.size)
                    probe = np.linspace(.1, 1., local.size)
                    assembly_error = max(assembly_error, float(np.linalg.norm(dense @ probe - kernel @ probe, 1)
                        / max(np.linalg.norm(dense @ probe, 1), 1.)))
                    energy_index = inverse[ix]
                    weights = np.asarray(lift[ix, energy_index]).ravel()
                    matrix[np.ix_(energy_index, energy_index)] += dense * weights[None, :]
            coarse = replace(coarse, generator=csc_matrix(matrix))
            averaged = coarse.stationary(capture * (projection @ incoming))
            archived = json.loads((path.parent / 'network_result.json').read_text())
            original = next(row for row in archived['rows'] if row['temperature_K'] == temperature
                            and row['pressure_Pa'] == pressure)
            names = [c['name'] for c in request['product_channels']]
            resolved = np.array([original['rates_cm3_molecule_s'][k] for k in names])
            collapsed = np.array([averaged.sink_flux[k] for k in names])
            row = {'temperature_K': temperature, 'pressure_Pa': pressure,
                   'resolved_states': block.size, 'energy_only_states': coarse.size,
                   'capture_cm3_molecule_s': float(capture),
                   'resolved_channel_rates': dict(zip(names, resolved.tolist())),
                   'energy_only_channel_rates': dict(zip(names, collapsed.tolist())),
                   'resolved_total': float(resolved.sum()), 'energy_only_total': float(collapsed.sum()),
                   'relative_total_change': float(collapsed.sum() / resolved.sum() - 1),
                   'resolved_second_product_fraction': float(resolved[1] / resolved.sum()),
                   'energy_only_second_product_fraction': float(collapsed[1] / collapsed.sum()),
                   'dense_recurrence_relative_action_difference': assembly_error,
                   'source_projection_relative_error': float(abs((projection @ incoming).sum() - 1)),
                   'lift_normalization_error': float(abs(np.asarray(lift.sum(axis=0)).ravel() - 1).max()),
                   'energy_only_residual': float(averaged.relative_residual),
                   'resolved_residual': float(original['stationary_relative_residual']),
                   'energy_only_closure': float(abs(sum(averaged.sink_flux.values()) / capture - 1))}
            row['passed'] = bool(row['source_projection_relative_error'] < 1e-10 and
                row['lift_normalization_error'] < 1e-10 and assembly_error < 1e-10 and row['energy_only_residual'] < 1e-7 and
                row['energy_only_closure'] < 1e-7 and np.all(collapsed >= 0))
            write_json(condition_path, row)
            rows.append(row)
            print('ANGULAR', temperature, pressure, row['relative_total_change'], flush=True)
    return {'system': 'OH + methanol, final submitted frozen counts and barriers',
            'input_sha256': digest(path),
            'energy_only_definition': 'K=R M U; R sums J at identical absolute energy; U assigns conditional equilibrium counts at that energy; same original collision operator, source, thresholds and channel rates',
            'scope': 'instantaneous statistical averaging of J versus independent fixed-J resolved kinetics; no new angular collision parameter',
            'rows': rows, 'passed': all(r['passed'] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=('propagation', 'stiff_propagation', 'clustered_modes', 'angular'), required=True)
    args = parser.parse_args()
    root = setup(args)
    target = args.output / (args.case + '.json')
    if target.exists():
        print('REUSED COMPLETED CHECKPOINT', target)
        return
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        result = globals()[args.case](root, args.output)
    write_json(target, result)
    if not result['passed']:
        raise SystemExit('Quantitative acceptance check failed; results preserved without altering controls')


if __name__ == '__main__':
    main()
