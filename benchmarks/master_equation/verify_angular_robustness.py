"""Extended angular-sector verification using the submitted molecular data.

Run only on MAC-STUDIO or Oracle. Existing sector results are reused. The
physical generator, molecular counts and bath parameters are not adjusted.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import platform
import socket
import subprocess
import sys


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def run(root, out):
    if socket.getfqdn().lower() != 'oracle.sns.it':
        if platform.system() != 'Darwin' or subprocess.check_output(
            ['scutil', '--get', 'ComputerName'], text=True).strip() != 'Mac Studio di Vincenzo':
            raise SystemExit('Verified MAC-STUDIO or Oracle required')
    sys.path[:0] = [str(p) for p in (root / 'packages').glob('*/src')]
    import numpy as np
    from scipy.linalg import eigh, cho_factor, cho_solve
    from scipy.sparse import block_diag
    from scipy.special import logsumexp
    from threadpoolctl import threadpool_limits
    from matrix_kinetics.master_equation import (
        StateMeasure, MasterEquationBuilder, BathCoupledEquation, ExponentialDownOperator)
    from matrix_kinetics.master_equation.network import ChemicalMasterEquation
    from matrix_kinetics.master_equation.states import rates_from_crp, association_from_shared_crp
    from matrix_kinetics.master_equation.collisions import bath_collision_frequency

    out.mkdir(parents=True, exist_ok=True)
    path = root.parent / 'me-final-capture-20261120/request.json.gz'
    req = json.loads(gzip.decompress(path.read_bytes()))
    w = req['wells'][0]
    states = StateMeasure(w['well'], w['energy_cm'], w['width_cm'], w['log_counts'],
                          req['energy_reference'], tuple(w['included_sectors']), w['J'])
    pars = req['well_bath_parameters'][w['well']]['N2']
    assert pars['angular_frequency_fraction'] == 0 and pars['energy_model'] == 'bin_integrated'
    energy, inverse = np.unique(states.energy_cm, return_inverse=True)
    log_energy_counts = np.array([logsumexp(states.log_counts[inverse == i]) for i in range(len(energy))])
    lift = np.exp(states.log_counts - log_energy_counts[inverse])
    channel_names = [ch['name'] for ch in req['product_channels']] + ['return_to_reactants']
    results = []
    joint = []
    completed = out / 'results.json'
    if completed.exists():
        prior = json.loads(completed.read_text())
        if prior['input_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('Completed angular results belong to a different molecular input')
        results, joint = prior['conditions'], prior['joint_mode_checks']
    with threadpool_limits(limits=1):
        for temperature in (() if results else (298., 500.)):
            ti = req['temperatures_K'].index(temperature)
            capture, incoming, reverse = association_from_shared_crp(
                states, req['capture']['crp'], temperature,
                reactant_log_partition_per_cm3=req['capture']['reactant_log_partition_per_cm3'][ti])
            rates = {ch['name']: rates_from_crp(states, ch['crp']) for ch in req['product_channels']}
            rates['return_to_reactants'] = reverse
            for pressure in (1e3, 1e5, 1e6):
                folder = out / f'T{temperature:g}_P{pressure:g}'
                folder.mkdir(exist_ok=True)
                nu = bath_collision_frequency(temperature, pressure, 1.,
                    well_mass_amu=pars['well_mass_amu'], bath_mass_amu=28.0134,
                    collision_diameter_angstrom=pars['collision_diameter_angstrom'])
                alpha = pars['alpha_300_cm'] * (temperature / 300.) ** pars['alpha_exponent']
                coarse_matrix = np.zeros((len(energy), len(energy)))
                coarse_source = np.bincount(inverse, weights=capture * incoming)
                coarse_sinks = {name: np.bincount(inverse, weights=rate * lift)
                                for name, rate in rates.items()}
                sectors = []
                for j in np.unique(states.j):
                    ix = np.flatnonzero(states.j == j)
                    block = StateMeasure(f'RC_J{j:g}', states.energy_cm[ix], states.width_cm[ix],
                        states.log_counts[ix], states.reference, states.sectors, states.j[ix])
                    kernel = ExponentialDownOperator(block, temperature, alpha, nu)
                    collision = kernel.dense_matrix(maximum_states=block.size)
                    matrix = collision - np.diag(sum(rate[ix] for rate in rates.values()))
                    index = inverse[ix]
                    coarse_matrix[np.ix_(index, index)] += matrix * lift[ix][None, :]
                    target = folder / f'J{j:g}.json'
                    if target.exists():
                        sectors.append(json.loads(target.read_text()))
                        continue
                    logs = block.thermal_log_weights(temperature)
                    root_weight = np.exp((logs - max(logs)) / 2)
                    symmetric = matrix * root_weight[None, :] / root_weight[:, None]
                    symmetry = float(abs(symmetric - symmetric.T).max() / max(abs(symmetric).max(), 1.))
                    eigenvalues = eigh((symmetric + symmetric.T) / 2,
                        subset_by_index=(block.size - 3, block.size - 1), eigvals_only=True)[::-1]
                    source = capture * incoming[ix]
                    population = root_weight * cho_solve(cho_factor(-symmetric), source / root_weight)
                    flux = {name: float(rate[ix] @ population) for name, rate in rates.items()}
                    residual = float(np.linalg.norm(matrix @ population + source, 1) /
                                     max(np.linalg.norm(source, 1), np.finfo(float).tiny))
                    closure = float(abs(sum(flux.values()) / source.sum() - 1))
                    probe = np.linspace(.1, 1., block.size)
                    action = float(np.linalg.norm(collision @ probe - kernel @ probe, 1) /
                                   max(np.linalg.norm(collision @ probe, 1), 1.))
                    row = dict(J=float(j), states=block.size, eigenvalues=eigenvalues.tolist(),
                        separation=float(eigenvalues[1] / eigenvalues[0]),
                        source_fraction=float(incoming[ix].sum()), channel_rates=flux,
                        stationary_residual=residual, flux_closure=closure,
                        symmetry_error=symmetry, collision_action_error=action,
                        minimum_population=float(population.min()),
                        passed=bool(residual < 1e-7 and closure < 1e-7 and symmetry < 1e-10
                                    and action < 1e-10 and min(flux.values()) >= 0 and population.min() >= 0))
                    write(target, row)
                    sectors.append(row)
                resolved = {name: sum(row['channel_rates'][name] for row in sectors) for name in rates}
                pop = np.linalg.solve(-coarse_matrix, coarse_source)
                averaged = {name: float(rate @ pop) for name, rate in coarse_sinks.items()}
                total = sum(resolved[name] for name in channel_names[:-1])
                total_average = sum(averaged[name] for name in channel_names[:-1])
                tails = []
                for cutoff in (100, 150, 180, 190, 200):
                    tail = sum(sum(row['channel_rates'][name] for name in channel_names[:-1])
                               for row in sectors if row['J'] > cutoff)
                    tails.append(dict(J_max=cutoff, omitted_product_fraction=tail / total,
                        omitted_capture_fraction=sum(row['source_fraction'] for row in sectors if row['J'] > cutoff)))
                coarse_residual = float(np.linalg.norm(coarse_matrix @ pop + coarse_source, 1) /
                                        np.linalg.norm(coarse_source, 1))
                coarse_closure = float(abs(sum(averaged.values()) / capture - 1))
                summary = dict(temperature_K=temperature, pressure_Pa=pressure,
                    sectors=len(sectors), states=states.size, resolved_channel_rates=resolved,
                    energy_only_channel_rates=averaged, total=total,
                    relative_total_change=total_average / total - 1,
                    resolved_second_fraction=resolved[channel_names[1]] / total,
                    energy_only_second_fraction=averaged[channel_names[1]] / total_average,
                    coarse_residual=coarse_residual, coarse_closure=coarse_closure,
                    maximum_sector_residual=max(row['stationary_residual'] for row in sectors),
                    maximum_sector_closure=max(row['flux_closure'] for row in sectors),
                    maximum_collision_action_error=max(row['collision_action_error'] for row in sectors),
                    sectors_with_gap_at_least_ten=sum(row['separation'] >= 10 for row in sectors),
                    global_chemical_relaxation_gap=min(-row['eigenvalues'][1] for row in sectors) /
                        max(-row['eigenvalues'][0] for row in sectors),
                    angular_truncation=tails,
                    passed=bool(all(row['passed'] for row in sectors) and coarse_residual < 1e-7
                                and coarse_closure < 1e-7 and min(averaged.values()) >= 0))
                if pressure == 1e5:
                    archived = json.loads((path.parent / 'network_result.json').read_text())
                    old = next(row for row in archived['rows'] if row['temperature_K'] == temperature
                               and row['pressure_Pa'] == pressure)
                    summary['archived_rate_relative_error'] = max(abs(resolved[name] /
                        old['rates_cm3_molecule_s'][name] - 1) for name in channel_names[:-1])
                    summary['passed'] &= summary['archived_rate_relative_error'] < 1e-7
                write(folder / 'summary.json', summary)
                results.append(summary)
                print('ANGULAR_ALL', temperature, pressure, summary, flush=True)
                # Broaden the joint-mode comparison at the original condition.
                if temperature != 298 or pressure != 1e5:
                    continue
                candidates = sorted([row for row in sectors if row['separation'] >= 10],
                                    key=lambda row: -row['eigenvalues'][0])
                pairs = sorted(zip(candidates[:-1], candidates[1:]),
                    key=lambda pair: abs(pair[0]['eigenvalues'][0] / pair[1]['eigenvalues'][0] - 1))[:8]
                sets = [[a['J'], b['J']] for a, b in pairs]
                for size in (4, 8, 16):
                    windows = [candidates[i:i + size] for i in range(len(candidates) - size + 1)]
                    valid = [group for group in windows if min(-x['eigenvalues'][1] for x in group) /
                             max(-x['eigenvalues'][0] for x in group) >= 10]
                    if valid:
                        best = min(valid, key=lambda group: max(-x['eigenvalues'][0] for x in group) /
                                   min(-x['eigenvalues'][0] for x in group))
                        sets.append([row['J'] for row in best])
                # This pair has overlapping chemical and relaxation bands.
                sets.append([0., 4.])
                for labels in sets:
                    target = folder / ('joint_' + '_'.join(format(j, 'g') for j in labels) + '.json')
                    if target.exists():
                        joint.append(json.loads(target.read_text()))
                        continue
                    blocks, matrices, local_rates, references = [], [], [], []
                    for j in labels:
                        ix = np.flatnonzero(states.j == j)
                        block = StateMeasure(f'RC_J{j:g}', states.energy_cm[ix], states.width_cm[ix],
                            states.log_counts[ix], states.reference, states.sectors, states.j[ix])
                        blocks.append(block)
                        matrices.append(ExponentialDownOperator(block, temperature, alpha, nu).dense_matrix(
                            maximum_states=block.size))
                        local_rates.append({name: rate[ix] for name, rate in rates.items()})
                        references.append(next(row for row in sectors if row['J'] == j)['eigenvalues'])
                    builder = MasterEquationBuilder(blocks, temperature)
                    for block, local in zip(blocks, local_rates):
                        for name, rate in local.items():
                            builder.add_sink(block.well, name, rate)
                    chemical = builder.build()
                    combined = ChemicalMasterEquation(tuple(blocks), chemical.generator + block_diag(matrices, format='csc'),
                        chemical.sink_rates, temperature)
                    full = BathCoupledEquation(combined, []).chemical_modes()
                    expected = np.sort(np.array(references)[:, 0])[::-1]
                    gap = min(-x[1] for x in references) / max(-x[0] for x in references)
                    expected_valid = gap >= 10
                    error = float(max(abs(full.eigenvalues_s1[:len(labels)] / expected - 1))) if expected_valid else None
                    rate_error = float(abs(full.rates_s1 - np.diag(np.array(references)[:, 0])).max() /
                                       max(abs(expected))) if full.rates_s1 is not None else None
                    row = dict(J=labels, sectors=len(labels), states=combined.size,
                        independent_gap=float(gap), expected_valid=bool(expected_valid), full_valid=bool(full.valid),
                        reason=full.reason, relative_eigenvalue_error=error, relative_rate_matrix_error=rate_error,
                        eigen_residual=float(full.eigen_residual) if np.isfinite(full.eigen_residual) else None,
                        projection_condition=float(full.population_condition_number)
                            if np.isfinite(full.population_condition_number) else None,
                        separation=float(full.separation_ratio), passed=bool(full.valid == expected_valid and
                            (not expected_valid or (error < 1e-7 and rate_error < 1e-7 and full.eigen_residual < 1e-7))))
                    write(target, row)
                    joint.append(row)
                    print('ANGULAR_JOINT', row, flush=True)
    source_target = out / 'source_and_projection_checks.json'
    if source_target.exists():
        source_checks = json.loads(source_target.read_text())
    else:
        with threadpool_limits(limits=1):
            labels = max((row for row in joint if row['full_valid']), key=lambda row: row['sectors'])['J']
            temperature, pressure = 298., 1e5
            ti = req['temperatures_K'].index(temperature)
            _, incoming, reverse = association_from_shared_crp(states, req['capture']['crp'], temperature,
                reactant_log_partition_per_cm3=req['capture']['reactant_log_partition_per_cm3'][ti])
            rates = {ch['name']: rates_from_crp(states, ch['crp']) for ch in req['product_channels']}
            rates['return_to_reactants'] = reverse
            nu = bath_collision_frequency(temperature, pressure, 1.,
                well_mass_amu=pars['well_mass_amu'], bath_mass_amu=28.0134,
                collision_diameter_angstrom=pars['collision_diameter_angstrom'])
            alpha = pars['alpha_300_cm'] * (temperature / 300.) ** pars['alpha_exponent']
            blocks, kernels, local_rates, factors, shapes, slow, roots = [], [], [], [], [], [], []
            for j in labels:
                ix = np.flatnonzero(states.j == j)
                block = StateMeasure(f'RC_J{j:g}', states.energy_cm[ix], states.width_cm[ix],
                    states.log_counts[ix], states.reference, states.sectors, states.j[ix])
                blocks.append(block)
                kernel = ExponentialDownOperator(block, temperature, alpha, nu).dense_matrix(maximum_states=block.size)
                kernels.append(kernel)
                local_rates.append({name: rate[ix] for name, rate in rates.items()})
                matrix = kernel - np.diag(sum(local_rates[-1].values()))
                logs = block.thermal_log_weights(temperature)
                root_weight = np.exp((logs - max(logs)) / 2)
                roots.append(root_weight)
                symmetric = matrix * root_weight[None, :] / root_weight[:, None]
                factors.append(cho_factor(-symmetric))
                value, vector = eigh((symmetric + symmetric.T) / 2,
                    subset_by_index=(block.size - 1, block.size - 1))
                mode = root_weight * vector[:, 0]
                slow.append((float(value[0]), mode / mode.sum()))
                shapes.append(incoming[ix] / incoming[ix].sum())

            def assemble(order):
                bs = [blocks[i] for i in order]
                builder = MasterEquationBuilder(bs, temperature)
                for i in order:
                    for name, rate in local_rates[i].items():
                        builder.add_sink(blocks[i].well, name, rate)
                chemical = builder.build()
                return ChemicalMasterEquation(tuple(bs), chemical.generator + block_diag(
                    [kernels[i] for i in order], format='csc'), chemical.sink_rates, temperature)

            combined = assemble(range(len(labels)))
            full = BathCoupledEquation(combined, []).chemical_modes()
            expected_products = {name: np.array([local_rates[i][name] @ slow[i][1]
                for i in range(len(labels))]) for name in rates}
            product_error = max(float(np.max(abs(full.product_rates_s1[name] /
                expected_products[name] - 1))) for name in rates)
            offset = np.r_[0, np.cumsum([block.size for block in blocks])]
            sources = []
            for sector in range(len(labels)):
                pieces = [np.zeros(block.size) for block in blocks]
                pieces[sector] = shapes[sector]
                sources.append((f'capture_J{labels[sector]:g}', pieces))
            weights = np.arange(1., len(labels) + 1)
            weights /= weights.sum()
            sources.append(('mixed_capture', [weight * shape for weight, shape in zip(weights, shapes)]))
            sources.append(('mixed_thermal', [weight * root_weight ** 2 / sum(root_weight ** 2)
                for weight, root_weight in zip(weights, roots)]))
            sources.append(('mixed_low_energy', [weight * np.eye(1, block.size, 0)[0]
                for weight, block in zip(weights, blocks)]))
            sources.append(('mixed_high_energy', [weight * np.eye(1, block.size, block.size - 1)[0]
                for weight, block in zip(weights, blocks)]))
            checks = []
            for name, pieces in sources:
                source = np.concatenate(pieces)
                solution = combined.stationary(source)
                reference = np.concatenate([root_weight * cho_solve(factor, piece / root_weight)
                    for root_weight, factor, piece in zip(roots, factors, pieces)])
                expected_flux = {key: float(rate @ reference) for key, rate in combined.sink_rates.items()}
                yield_error = max(abs(solution.sink_flux[key] / value - 1)
                    for key, value in expected_flux.items())
                population_error = float(np.linalg.norm(solution.population - reference, 1) /
                                         np.linalg.norm(reference, 1))
                closure = abs(sum(solution.sink_flux.values()) - 1)
                checks.append(dict(source=name, relative_yield_error=yield_error,
                    relative_population_error=population_error, residual=float(solution.relative_residual),
                    flux_closure=closure, passed=bool(yield_error < 1e-7 and population_error < 1e-7
                        and solution.relative_residual < 1e-7 and closure < 1e-7)))
            order = np.arange(len(labels))[::-1]
            reordered = BathCoupledEquation(assemble(order), []).chemical_modes()
            permutation_error = float(abs(reordered.rates_s1 - full.rates_s1[np.ix_(order, order)]).max() /
                                      max(abs(full.eigenvalues_s1)))
            permutation_product_error = max(float(np.max(abs(reordered.product_rates_s1[name] /
                full.product_rates_s1[name][order] - 1))) for name in rates)
            embedding = np.zeros((combined.size, len(labels)))
            for i, (_, mode) in enumerate(slow):
                embedding[offset[i]:offset[i + 1], i] = mode
            rotation = np.linalg.qr(np.random.default_rng(84273).normal(size=(len(labels), len(labels))))[0]
            rotated = embedding @ rotation
            mapping = np.stack([rotated[offset[i]:offset[i + 1]].sum(axis=0) for i in range(len(labels))])
            reconstructed = rotated @ np.linalg.inv(mapping)
            basis_error = float(np.linalg.norm(reconstructed - embedding, 1) / np.linalg.norm(embedding, 1))
            source_checks = dict(J=labels, states=combined.size, sources=checks,
                maximum_relative_mode_product_error=product_error,
                sector_permutation_rate_error=permutation_error,
                sector_permutation_product_error=permutation_product_error,
                rotated_basis_embedding_error=basis_error,
                passed=bool(all(row['passed'] for row in checks) and full.valid and reordered.valid
                    and product_error < 1e-7 and permutation_error < 1e-7
                    and permutation_product_error < 1e-7 and basis_error < 1e-12))
            write(source_target, source_checks)
            print('ANGULAR_SOURCES', source_checks, flush=True)
    result = dict(host=socket.getfqdn(), input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Original fixed-J molecular model; no added inter-J collision law. Truncation checks refer to the available J<=200 domain.',
        conditions=results, joint_mode_checks=joint, source_and_projection_checks=source_checks,
        passed=all(row['passed'] for row in results + joint) and source_checks['passed'], new_electronic_jobs=0)
    write(out / 'results.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = run(args.root.resolve(), args.output.resolve())
    raise SystemExit(0 if result['passed'] else 1)
