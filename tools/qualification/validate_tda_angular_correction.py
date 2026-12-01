#!/usr/bin/env python3
"""Recompute the previous QUEST cases and qualify the angular posthoc API."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for package in ('matrix-gfn2', 'matrix-numerics'):
    sys.path.insert(0, str(ROOT / 'packages' / package / 'src'))
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from matrix_gfn2 import (
    GFN2Calculator, GFN2OrbitalBasis, GFN2OrbitalState, ClosedShellSTDAResult,
    TDAAngularCorrectionParameters, correct_tda_vertical_energies, grimme_xtb_stda,
)
from matrix_gfn2.sf_tda import HARTREE_TO_EV as EV
from matrix_gfn2 import _gfn2_native


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def error_metrics(errors):
    values = np.asarray(errors)
    return dict(count=len(values), mae_ev=float(np.mean(np.abs(values))),
                rmse_ev=float(np.sqrt(np.mean(values**2))),
                mean_error_ev=float(np.mean(values)), maximum_absolute_error_ev=float(np.max(np.abs(values))))


def synthetic_checks(parameters):
    # Two complete atomic p triplets. Opposite signs on centre 2 enforce
    # orthogonality without imposing orthogonality of the local orbital axes.
    basis = GFN2OrbitalBasis(np.repeat([0, 1], 3), np.tile([2, 3, 4], 2),
                            np.arange(7), np.ones(6), np.ones(6), np.eye(6))
    energies = np.array([-0.5, 0.1, 0.2])
    u, v, _ = np.eye(3)
    coefficients = np.column_stack((np.r_[u, u], np.r_[u, -u], np.r_[v, -v])) / np.sqrt(2)
    state = GFN2OrbitalState(
        'SYNTHETIC-ANGULAR-VALIDATION', np.array([6, 6]), np.array([[0., 0., 0.], [2., 0., 0.]]),
        np.eye(6), (coefficients * energies) @ coefficients.T, coefficients, energies,
        np.array([1., 0., 0.]), np.array([1., 0., 0.]), np.repeat([0, 1], 3),
        ('p',) * 6, basis, -1., 2, 0, 1,
    )
    result = ClosedShellSTDAResult(
        np.array([0.1, 0.2, 0.3]), np.array([[1., 0.], [0., 1.], [.6, .8]]),
        np.array([0, 0]), np.array([1, 2]), 2, 0, np.zeros(3), True,
        'synthetic', 1, state.model_id, False,
    )
    correction = correct_tda_vertical_energies(state, result, parameters=parameters)
    expected = np.array([parameters.pi_to_pi_star_ev, parameters.sigma_to_pi_star_ev,
                         .36 * parameters.pi_to_pi_star_ev + .64 * parameters.sigma_to_pi_star_ev])
    endpoint_error = float(np.max(np.abs(correction.corrections_ev - expected)))
    rotation, _ = np.linalg.qr(np.array([[.3, -.8, .2], [.4, .1, -.7], [.6, .2, .3]]))
    block = np.kron(np.eye(2), rotation)
    rotated = replace(state, coordinates_bohr=state.coordinates_bohr @ rotation.T + [2., -3., 4.],
                      coefficients=block @ coefficients, fock=block @ state.fock @ block.T)
    covariant = correct_tda_vertical_energies(rotated, result, parameters=parameters)
    rotation_error = float(np.max(np.abs(covariant.corrections_ev - correction.corrections_ev)))
    signed = replace(state, coefficients=state.coefficients * [-1., 1., -1.])
    phase_error = float(np.max(np.abs(correct_tda_vertical_energies(signed, result, parameters=parameters).corrections_ev - correction.corrections_ev)))
    reversed_result = correct_tda_vertical_energies(state, result, parameters=parameters, state_indices=(2, 0))
    order_ok = bool(np.array_equal(reversed_result.state_indices, [2, 0]) and
                    np.array_equal(reversed_result.corrections_ev, correction.corrections_ev[[2, 0]]))
    if max(endpoint_error, rotation_error, phase_error) > 1e-12 or not order_ok:
        raise RuntimeError('synthetic endpoint, mixture, rotation, phase or root-order check failed')
    return dict(endpoint_and_mixture_max_error_ev=endpoint_error,
                rotation_and_translation_max_error_ev=rotation_error,
                orbital_phase_max_error_ev=phase_error, requested_root_order_preserved=order_ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, default=ROOT / 'docs/reports/tda_reference_comparison_20261021')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    previous = json.loads((args.previous / 'comparison.json').read_text())
    summary = json.loads((args.previous / 'summary.json').read_text())
    # Recover the previous estimates, with no fit to the new angular scores.
    families = summary['models']['resident_gfn2']['families']
    sigma = families['npi']['mean_absolute_discrepancy_ev']
    pi = families['ppi']['mean_absolute_discrepancy_ev']
    document = dict(schema='matrix.tda.angular_qualification.v1',
                    previous_comparison_sha256=sha(args.previous / 'comparison.json'),
                    driver_sha256=sha(__file__), calculator_sha256=sha(ROOT / 'packages/matrix-gfn2/src/matrix_gfn2/calculator.py'),
                    angular_module_sha256=sha(ROOT / 'packages/matrix-gfn2/src/matrix_gfn2/tda_angular_correction.py'),
                    native_sha256=sha(_gfn2_native.__file__),
                    parameters=dict(sigma_to_pi_star_ev=sigma, pi_to_pi_star_ev=pi),
                    calibration_note='Previous npi and ppi in-sample means reused as sigma/pi endpoints; no refitting. CT targets were excluded from those estimates.',
                    synthetic_checks={}, cases=[], rows=[])
    for pairing in ('same_atom', 'all_atoms'):
        params = TDAAngularCorrectionParameters(sigma, pi, pairing=pairing)
        document['synthetic_checks'][pairing] = synthetic_checks(params)
    args.output.mkdir(parents=True, exist_ok=False)
    for case in previous['cases']:
        name = case['system']
        lines = (args.previous / name / 'geometry.xyz').read_text().splitlines()
        records = [line.split() for line in lines[2:2 + int(lines[0])]]
        atoms = tuple(r[0] for r in records)
        coordinates = np.array([[float(x) for x in r[1:4]] for r in records])
        ground = GFN2Calculator(atoms, temperature_kelvin=0.).evaluate(
            coordinates, retain_orbitals=True, compute_bond_orders=False, compute_cm5=False)
        if not ground.converged or ground.orbital_state is None:
            raise RuntimeError(f'ground state failed: {name}')
        state = ground.orbital_state
        raw = grimme_xtb_stda(state, roots=100000, spectral_range_ev=previous['spectral_range_ev'])
        saved = np.load(args.previous / name / 'resident_gfn2/resident_eigenpairs.npz')
        spectral_error = float(np.max(np.abs(raw.excitation_energies_hartree - saved['energies'])) * EV)
        if spectral_error > 1e-7 or not np.array_equal(raw.occupied_orbitals, saved['occupied']) or not np.array_equal(raw.virtual_orbitals, saved['virtual']):
            raise RuntimeError(f'previous spectrum or configuration selection not reproduced: {name}')
        before = [a.copy() for a in (raw.excitation_energies_hartree, raw.amplitudes, state.coefficients)]
        indices = tuple(t['models']['resident_gfn2']['root'] - 1 for t in case['targets'])
        case_record = dict(system=name, original_spectrum_max_difference_ev=spectral_error, corrections={})
        corrected = {}
        for pairing in ('same_atom', 'all_atoms'):
            params = TDAAngularCorrectionParameters(sigma, pi, pairing=pairing)
            try:
                corr = correct_tda_vertical_energies(state, raw, parameters=params, state_indices=indices)
            except ValueError as error:
                case_record['corrections'][pairing] = dict(resolved=False, error=str(error))
                continue
            # Independent contraction of the returned orbital tensors and |X|^2.
            from matrix_gfn2 import local_p_orbital_orientations
            tensors = local_p_orbital_orientations(state).tensors
            left, right = tensors[raw.occupied_orbitals], tensors[raw.virtual_orbitals]
            if pairing == 'all_atoms':
                left, right = left.sum(axis=1, keepdims=True), right.sum(axis=1, keepdims=True)
            scores = []
            for first, second in zip(left, right):
                denominator = sum(np.trace(a) * np.trace(b) for a, b in zip(first, second))
                scores.append(sum(np.trace(a @ b) for a, b in zip(first, second)) / denominator if denominator > params.minimum_p_pair_weight else 0.)
            weights = np.abs(raw.amplitudes[list(indices)])**2
            resolved = corr.configuration_resolved
            independent_scores = (weights @ scores) / weights[:, resolved].sum(axis=1)
            independent_delta = (1 - independent_scores) * sigma + independent_scores * pi
            consistency = float(np.max(np.abs(independent_delta - corr.corrections_ev)))
            energy_identity = float(np.max(np.abs((corr.corrected_excitation_energies_hartree - corr.original_excitation_energies_hartree) * EV - corr.corrections_ev)))
            if max(consistency, energy_identity) > 1e-10:
                raise RuntimeError(f'angular contraction mismatch: {name}/{pairing}')
            corrected[pairing] = corr
            case_record['corrections'][pairing] = dict(resolved=True, independent_contraction_max_error_ev=consistency,
                energy_identity_max_error_ev=energy_identity, maximum_unresolved_state_weight=float(max(corr.unresolved_state_weights)))
        # Full SCF/TDA recomputation in a rotated and translated molecular frame,
        # including the nonplanar CT case. This supplements synthetic covariance.
        if name in ('formaldehyde', 'dmab_twisted'):
            rotation, _ = np.linalg.qr(np.array([[.3, -.8, .2], [.4, .1, -.7], [.6, .2, .3]]))
            moved = GFN2Calculator(atoms, temperature_kelvin=0.).evaluate(
                coordinates @ rotation.T + [2., -3., 4.], retain_orbitals=True,
                compute_bond_orders=False, compute_cm5=False)
            if not moved.converged or moved.orbital_state is None:
                raise RuntimeError(f'rotated ground state failed: {name}')
            moved_raw = grimme_xtb_stda(moved.orbital_state, roots=100000,
                                       spectral_range_ev=previous['spectral_range_ev'])
            case_record['rigid_frame_recomputation'] = {}
            for pairing, corr in corrected.items():
                moved_corr = correct_tda_vertical_energies(
                    moved.orbital_state, moved_raw,
                    parameters=TDAAngularCorrectionParameters(sigma, pi, pairing=pairing),
                    state_indices=indices)
                score_error = float(np.max(np.abs(moved_corr.pi_pi_weights - corr.pi_pi_weights)))
                energy_error = float(np.max(np.abs(moved_corr.corrected_excitation_energies_hartree
                                                  - corr.corrected_excitation_energies_hartree)) * EV)
                if score_error > 1e-7 or energy_error > 1e-6:
                    raise RuntimeError(f'rigid frame invariance failed: {name}/{pairing}')
                case_record['rigid_frame_recomputation'][pairing] = dict(
                    maximum_angular_weight_difference=score_error,
                    maximum_corrected_energy_difference_ev=energy_error)
        unchanged = all(np.array_equal(a, b) for a, b in zip(before, (raw.excitation_energies_hartree, raw.amplitudes, state.coefficients)))
        if not unchanged:
            raise RuntimeError('posthoc API mutated the reference or raw TDA result')
        case_record['raw_arrays_unchanged'] = unchanged
        document['cases'].append(case_record)
        for k, target in enumerate(case['targets']):
            reference = target['tbe_avtz_ev']
            row = dict(system=name, quest_state=target['quest_state'], family='CT' if target['quest_special'] in ('wCT', 'sCT') else target['quest_type'],
                       root=indices[k] + 1, reference_ev=reference,
                       raw_ev=float(raw.excitation_energies_hartree[indices[k]] * EV),
                       xtb4stda_ev=target['models']['xtb4stda']['energy_ev'], corrections={})
            for pairing, corr in corrected.items():
                value = float(corr.corrected_excitation_energies_hartree[k] * EV)
                row['corrections'][pairing] = dict(energy_ev=value, error_ev=value - reference,
                    delta_ev=float(corr.corrections_ev[k]), pi_pi_weight=float(corr.pi_pi_weights[k]), unresolved_weight=float(corr.unresolved_state_weights[k]))
            document['rows'].append(row)
        (args.output / 'validation.json').write_text(json.dumps(document, indent=2) + '\n')
        print(name, case_record, flush=True)
    document['metrics'] = {model: error_metrics([r[model + '_ev'] - r['reference_ev'] for r in document['rows']]) for model in ('raw', 'xtb4stda')}
    for pairing in ('same_atom', 'all_atoms'):
        usable = [r for r in document['rows'] if pairing in r['corrections']]
        if usable:
            document['metrics'][pairing] = error_metrics([r['corrections'][pairing]['error_ev'] for r in usable])
            document['metrics'][pairing]['families'] = {family: error_metrics([r['corrections'][pairing]['error_ev'] for r in usable if r['family'] == family]) for family in sorted({r['family'] for r in usable})}
    document['previous_calculator_hash_matches'] = document['calculator_sha256'] == previous['calculator_sha256']
    document['previous_native_hash_matches'] = document['native_sha256'] == previous['native_extension_sha256']
    (args.output / 'validation.json').write_text(json.dumps(document, indent=2) + '\n')
    print(json.dumps(document['metrics'], indent=2), flush=True)


if __name__ == '__main__':
    main()
