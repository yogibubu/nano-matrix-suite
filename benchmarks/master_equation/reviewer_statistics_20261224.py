"""Matched frozen-data harmonic/anharmonic statistical-energy comparison.

Reuse every occupation-resolved transmission curve. Shift its energy argument
only by the change of transverse excitation energy. Preserve ground origins,
rotor and LAM data, capture, barriers, bath and reactant normalization.
No physical or numerical production owner is edited.
"""
from pathlib import Path
import argparse
import ast
import copy
import gzip
import json
import pickle
import sys

from reviewer_quantitative_20261224 import verify_host, digest, write_json


def run(root, out):
    host = verify_host()
    sys.path[:0] = [str(p) for p in sorted((root / 'packages').glob('*/src'))]
    import numpy as np
    from dataclasses import replace
    from scipy.integrate import simpson
    from scipy.special import logsumexp
    try:
        from matrix_rovib.resolved_statistics import assemble_internal_counts, convolve_resolved_rotation
    except ModuleNotFoundError:
        import importlib.util
        source = Path(__file__).parent / 'archived_resolved_statistics.py'
        spec = importlib.util.spec_from_file_location('matrix_rovib.resolved_statistics', source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        assemble_internal_counts = module.assemble_internal_counts
        convolve_resolved_rotation = module.convolve_resolved_rotation
    from matrix_rovib.statistical_convolution import convolve_discrete_measure
    from matrix_trinity.mixed_statistical import occupation_shells
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    from matrix_kinetics.master_equation.molecular_inputs import average_resolved_crp
    from matrix_kinetics.master_equation.workflow import run_request

    out.mkdir(parents=True, exist_ok=True)
    molecular = root / 'molecular'
    tight = root.parent / 'reaction-core-all-20261105'
    request_path = root.parent / 'me-final-capture-20261120/request.json.gz'
    request = json.loads(gzip.decompress(request_path.read_bytes()))
    step = 20.
    maximum = 22000.
    folder = molecular / 'output/master_equation/complex_12SAM'
    preparation = json.loads((folder / 'preparation.json').read_text())
    model = pickle.loads((folder / 'HDC_model.pickle').read_bytes())
    matched = pickle.loads((folder / 'matched_partition.pickle').read_bytes())
    states = np.array(list(occupation_shells(12, matched['maximum_explicit_quanta'])), int)
    # Audit only the certified finite domain and the archived positive tails.
    energies = model.energies(states) - model.zero_point_cm
    minimum_increment = min(float(min(model.energies(states[states.sum(axis=1) < 4] + np.eye(12, dtype=int)[i])
                                     - model.energies(states[states.sum(axis=1) < 4]))) for i in range(12))
    gaps = matched['tail_frequencies_cm']
    audit = {'well_certified_total_quanta': 4, 'finite_states': len(states),
             'minimum_finite_domain_increment_cm': minimum_increment,
             'minimum_archived_tail_gap_cm': float(gaps[np.isfinite(gaps)].min()),
             'all_tail_gaps_positive': bool(np.all(gaps > 0)),
             'well_WL_diagnostics': json.loads((folder / 'statistics.json').read_text()),
             'policy': 'finite certified polynomial states plus disjoint positive linear tails; no polynomial extrapolation beyond the certified occupation domain'}
    extra = []
    for label in ('C_O', 'OH_orientation'):
        levels = np.load(molecular / 'output/master_equation/complete_complex_density' / (label + '_12SAM_DVR.npz'))['levels_cm']
        extra.append((levels - levels[0], np.full(len(levels), 1 / 3 if label == 'C_O' else 1.)))
    for label in ('fragment_separation', 'fragment_COM_azimuth', 'fragment_COM_polar', 'second_OH_tilt'):
        levels = np.load(molecular / 'output/master_equation/soft_motions' / (label + '_DVR.npz'))['levels_cm']
        extra.append((levels - levels[0], np.ones(len(levels))))
    internal_path = out / 'harmonic_well_internal.npz'
    if internal_path.exists():
        internal = np.load(internal_path)['counts']
    else:
        harmonic_spectra = [(w * np.arange(int(maximum / w) + 1), np.ones(int(maximum / w) + 1))
                            for w in preparation['harmonic_frequencies_cm']]
        internal = assemble_internal_counts([0.], [1.], bin_width_cm=step,
                    maximum_energy_cm=maximum, extra_spectra=harmonic_spectra + extra)
        np.savez_compressed(internal_path, counts=internal)
    # Original rotor labels are explicit in their per-level (2J+1)/sigma weights.
    rotation = np.load(molecular / 'complete_rates_input/output/rate_assembly/RC/quantum_rotor.npz')
    angular = np.rint((rotation['weights'] / rotation['weights'][0] - 1) / 2).astype(int)
    keep = angular <= 200
    labels, well_counts = convolve_resolved_rotation(internal, step, rotation['energies_cm'][keep],
                rotation['weights'][keep], angular[keep], maximum_bins=len(internal))
    well = request['wells'][0]
    energy = np.asarray(well['energy_cm'])
    j = np.asarray(well['J']).astype(int)
    origin = request['provenance']['complex_ground_relative_reactants_cm']
    indices = np.rint((energy - origin) / step).astype(int)
    new_counts = well_counts[j, indices]
    active = new_counts > 0
    harmonic_request = copy.deepcopy(request)
    for key in ('energy_cm', 'width_cm', 'J'):
        harmonic_request['wells'][0][key] = np.asarray(well[key])[active].tolist()
    harmonic_request['wells'][0]['log_counts'] = np.log(new_counts[active]).tolist()
    harmonic_request['capture']['crp'] = np.asarray(request['capture']['crp'])[active].tolist()
    baseline_replay = []
    count_comparisons = []
    source_hashes = {str(request_path): digest(request_path), str(folder / 'HDC_model.pickle'): digest(folder / 'HDC_model.pickle')}
    # Load the demonstrated statistical assembler without executing its CLI.
    owner = molecular / 'shared_rates/frozen_reference_sctst_sct.py'
    node = next(n for n in ast.parse(owner.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'complete_statistics')
    namespace = dict(np=np, HC_OVER_KB_CM_K=1.4387768775039338, C_CM_S=2.99792458e10,
                     matched_occupation_partition=matched_occupation_partition,
                     convolve_discrete_measure=convolve_discrete_measure, simpson=simpson,
                     logsumexp=logsumexp, Path=Path, json=json, DEST=out)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(owner), 'exec'), namespace)
    assembler = namespace['complete_statistics']
    for channel_index, (name, ts, method) in enumerate((('methanol_CH', 'R1', 0), ('methanol_OH', 'R2', 0))):
        print('STATISTICS', name, flush=True)
        native_name = 'CH' if channel_index == 0 else 'OH'
        native_root = tight / 'dboc_ccsd_20261112'
        packet_path = native_root / (native_name + '.pickle')
        packet = pickle.loads(packet_path.read_bytes())
        d = packet['data']
        spectrum_path = native_root / (native_name + '_de2.5') / 'statistical_spectra.npz'
        bound = request['provenance']['native_channel_reference']['channels'][native_name]
        assert digest(spectrum_path) == bound['statistical_spectra_sha256']
        assert digest(packet_path) == bound['rotor_packet_sha256']
        channel_path = spectrum_path.parent / 'channel_spectra.npz'
        archived = np.load(spectrum_path)
        channel = np.load(channel_path)
        table = channel['cumulative'][:, method:method + 1, :]
        axis = channel['energy_cm'] - d['origin']
        # Replay every archived finite transmission and reuse its completed tail.
        original = np.einsum('s,sme->me', np.mean(d['weights'], axis=0), table)[0] + archived['occupation_tail'][method]
        denominator = max(float(abs(archived['cumulative_probability'][method]).max()), 1.)
        replay_error = float(abs(original - archived['cumulative_probability'][method]).max() / denominator)
        assert replay_error < 1e-12
        baseline_replay.append({'channel': name, 'relative_spectrum_error': replay_error})
        harmonic_dir = out / name
        cache = harmonic_dir / 'statistical_spectra.npz'
        if not cache.exists():
            nfpath = root / 'composite_barriers_20261104/UHF/molecular/complete_rates_input/output/rate_assembly' / (ts + '_TS_1') / 'normal_form.pickle'
            nf = pickle.loads(nfpath.read_bytes())
            frequencies = np.asarray(nf.field.signed_frequencies_cm)
            frequencies = frequencies[frequencies > 0]
            if len(frequencies) != len(d['model'].fundamentals_cm):
                raise ValueError('Harmonic and anharmonic stable-mode inventories differ')
            harmonic_model = HDCPolynomialEnergy(d['model'].zero_point_cm, frequencies,
                         np.zeros((len(frequencies), len(frequencies))), coordinate_id=d['model'].coordinate_id)
            shifts = harmonic_model.energies(d['states']) - d['model'].energies(d['states'])
            if max(energy) - float(min(shifts)) > axis[-1]:
                raise ValueError('Harmonic translation exceeds the archived transmission support')
            shifted = np.empty_like(table)
            for i, shift in enumerate(shifts):
                shifted[i, 0] = np.interp(axis - shift, axis, table[i, 0], left=0., right=table[i, 0, -1])
            hdata = dict(d, model=harmonic_model, output_directory=harmonic_dir,
                         extra_spectral_sectors=[], case=name + '_harmonic')
            # Keep the frozen finite-state statistical weights in both arms.
            assembler(hdata, axis + d['origin'], shifted)
            source_hashes[str(nfpath)] = digest(nfpath)
        harmonic = np.load(cache)
        # Preserve the same unsummed rotor blocks as the submitted flux handoff.
        aj = np.rint((np.asarray(d['rotation_weights']) / d['rotation_weights'][0] - 1) / 2).astype(int)
        selected = aj <= 200
        raw = harmonic['cumulative_probability'][0]
        jl, flux = convolve_resolved_rotation(raw, float(axis[1] - axis[0]),
                    np.asarray(d['rotation_energy'])[selected], np.asarray(d['rotation_weights'])[selected], aj[selected])
        # Independently reconstruct the submitted anharmonic flux on its
        # exact J/energy grid before using the paired harmonic translation.
        _, original_flux = convolve_resolved_rotation(original, float(axis[1] - axis[0]),
                    np.asarray(d['rotation_energy'])[selected], np.asarray(d['rotation_weights'])[selected], aj[selected])
        values = np.zeros(len(energy))
        replay_values = np.zeros(len(energy))
        for angular_label in labels:
            ids = np.flatnonzero(j == angular_label)
            row_index = np.flatnonzero(jl == angular_label)[0]
            source_axis = np.arange(flux.shape[1]) * float(axis[1] - axis[0])
            values[ids] = average_resolved_crp(source_axis,
                        flux[row_index], energy[ids], np.full(len(ids), step), closed_below_support=True)
            replay_values[ids] = average_resolved_crp(np.arange(original_flux.shape[1]) * float(axis[1] - axis[0]),
                        original_flux[row_index], energy[ids], np.full(len(ids), step), closed_below_support=True)
        supplied = np.asarray(request['product_channels'][channel_index]['crp'])
        final_replay_error = float(np.max(abs(replay_values - supplied)) / max(float(supplied.max()), 1.))
        baseline_replay[-1]['submitted_flux_relative_error'] = final_replay_error
        assert final_replay_error < 1e-10
        harmonic_request['product_channels'][channel_index]['crp'] = values[active].tolist()
        probes = [500., 1000., 3000., 6000.]
        count_comparisons.append({'channel': name, 'energies_cm': probes,
             'anharmonic_cumulative_probability': np.interp(probes, axis, original).tolist(),
             'harmonic_cumulative_probability': np.interp(probes, axis, raw).tolist()})
        for p in (packet_path, spectrum_path, channel_path):source_hashes[str(p)] = digest(p)
    rows = []
    # All conditions use the demonstrated independent-J population route.
    for label, candidate in (('anharmonic', request), ('harmonic', harmonic_request)):
        result_path = out / (label + '_network.json')
        if result_path.exists():
            result = json.loads(result_path.read_text())
        else:
            case = copy.deepcopy(candidate)
            case['temperatures_K'] = [298., 500.]
            case['pressures_Pa'] = [0., 1e5]
            case['capture']['reactant_log_partition_per_cm3'] = [request['capture']['reactant_log_partition_per_cm3'][request['temperatures_K'].index(t)] for t in case['temperatures_K']]
            case['execution'] = dict(workers=1, threads_per_worker=1, cpu_budget=1,
                independent_angular_blocks=True, checkpoint_directory=str(out / (label + '_checkpoints')))
            result = run_request(case)
            write_json(result_path, result)
        for r in result['rows']:
            rates = r['rates_cm3_molecule_s']
            a = rates['H2O+CH2OH'];b = rates['H2O+CH3O']
            rows.append({'model': label, 'temperature_K': r['temperature_K'], 'pressure_Pa': r['pressure_Pa'],
                         'CH2OH': a, 'CH3O': b, 'total': a + b, 'CH3O_fraction': b / (a + b),
                         'residual': r['stationary_relative_residual'], 'closure': r['flux_closure']})
    reference_log = np.asarray(well['log_counts'])
    count_probes = []
    for e in (0., 1000., 3000., 6000.):
        index = int(np.argmin(abs(energy - e)))
        count_probes.append({'energy_cm': float(energy[index]), 'J': int(j[index]),
             'anharmonic_count': float(np.exp(reference_log[index])), 'harmonic_count': float(new_counts[index])})
    result = {'host': host, 'new_electronic_jobs': 0, 'driver_sha256': digest(__file__),
              'source_sha256': source_hashes, 'baseline_spectrum_replay': baseline_replay,
              'well_count_comparisons': count_probes, 'transition_state_count_comparisons': count_comparisons,
              'regularization_audit': audit, 'rows': rows,
              'scope': 'controlled statistical-excitation comparison at fixed zero-point thresholds and reactant normalization; occupation-resolved transmission shapes are reused with energy translations, not recalculated; LAM, rotation, capture, barriers and bath are unchanged',
              'passed': bool(all(x['relative_spectrum_error'] < 1e-12 and x['submitted_flux_relative_error'] < 1e-10 for x in baseline_replay) and
                             all(x['residual'] < 1e-7 and x['closure'] < 1e-7 for x in rows))}
    write_json(out / 'statistics.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify_host()
    completed = args.output.resolve() / 'statistics.json'
    if completed.exists():
        print('REUSED COMPLETED CHECKPOINT', completed)
        return
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        result = run(args.root.resolve(), args.output.resolve())
    print('STATISTICAL COMPARISON', result['passed'], flush=True)
    if not result['passed']:raise SystemExit(1)


if __name__ == '__main__':main()
