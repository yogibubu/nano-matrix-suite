"""Replay an archived molecular field; no electronic jobs or cascade propagation.

The graph thresholds are physical approximation controls, not fitted corrections.
Only the archived finite cold/spectator domain is compared.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from math import comb

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
sys.path.insert(0, str(ROOT/'benchmarks/gvpt2_rates'))
from qualify_selected_acquisition import load_case
from matrix_gaussian.parsers import read_gaussian_log_geometry
from matrix_chem.symmetry import analyze_molecular_symmetry, cartesian_operation_matrix
from matrix_trinity.curvilinear_vpt2 import sonic_vpt2_x_matrix
from matrix_trinity.mode_blocks import VibrationalModePartition, solve_mode_blocks
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
from matrix_trinity.mode_blocks import _column
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, SonicGVPT2Result, _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.targeted_polyads import _decode


def load_internal(directory):
    names = ('harmonic_sonic','cubic_sonic','quartic_sonic','metric_sonic',
             'metric_first_sonic','metric_second_sonic','pseudopotential_cm')
    with np.load(directory/'internal_field.npz') as z:
        field = SonicVPT2Input(**{name:z[name] for name in names}, quartic_coverage='semidiagonal')
    raw = json.loads((directory/'polyads.json').read_text(), object_hook=_decode)['result']
    raw['states'] = tuple(map(tuple, raw['states']))
    for key in ('frequencies_cm','deperturbed_cm','energies_cm','fundamentals_cm'):
        raw[key] = np.asarray(raw[key])
    for key in ('blocks','resonances'):
        raw[key] = tuple(raw[key])
    with np.load(directory/'internal_dipole.npz') as z:
        arrays = [z[key] for key in ('D1','D2','D3')]
        if not all(key in z for key in ('D1_M','D2_M','D3_M')):
            raise ValueError('internal M comparison requires transported linear-surface curvature derivatives')
        joint = [np.concatenate((array,z[key])) for array,key in zip(arrays,('D1_M','D2_M','D3_M'))]
    return field, SonicGVPT2Result(**raw), SonicPropertyDerivatives(*joint), _modalize_sonic_field(field)


def benchmark_full(case, output, internal=None):
    """Time fresh accelerated contractions against the independent saved orders."""
    field, result, dipole, modal = load_case(case) if internal is None else load_internal(internal)
    saved = np.load(case/'ch_comparison/comparison.npz')
    start = perf_counter()
    prop = NativeResonantProperty.from_gvpt2(result, field, dipole, modalized=modal,
                                          maximum_work=1000000000)
    build = perf_counter()-start
    states = np.asarray(result.states)
    bare, values = {}, []
    start = perf_counter()
    for row, (upper, lower) in enumerate(saved['pairs']):
        ni, ci = _column(result, lower)
        nf, cf = _column(result, upper)
        moment = np.zeros((3, 6), complex)
        for i, a in zip(ni, ci):
            for j, b in zip(nf, cf):
                source, target = sorted((int(i), int(j)), key=lambda k: (sum(states[k]), k))
                key = source, target
                if key not in bare:
                    bare[key] = prop.moments(states[source:source+1], states[target:target+1])[0]
                value = bare[key] if source == i else bare[key].conj()
                moment += a*b.conjugate()*value
        values.append(moment)
        if row % 10 == 0:
            print('full moments', row+1, '/', len(saved['pairs']), perf_counter()-start, flush=True)
    seconds = perf_counter()-start
    values = np.asarray(values)
    expected = np.concatenate((saved['moment_orders_au'], saved['linear_moment_orders_au']), axis=2)
    if internal is None:
        np.testing.assert_allclose(values, expected, atol=2e-12, rtol=2e-10)
    else:
        strengths = np.array([np.sum(abs(values[:, :, k:k+3].sum(axis=1))**2,axis=1) for k in (0,3)])
        pairs = saved['pairs']
        gaps = result.energies_cm[pairs[:,0]]-result.energies_cm[pairs[:,1]]
        rates = strengths*EINSTEIN_PER_CM3_AU2*gaps**3
        leading = np.sum(abs(values[:,0,:3])**2,axis=1)*EINSTEIN_PER_CM3_AU2*gaps**3
        np.savez_compressed(internal/'reference_comparison.npz',states=result.states,
            pairs=pairs,families=saved['families'],energies_cm=result.energies_cm,
            moment_orders_au=values[:,:,:3],linear_moment_orders_au=values[:,:,3:],
            rates_s_inverse=np.stack((rates[0],leading,rates[1])))
    output.mkdir(parents=True, exist_ok=True)
    report = dict(property_build_seconds=build, property_evaluation_seconds=seconds,
        pairs=len(values), bare_pairs=len(bare),
        max_absolute_moment_order_error_au=None if internal is not None else float(abs(values-expected).max()),
        peak_process_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),
        fresh_moments=True, disk_moment_cache=False, threads=1,
        compilation_included_in_first_evaluation=True,
        input_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (case/'field.npz', case/'dipole.npz', case/'ch_comparison/polyads.json', case/'ch_comparison/comparison.npz')})
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(output/'moments.npz', actual=values, expected=expected)
    print(json.dumps(report, indent=2), flush=True)


def symmetry(case):
    """Recover characters in the archived frame, without changing its tensors."""
    source = case.parents[1]/'sources/benzonitrile_revDSD_harmonic.out'
    geo = read_gaussian_log_geometry(source)
    group = analyze_molecular_symmetry(geo, distance_tolerance=1e-4,
                                      inertia_tolerance=1e-5, max_rotation_order=12)
    directions = np.load(case/'harmonic_reference.npz')['cartesian_directions']
    actions, physical, residuals = [], [], []
    for operation in group.operations:
        cart = cartesian_operation_matrix(operation.rotation,
                                         np.asarray(operation.permutation)-1)
        action = np.linalg.lstsq(directions, cart@directions, rcond=None)[0]
        ideal = np.diag(np.sign(np.diag(action)))
        residuals.append(float(np.max(abs(action-ideal))))
        if residuals[-1] > 1e-5:
            raise ValueError('this character-graph replay requires resolved one-dimensional irreps')
        actions.append(ideal)
        physical.append(operation.rotation)
    return tuple(actions), dict(point_group=group.point_group,
        modal_action_residuals=residuals,
        characters=np.array([np.diag(a) for a in actions]).T.tolist(),
        character_rounding_tolerance=1e-5, physical_actions=np.asarray(physical).tolist()), source


def classify(result, modal, x, cutoff, harmonic_tolerance, weak_singletons=False):
    n = len(modal[0])
    groups = [{i} for i in range(n)]
    edges = []

    def merge(modes):
        nonlocal groups
        touched = [g for g in groups if g & modes]
        merged = set().union(*touched)
        groups = [g for g in groups if not g & merged]+[merged]

    states = np.asarray(result.states)
    for edge in result.resonances:
        if edge['decision'] == 'accepted':
            modes = set(np.flatnonzero(states[edge['i']] != states[edge['j']]).tolist())
            merge(modes)
            edges.append(dict(reason='accepted reference resonance', modes=sorted(modes),
                              kind=edge['kind'], coupling_cm=edge['coupling_cm']))
    for i in range(n):
        for j in range(i+1, n):
            if abs(x[i, j]) > cutoff:
                merge({i, j})
                edges.append(dict(reason='nonresonant x screening', modes=[i, j],
                                  x_cm=float(x[i, j])))
    # Exact isolated rectilinear PT2 ladder correction. This is a classification
    # score only; no shift is added back to the block Hamiltonian.
    w, _, f3, f4, g1, g2 = modal
    ids = np.arange(n)
    shift = f4[ids, ids, ids, ids]/8 - 5*f3[ids, ids, ids]**2/(24*w)
    if np.any(g1) or np.any(g2):
        from matrix_trinity.mode_blocks import _modal_field
        isolated = solve_mode_blocks(_modal_field(w,(f3,f4,g1,g2),'semidiagonal'),
            VibrationalModePartition(n,diagonal_modes=tuple(range(n))),coordinate_id='isolated-screen',
            max_quanta=3,solver_options={'resonance_policy':'none','max_mode_quanta':3})
        shift = np.array([r.fundamentals_cm[0] for r in isolated.results])-w
    if weak_singletons:
        # An inexpensive diagonal influence screen: only nonresonant singleton
        # modes are eligible. The subsequent whole-domain comparison, not this
        # necessary condition alone, decides whether the cut is acceptable.
        eligible = {next(iter(g)) for g in groups if len(g) == 1}
        influence = abs(result.fundamentals_cm-w-shift)
        isolated = {i for i in eligible if influence[i] <= 5.}
        active = set(range(n))-isolated
        groups = [active]+[{i} for i in sorted(isolated)]
    max_n = states.max(axis=0)
    ladder_score = abs(shift)*max_n*(max_n+1)/2
    single = [next(iter(g)) for g in groups if len(g) == 1]
    harmonic = tuple(i for i in single if ladder_score[i] <= harmonic_tolerance)
    diagonal = tuple(i for i in single if i not in harmonic)
    partition = VibrationalModePartition(n, tuple(tuple(sorted(g)) for g in groups if len(g)>1),
                                         diagonal, harmonic)
    return partition, dict(edges=edges, isolated_fundamental_shift_cm=shift.tolist(),
        isolated_ladder_max_error_cm=ladder_score.tolist(),
        x_edge_threshold_cm=None if not np.isfinite(cutoff) else cutoff,
        harmonic_ladder_tolerance_cm=harmonic_tolerance)


def metrics(reference, actual):
    return dict(reference_sum=float(reference.sum()), reduced_sum=float(actual.sum()),
        relative_sum_error=float(actual.sum()/reference.sum()-1),
        relative_L1=float(abs(actual-reference).sum()/abs(reference).sum()),
        max_absolute_error=float(abs(actual-reference).max()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--coupling-threshold', type=float, default=float('inf'))
    p.add_argument('--harmonic-tolerance', type=float, default=1.)
    p.add_argument('--energies-only', action='store_true')
    p.add_argument('--full-reference', action='store_true')
    p.add_argument('--weak-singletons', action='store_true')
    p.add_argument('--internal', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.full_reference:
        benchmark_full(a.case, a.output, a.internal)
        return
    start = perf_counter()
    field, result, dipole, modal = load_case(a.case) if a.internal is None else load_internal(a.internal)
    with np.load(a.case/'field.npz') as tensors:
        for key in ('metric_first_cm', 'metric_second_cm'):
            if key in tensors and np.any(tensors[key]):
                raise ValueError('loader must not silently discard a nonzero archived metric')
    actions, symmetry_report, symmetry_source = symmetry(a.case)
    x = sonic_vpt2_x_matrix(field)
    partition, selection = classify(result, modal, x, a.coupling_threshold, a.harmonic_tolerance,
                                    a.weak_singletons)
    selection['weak_singletons_influence_screen_cm'] = 5. if a.weak_singletons else None
    partition.validate_symmetry(actions)
    # The reference contains small symmetry leakage from the transported jets.
    # Record it, retain the original tensors, and use characters only to check
    # the block decomposition. Do not create a different projected reference.
    residuals = []
    for tensor in modal[2:]:
        norm = max(float(np.linalg.norm(tensor)), np.finfo(float).tiny)
        errors = []
        for action in actions:
            signs = np.diag(action)
            factor = signs
            for _ in range(tensor.ndim-1):
                factor = np.multiply.outer(factor, signs)
            errors.append(float(np.linalg.norm(tensor*(factor-1))/norm))
        residuals.append(max(errors))
    symmetry_report['mechanical_relative_invariance_residuals'] = residuals
    property_residuals = []
    for rank, tensor in enumerate((dipole.first[:3], dipole.second[:3], dipole.third[:3]), 1):
        errors = []
        for action, physical in zip(actions, symmetry_report['physical_actions']):
            signs = np.diag(action)
            factor = signs
            for _ in range(rank-1):
                factor = np.multiply.outer(factor, signs)
            rotated = np.einsum('ab,b...->a...', physical, tensor)
            errors.append(float(np.linalg.norm(rotated-tensor*factor)/max(np.linalg.norm(tensor), 1e-300)))
        property_residuals.append(max(errors))
    symmetry_report['dipole_relative_equivariance_residuals'] = property_residuals
    projected_states = [tuple(sorted({tuple(s[i] for i in block) for s in result.states},
                                    key=lambda s: (sum(s), s))) for block in partition.blocks]
    prep = perf_counter()-start
    start = perf_counter()
    model = solve_mode_blocks(field, partition, coordinate_id='archived-common-rdsd',
        max_quanta=3, max_states_per_block=1024,
        candidate_states_per_block=projected_states,
        solver_options=dict(resonance_policy='gdv', max_mode_quanta=3))
    solve_seconds = perf_counter()-start
    configs = np.array([[r.states.index(tuple(state[i] for i in block))
                        for block, r in zip(partition.blocks, model.results)]
                        for state in result.states])
    energies = model.energies(configs)
    saved = np.load(a.case/'ch_comparison/comparison.npz' if a.internal is None or a.energies_only else a.internal/'reference_comparison.npz')
    np.testing.assert_array_equal(saved['states'], result.states)
    if a.internal is None or not a.energies_only:
        np.testing.assert_allclose(saved['energies_cm'], result.energies_cm, atol=1e-10)
    pairs, families = saved['pairs'], saved['families']
    ref_gaps = result.energies_cm[pairs[:, 0]]-result.energies_cm[pairs[:, 1]]
    gaps = energies[pairs[:, 0]]-energies[pairs[:, 1]]
    units = np.eye(partition.mode_count, dtype=int)
    fundamental_rows = [result.states.index(tuple(s)) for s in units]
    report = dict(partition=partition.as_dict(), selection=selection, symmetry=symmetry_report,
        preparation_seconds=prep, solve_seconds=solve_seconds,
        local_state_counts=[len(r.states) for r in model.results], reference_states=len(result.states),
        reference_solver_timings=result.diagnostics['timings_s'],
        fundamental_error_cm=(energies[fundamental_rows]-result.fundamentals_cm).tolist(),
        state_energy_max_error_cm=float(abs(energies-result.energies_cm).max()),
        gap_errors={str(f): dict(max_cm=float(abs(gaps[families==f]-ref_gaps[families==f]).max()),
            rms_cm=float(np.sqrt(np.mean((gaps[families==f]-ref_gaps[families==f])**2))))
            for f in np.unique(families)}, diagnostics=model.diagnostics,
        model_id=model.model_id, new_electronic_jobs=0, cascade_restarted=False,
        domain='Archived 123-state cold and mode-1 spectator inventory; no cascade claim',
        property_model='Supplied D1, D2, repeated-index-model D3, all mixed block terms retained',
        screening='Unregularized algebraic x is only a conservative connectivity proxy; resonance edges use saved GDV decisions. No x is added to energies.',
        input_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (a.case/'field.npz', a.case/'dipole.npz', a.case/'harmonic_reference.npz',
             a.case/'ch_comparison/polyads.json', a.case/'ch_comparison/comparison.npz', symmetry_source)},
        implementation_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), ROOT/'packages/matrix-trinity/src/matrix_trinity/mode_blocks.py',
                         ROOT/'packages/matrix-trinity/src/matrix_trinity/native_resonant_property.py')})
    if a.internal is not None:
        report['coordinate_model'] = 'curvilinear internal ESALC-I'
        report['input_sha256'].update({str(path):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (a.internal/'internal_field.npz',a.internal/'internal_dipole.npz',a.internal/'polyads.json')})
    # Mirror the factorized provider's conservative packed-storage guard. This
    # is an upper bound, not measured memory, and can exceed actual RSS greatly.
    factors = [set() for _ in partition.blocks]
    mapping = {mode: (b, j) for b, block in enumerate(partition.blocks) for j, mode in enumerate(block)}
    mixed_audit = {}
    for rank, array in enumerate((dipole.first, dipole.second, dipole.third), 1):
        mixed_count = 0
        mixed_norm2 = 0.
        for indices in np.argwhere(np.any(array != 0, axis=0)):
            local = {}
            for mode in sorted(map(int, indices)):
                b, j = mapping[mode]
                local.setdefault(b, []).append(j)
            if len(local)>1:
                mixed_count += 1
                mixed_norm2 += float(np.sum(abs(array[(slice(None), *indices)])**2))
            for b, ids in local.items():
                factors[b].add(tuple(ids))
        mixed_audit[f'D{rank}'] = dict(retained_mixed_tensor_entries=mixed_count,
                                      retained_mixed_norm=float(np.sqrt(mixed_norm2)))
    report['mixed_electrical_derivatives'] = mixed_audit
    canonical_field = io.BytesIO()
    with np.load(a.case/'field.npz') as archive:
        np.savez_compressed(canonical_field, **{key: archive[key] for key in
            ('frequencies_cm', 'cubic_cm', 'semidiagonal_quartic_cm')})
    report['potential_only_archive_sha256'] = hashlib.sha256(canonical_field.getvalue()).hexdigest()
    report['potential_only_archive_note'] = 'Removing the two explicitly zero metric arrays reproduces the original cascade input archive byte for byte.'
    report['property_workspace_upper_bound_MiB'] = sum(
        comb(2*len(block)+4, 4)*max(1, len(fs))*16
        for block, fs in zip(partition.blocks, factors))/1024**2
    def save():
        report['peak_process_rss_MiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
        (a.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    save()
    print('energies ready', report['gap_errors'], 'local states', report['local_state_counts'], flush=True)
    if a.energies_only:
        return
    start = perf_counter()
    prop = model.properties(dipole, coordinate_id=model.coordinate_id,
                            maximum_workspace_bytes=1024**3)
    report['property_build_seconds'] = perf_counter()-start
    print('property ready', report['property_build_seconds'], flush=True)
    start = perf_counter()
    moments = []
    # The accelerated native provider and local caches are reused across rows.
    for row, (upper, lower) in enumerate(pairs):
        moments.append(prop.moments(configs[lower:lower+1], configs[upper:upper+1])[0])
        if row % 10 == 0:
            print('moments', row+1, '/', len(pairs), 'seconds', perf_counter()-start, flush=True)
    moments = np.asarray(moments)
    report['property_evaluation_seconds'] = perf_counter()-start
    # Repeat the identical request with the existing bounded local caches.
    start = perf_counter()
    repeated = prop.moments(configs[pairs[:, 1]], configs[pairs[:, 0]])
    report['property_warm_repeat_seconds'] = perf_counter()-start
    np.testing.assert_array_equal(repeated, moments)
    reference_moments = np.concatenate((saved['moment_orders_au'], saved['linear_moment_orders_au']), axis=2)
    ref_strength = np.array([np.sum(abs(reference_moments[:, :, k:k+3].sum(axis=1))**2, axis=1) for k in (0, 3)])
    strength = np.array([np.sum(abs(moments[:, :, k:k+3].sum(axis=1))**2, axis=1) for k in (0, 3)])
    rates = strength * EINSTEIN_PER_CM3_AU2*np.maximum(gaps, 0.)**3
    ref_rates = ref_strength * EINSTEIN_PER_CM3_AU2*ref_gaps**3
    # Independent saved probabilities validate ordering and coherent summation.
    np.testing.assert_allclose(ref_rates, saved['rates_s_inverse'][[0, 2]], atol=1e-10, rtol=1e-10)
    start = perf_counter()
    additive = model.properties(dipole, coordinate_id=model.coordinate_id,
        property_partition=partition, maximum_workspace_bytes=1024**3)
    additive_moments = additive.moments(configs[pairs[:, 1]], configs[pairs[:, 0]])
    additive_strength = np.array([np.sum(abs(additive_moments[:, :, k:k+3].sum(axis=1))**2, axis=1) for k in (0, 3)])
    additive_rates = additive_strength * EINSTEIN_PER_CM3_AU2*np.maximum(gaps, 0.)**3
    report['mixed_electrical_ablation_seconds'] = perf_counter()-start
    if a.internal is None:
        np.testing.assert_allclose(additive_moments[:, :, 3:], moments[:, :, 3:], atol=1e-14)
    report['mixed_electrical_ablation'] = {str(f): metrics(rates[0, families==f], additive_rates[0, families==f])
                                         for f in np.unique(families)}
    grid = np.linspace(2800., 3400., 2401)
    sigma = 10/np.sqrt(8*np.log(2))
    def profile(g):
        return np.exp(-.5*((grid[None]-g[:, None])/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
    spectra, reference_spectra = [], []
    report['comparisons'] = {}
    for family in np.unique(families):
        sel = families == family
        rs = ref_rates[:, sel]@profile(ref_gaps[sel])
        ss = rates[:, sel]@profile(gaps[sel])
        spectra.append(ss); reference_spectra.append(rs)
        report['comparisons'][str(family)] = {name: dict(
            rates_s_inverse=metrics(ref_rates[k, sel], rates[k, sel]),
            strengths_au=metrics(ref_strength[k, sel], strength[k, sel]),
            CH_profile_relative_L1=float(abs(ss[k]-rs[k]).sum()/rs[k].sum()),
            CH_profile_centroid_shift_cm=float(np.sum(grid*ss[k])/ss[k].sum()-np.sum(grid*rs[k])/rs[k].sum()))
            for k, name in enumerate(('M+E', 'M'))}
    np.savez_compressed(a.output/'comparison.npz', pairs=pairs, families=families,
        configurations=configs, reference_energies_cm=result.energies_cm, energies_cm=energies,
        gaps_cm=gaps, reference_gaps_cm=ref_gaps, moments=moments,
        additive_moments=additive_moments, additive_rates_s_inverse=additive_rates,
        reference_moments=reference_moments, strengths_au=strength, reference_strengths_au=ref_strength,
        rates_s_inverse=rates, reference_rates_s_inverse=ref_rates, grid_cm=grid,
        spectra=spectra, reference_spectra=reference_spectra)
    report['property_id'] = prop.property_id
    save()
    print(json.dumps(report['comparisons'], indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
