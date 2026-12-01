"""End-to-end nonpolynomial HDO PDVCI selection, dressing and resolved lines.

Only resident fitted fields are evaluated. Compute-host guard runs on import.
The candidate space is finite and independently controlled by --total.
"""
from pathlib import Path
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import time

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.sparse import block_diag, bmat, csc_matrix

from full_metric_benchmark_common import (
    require_compute_host, lobatto, cut_modals, product_configurations,
)
from matrix_trinity import RovibPointField, ContractedProductRule, FullMetricWeakForm
from matrix_pdvci import (
    DressedSelectionSettings, solve_dressed_selected_vci,
    second_order_effective_property,
)
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.herman_wallis import body_fixed_direction_cosines


class FiniteOperator:
    """Exact finite projection consumed by the existing PDVCI operator protocol."""
    def __init__(self, matrix, states, modes):
        self.matrix = csc_matrix(matrix)
        self.states = states
        self.modes = modes

    def sparse_matrix(self, states):
        if states != self.states:
            raise ValueError('finite projection requires its recorded candidate ordering')
        return self.matrix


def serial(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--total', type=int, default=12)
    parser.add_argument('--roots', type=int, default=20)
    parser.add_argument('--initial-total', type=int, default=3)
    parser.add_argument('--omit-bend-overtone', action='store_true',
        help='exclude every theta-modal overtone from initial P; test automatic recovery')
    parser.add_argument('--cases', nargs='+', default=['loose', 'medium', 'tight'])
    args = parser.parse_args()
    host = require_compute_host()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('preserved_hdo_reference', args.campaign/'hdo_full_metric_reference.py')
    ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
    field_path = args.campaign/'fitted_fields.json'
    field_hash = hashlib.sha256(field_path.read_bytes()).hexdigest()
    field = json.loads(field_path.read_text())['fields']['fine']
    coordinate_id = 'HDO:full-metric:internal:preserved-reference'
    def evaluator(points):
        g, ell, v, dip, _ = ref.geometry_fields(points, field)
        return RovibPointField(g, ell, v, dip, coordinate_id, 'preserved revDSD/3F12- PES/DMS')
    rows = product_configurations([16]*3, args.total)
    raw_path = args.output/f'candidate_N{args.total}.npz'
    if raw_path.exists():
        with np.load(raw_path) as saved:
            if str(saved['field_sha256']) != field_hash or not np.array_equal(saved['configurations'], rows):
                raise ValueError('checkpoint field/configuration mismatch')
            raw = {name: saved[name] for name in ('hamiltonian_cm', 'overlap', 'coriolis_cm', 'rotational_cm', 'dipole_debye')}
        print('RESUME', raw_path, flush=True)
    else:
        axes = [lobatto(36, bounds) for bounds in ref.DOMAINS['middle']]
        blocks, reference, reference_matrix = cut_modals(axes, np.array(field['reference_internal']), evaluator, 16)
        rule = ContractedProductRule(blocks, rows, evaluator, coordinate_id=coordinate_id,
            batch_size=256, maximum_workspace_bytes=8*1024**3)
        producer = FullMetricWeakForm(rule, reference_hamiltonian=reference_matrix(rows), reference_field=reference)
        raw = producer.project()
        np.savez_compressed(raw_path, **raw, configurations=rows, field_sha256=field_hash)
        print('ASSEMBLED', len(rows), flush=True)
    if np.max(abs(raw['overlap']-np.eye(len(rows)))) > 1e-10:
        raise ValueError('this finite-product validation requires orthonormal candidates')
    h = raw['hamiltonian_cm']; n = len(h)
    angular = np.array(angular_momentum_operators(1))
    h1 = np.kron(h, np.eye(3)).astype(complex)
    h1 += np.einsum('aij,akl->ikjl', raw['coriolis_cm'], angular).reshape(3*n,3*n)
    h1 += np.einsum('abij,akm,bml->ikjl', raw['rotational_cm'], angular, angular).reshape(3*n,3*n)
    phi = body_fixed_direction_cosines(0,1)
    d01 = np.einsum('aij,akl->ikjl', raw['dipole_debye'], phi).reshape(n,3*n)
    full_h = block_diag((h,h1),format='csc')
    full_d = bmat([[None,csc_matrix(d01)],[csc_matrix(d01.conj().T),None]],format='csc')
    states = tuple(tuple(map(int,row))+(0,0) for row in rows)+tuple(
        tuple(map(int,row))+(1,k) for row in rows for k in range(3))
    modes = tuple(object() for _ in range(5))
    hop = FiniteOperator(full_h,states,modes); dop = FiniteOperator(full_d,states,modes)
    initial = tuple(state for state in states if sum(state[:3]) <= args.initial_total
        and (not args.omit_bend_overtone or state[2] < 2))
    # Independent exact solve in each J block; no dressed reference vectors.
    el, ul = eigh(h,subset_by_index=(0,args.roots-1))
    eu, uu = eigh(h1,subset_by_index=(0,args.roots-1))
    order = np.argsort(np.r_[el,eu])[:args.roots]
    exact_e = np.r_[el,eu][order]
    exact_u = np.zeros((4*n,args.roots),complex)
    for column,index in enumerate(order):
        if index < args.roots: exact_u[:n,column] = ul[:,index]
        else: exact_u[n:,column] = uu[:,index-args.roots]
    exact_d = exact_u.conj().T@(full_d@exact_u)
    strengths = abs(exact_d[0])**2
    line_indices = np.flatnonzero(strengths > 1e-10)
    if len(line_indices) < 6:
        raise ValueError('not enough resolved reference lines in target space')
    settings = dict(
        loose=(1e-2,1e-5,1e-7), medium=(1e-4,1e-7,1e-9),
        tight=(1e-6,1e-9,1e-11), strict=(1e-8,1e-11,1e-13),
    )
    report = dict(host=host,field_sha256=field_hash,total_quanta=args.total,
        vibrational_candidates=n,rovibrational_candidates=4*n,target_roots=args.roots,
        initial_size=len(initial),reference_energies_cm=(exact_e-exact_e[0]).tolist(),
        reference_line_indices=line_indices.tolist(),reference_strengths_D2=strengths[line_indices].tolist(),
        omit_bend_overtone=args.omit_bend_overtone,
        method='existing solve_dressed_selected_vci on direct-sum J=0,1; one shared canonical wave operator transforms H and reduced E1 dipole; independent exact finite-candidate diagonalization',
        cases=[])
    grid_path = args.campaign/'full_metric_reference/fine_middle_g36_v64_c64_lines.json'
    grid_lines = [line for line in json.loads(grid_path.read_text())['lines'] if line['lower_J'] == 0]
    grid_comparison = []; unarchived_lines = []
    for index in line_indices:
        frequency = exact_e[index]-exact_e[0]
        if frequency < 100: continue  # pure rotational lines have no archived IR entry
        line = min(grid_lines,key=lambda line:abs(line['frequency_cm']-frequency))
        if abs(line['frequency_cm']-frequency) > 1:
            # The archived reference applies a reporting intensity cutoff.
            # Keep the weaker line in the exact/adaptive comparison, explicitly
            # exclude it from the separate comparison with archived grid lines.
            if strengths[index] >= min(line['strength_D2'] for line in grid_lines):
                raise ValueError('independent grid-reference line assignment failed')
            unarchived_lines.append(dict(root=int(index),frequency_cm=float(frequency),
                strength_D2=float(strengths[index])))
            continue
        grid_comparison.append(dict(root=int(index),upper_vibration=line['vib_root'],
            upper_level=line['upper_level'],frequency_cm=float(frequency),
            strength_D2=float(strengths[index]),
            frequency_error_cm=float(frequency-line['frequency_cm']),
            relative_strength_error=float(strengths[index]/line['strength_D2']-1)))
    report['independent_grid_comparison'] = dict(
        reference=grid_path.name,
        distinction='same middle-box finite grid/field; grid archive retains 64 vibrational states in J=1 whereas this direct product solve retains every candidate; separate from adaptive selection error',
        lines=grid_comparison,
        lines_below_archived_reporting_cutoff=unarchived_lines,
        maximum_line_frequency_error_cm=max(abs(line['frequency_error_cm']) for line in grid_comparison),
        maximum_relative_strength_error=max(abs(line['relative_strength_error']) for line in grid_comparison))
    report['source_sha256'] = {str(path.relative_to(Path(__file__).resolve().parents[1])):
        hashlib.sha256(path.read_bytes()).hexdigest() for path in [Path(__file__).resolve(),
        Path(__file__).resolve().parents[1]/'packages/matrix-pdvci/src/matrix_pdvci/selection.py',
        Path(__file__).resolve().parents[1]/'packages/matrix-pdvci/src/matrix_pdvci/targeted.py',
        Path(__file__).resolve().parents[1]/'packages/matrix-pdvci/src/matrix_pdvci/effective.py']}
    for name in args.cases:
        case_path = args.output/f'adaptive_N{args.total}_{name}.json'
        if case_path.exists():
            previous = json.loads(case_path.read_text())
            if (previous['field_sha256'] != field_hash or previous['roots'] != args.roots
                or previous['initial_total'] != args.initial_total
                or previous.get('omit_bend_overtone',False) != args.omit_bend_overtone):
                raise ValueError('adaptive checkpoint configuration mismatch')
            report['cases'].append(previous); print('RESUME',case_path.name,flush=True); continue
        energy, weight, prop = settings[name]
        config = DressedSelectionSettings(roots=args.roots,maximum_iterations=100,
            promotion_batch=24,energy_score_threshold_cm=energy,
            wavefunction_weight_threshold=weight,property_strength_threshold=prop,
            energy_convergence_cm=energy/10,maximum_external_amplitude=.15,workers=4)
        start = time.monotonic()
        result = solve_dressed_selected_vci(hop,states,initial,settings=config,selection_properties=(dop,))
        overlap = exact_u.conj().T@result.approximate_wavefunctions
        ii,jj = linear_sum_assignment(-abs(overlap)**2)
        match = jj[np.argsort(ii)]
        minimum_overlap = float(np.min(abs(overlap[np.arange(args.roots),match])**2))
        energies = result.energies_cm[match]; vectors = result.variational_eigenvectors[:,match]
        effective_d = second_order_effective_property(full_d,result.wave_operator)
        moments = vectors.conj().T@effective_d@vectors
        # Also test exact normalization of the same second-order wave images.
        image = result.wave_operator.embedding(4*n)@vectors
        normalized_d = image.conj().T@(full_d@image)
        bare_d = vectors.conj().T@full_d[np.ix_(result.variational_indices,result.variational_indices)]@vectors
        delta_e = (energies-energies[0])-(exact_e-exact_e[0])
        relative = abs(moments[0,line_indices])**2/strengths[line_indices]-1
        normalized_relative = abs(normalized_d[0,line_indices])**2/strengths[line_indices]-1
        bare_relative = abs(bare_d[0,line_indices])**2/strengths[line_indices]-1
        row = dict(name=name,field_sha256=field_hash,roots=args.roots,initial_total=args.initial_total,
            omit_bend_overtone=args.omit_bend_overtone,
            settings=asdict(config),converged=result.converged,selected=len(result.variational_indices),
            external=4*n-len(result.variational_indices),seconds=time.monotonic()-start,
            minimum_reference_overlap=minimum_overlap,maximum_origin_error_cm=float(np.max(abs(delta_e))),
            maximum_line_frequency_error_cm=float(np.max(abs(delta_e[line_indices]))),
            maximum_relative_strength_error=float(np.max(abs(relative))),
            maximum_exact_normalized_relative_strength_error=float(np.max(abs(normalized_relative))),
            maximum_undressed_relative_strength_error=float(np.max(abs(bare_relative))),
            line_relative_errors=relative.tolist(),line_frequency_errors_cm=delta_e[line_indices].tolist(),
            iterations=[asdict(item) for item in result.iterations],
            resonance_promotions=sum(len(item.resonance_promoted_states) for item in result.iterations),
            normalized_gram_error=float(np.max(abs(image.conj().T@image-np.eye(args.roots)))))
        np.savez_compressed(case_path.with_suffix('.npz'),selected=result.variational_indices,
            energies=energies,moments=moments,wavefunctions=result.approximate_wavefunctions[:,match])
        case_path.write_text(json.dumps(row,default=serial,indent=2)+'\n')
        report['cases'].append(row)
        (args.output/f'adaptive_N{args.total}_summary.json').write_text(json.dumps(report,default=serial,indent=2)+'\n')
        print('CASE', name, 'P',row['selected'],'Q',row['external'],'iterations',len(row['iterations']),
            'converged',row['converged'],'dnu',row['maximum_line_frequency_error_cm'],
            'dS/S',row['maximum_relative_strength_error'],'overlap',minimum_overlap,flush=True)
    final = report['cases'][-1]
    report['validation_tolerances'] = dict(line_frequency_cm=1e-5,relative_strength=1e-6,
        minimum_reference_overlap=.9999,normalized_gram_error=1e-10)
    report['passed'] = bool(final['converged'] and final['maximum_line_frequency_error_cm'] < 1e-5
        and final['maximum_relative_strength_error'] < 1e-6
        and final['maximum_exact_normalized_relative_strength_error'] < 1e-6
        and final['minimum_reference_overlap'] > .9999 and final['normalized_gram_error'] < 1e-10)
    if args.omit_bend_overtone:
        report['guard_recovered_bending_overtone'] = any(
            tuple(state[:3]) == (0,0,2) for item in final['iterations']
            for state in item['resonance_promoted_states'])
        report['passed'] = report['passed'] and report['guard_recovered_bending_overtone']
    (args.output/f'adaptive_N{args.total}_summary.json').write_text(json.dumps(report,default=serial,indent=2)+'\n')
    print('VALIDATION PASSED',report['passed'],'independent grid',report['independent_grid_comparison'],flush=True)
    if not report['passed']: raise SystemExit('final adaptive case failed the recorded acceptance tolerances')


if __name__ == '__main__': main()
