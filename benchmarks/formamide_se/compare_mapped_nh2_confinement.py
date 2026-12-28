"""Separate mapped-grid discretization, state truncation and NH2 wall effects."""
import hashlib
import json
import os
import numpy as np
from fit_three_hydrogen_surface import BASE, save


def limit(left, right):
    h2 = np.array([1/left['k']**2, 1/right['k']**2])
    values = np.array([left['ABC_MHz'], right['ABC_MHz']])
    return np.linalg.solve(np.column_stack([np.ones(2), h2]), values)[0]


def main():
    if 'oracle' not in os.uname().nodename and os.uname().nodename != 'Mac.homenet.telecomitalia.it':
        raise RuntimeError('Remote numerical analysis only')
    folder = BASE/'mapped_NH2'
    large = os.environ.get('FAM_MAPPED_LARGE_TAG', 'R22')
    small = os.environ.get('FAM_MAPPED_SMALL_TAG', 'R21')
    data, pending, provenance = {}, [], []
    for tag, k in [(large, 2), (large, 3), (large, 4), (small, 3), (small, 4)]:
        name = f'{tag}_k{k}'
        source = folder/name
        status = json.loads((source/'status.json').read_text())
        if status['stage'] != 'diagnostic_complete':
            pending.append(dict(name=name, stage=status['stage']))
            continue
        rows = json.loads((source/'results.json').read_text())
        high = next(row for row in rows if row['retained_states'] == 120)
        low = next(row for row in rows if row['retained_states'] == 80)
        p = json.loads((source/'request_provenance.json').read_text())
        if high['grid_shape'] != [12*k-1, 10*k-1, 16*k-1]:
            raise ValueError('Refinement grids do not have a common spacing scale')
        provenance.append(tuple(p[key] for key in ('potential_sha256', 'domain_owner_sha256', 'kinetic_function_sha256')))
        data[name] = dict(tag=tag, k=k, grid_shape=high['grid_shape'],
            domain=high['domain'], ABC_MHz=high['effective_ABC_MHz'],
            ground_energy_cm=high['ground_energy_cm'], first_gap_cm=high['J0_gaps_cm'][1],
            state80_to120_change_MHz=(np.array(high['effective_ABC_MHz'])-low['effective_ABC_MHz']).tolist(),
            computational_face_probability=high['outer_15percent_computational_face_probability'],
            outside_sampled_hull_probability=high['ground_probability_outside_sampled_hull'],
            results_sha256=hashlib.sha256((source/'results.json').read_bytes()).hexdigest())
    if len(set(provenance)) > 1:
        raise RuntimeError('Potential or numerical owners changed between domains')
    result = dict(variants=data, pending=pending, all_requested_cases_complete=not pending,
        numerical_control_threshold_MHz=.01, new_QM_jobs=0,
        final_DeltaVib_ready=False, numerical_NH2_confinement_passed=False,
        interpretation='Observed numerical changes at fixed analytic PES; no statistical error bars or electronic-model error estimate.')
    if not pending:
        large_23 = limit(data[f'{large}_k2'], data[f'{large}_k3'])
        large_34 = limit(data[f'{large}_k3'], data[f'{large}_k4'])
        small_34 = limit(data[f'{small}_k3'], data[f'{small}_k4'])
        mesh_change = large_34-large_23
        domain_change = large_34-small_34
        truncation = max(max(abs(np.array(row['state80_to120_change_MHz']))) for row in data.values())
        passed = max(abs(mesh_change)) < .01 and max(abs(domain_change)) < .01 and truncation < .01
        result.update(large_domain_pairwise_h2_limits_MHz=[large_23.tolist(), large_34.tolist()],
            small_domain_h2_limit_MHz=small_34.tolist(),
            mesh_extrapolation_change_MHz=mesh_change.tolist(),
            domain_change_after_h2_extrapolation_MHz=domain_change.tolist(),
            largest_state80_to120_change_MHz=float(truncation),
            numerical_NH2_confinement_passed=bool(passed))
    save(folder/os.environ.get('FAM_CONFINEMENT_SUMMARY', 'confinement_summary.json'), result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
