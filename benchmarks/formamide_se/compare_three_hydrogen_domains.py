"""Compare physical DVR domains at unchanged mesh spacing and contraction.

This report does not qualify extrapolated PES values or a final hybrid DeltaVib.
"""
import hashlib
import json
import os

import numpy as np
from fit_three_hydrogen_surface import BASE, save


def main():
    if 'oracle' not in os.uname().nodename and os.uname().nodename != 'Mac.homenet.telecomitalia.it':
        raise RuntimeError('Remote numerical work only')
    names = json.loads(os.environ.get('FAM_DOMAIN_COMPARISON_NAMES',
        '["DVR_3D_domain_candidate_v3_33","DVR_3D_HCO_wall_A_v3",'
        '"DVR_3D_HCO_wall_B_v3","DVR_3D_HCO_wall_F_v3","DVR_3D_all_walls_D_v3"]'))
    if os.environ.get('FAM_DOMAIN_COMPARISON_PAIRS'):
        pairs = json.loads(os.environ['FAM_DOMAIN_COMPARISON_PAIRS'])
    elif os.environ.get('FAM_DOMAIN_COMPARISON_NAMES'):
        pairs = list(zip(names, names[1:]))
    else:
        pairs = [(names[0], names[1]), (names[1], names[2]),
                 (names[2], names[3]), (names[2], names[4])]
    domains = []
    pending = []
    for name in names:
        folder = BASE / name
        status = json.loads((folder / 'status.json').read_text()) if (folder / 'status.json').exists() else {}
        if status.get('stage') != 'diagnostic_complete':
            pending.append(dict(name=name, stage=status.get('stage', 'missing')))
            continue
        path = folder / 'results.json'
        rows = json.loads(path.read_text())
        for row in rows:
            levels = folder / f"grid{row['grid']}_states{row['retained_states']}_levels.json"
            if json.loads(levels.read_text())['kinetic_convention'] != 'matrix.lock.primitive_kinetic_flux.v3':
                raise RuntimeError('Mixed kinetic conventions in domain comparison')
        selected = next(row for row in rows if row['retained_states'] == 120)
        shape = selected.get('grid_shape', [selected['grid']] * 3)
        walls = np.array(selected['physical_Dirichlet_walls_q'])
        mesh = np.diff(walls, axis=1).ravel() / (np.array(shape) + 1)
        low = next(row for row in rows if row['retained_states'] == 80)
        domains.append(dict(name=name, grid_shape=shape, walls_q=walls.tolist(),
            mesh_spacing_q=mesh.tolist(), ABC_MHz=selected['effective_ABC_MHz'],
            reduced_DVR_minus_planar_Be_MHz=selected['DVR_minus_planar_Be_MHz'],
            first_gap_cm=selected['J0_gaps_cm'][1],
            state80_to120_change_MHz=(np.array(selected['effective_ABC_MHz']) - low['effective_ABC_MHz']).tolist(),
            ground_probability_outside_sampled_convex_hull=selected['ground_probability_outside_sampled_convex_hull'],
            ground_probability_beyond_sampled_axis_extents=selected.get('ground_probability_beyond_sampled_axis_extents'),
            model_sha256=selected['potential_model_sha256'],
            results_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    changes = []
    index = {row['name']: row for row in domains}
    for previous_name, current_name in pairs:
        if previous_name not in index or current_name not in index:
            continue
        previous, current = index[previous_name], index[current_name]
        if previous['model_sha256'] != current['model_sha256']:
            raise RuntimeError('Different potential models cannot isolate wall sensitivity')
        if not np.allclose(previous['mesh_spacing_q'], current['mesh_spacing_q'], rtol=0, atol=1e-12):
            raise RuntimeError('Different mesh spacings cannot isolate wall sensitivity')
        changes.append(dict(previous=previous['name'], current=current['name'],
            changed_coordinate_axes=np.flatnonzero(np.any(abs(np.array(current['walls_q']) - previous['walls_q']) > 1e-12, axis=1)).tolist(),
            ABC_change_MHz=(np.array(current['ABC_MHz']) - previous['ABC_MHz']).tolist(),
            first_gap_change_cm=current['first_gap_cm'] - previous['first_gap_cm']))
    result = dict(domains=domains, successive_domain_changes=changes, pending=pending,
        same_mesh_spacing=True, retained_states=120, new_QM_jobs=0,
        final_DeltaVib_ready=False,
        limitations=['Domain sensitivity is separated from mesh and contraction sensitivity.',
                     'Analytic continuation remains a model uncertainty; these are reduced-DVR diagnostics.'])
    save(BASE / 'domain_expansion_comparison.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
