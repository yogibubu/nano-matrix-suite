#!/usr/bin/env python3
"""Independent native TDA fluctuation controls for the APOC-PMM ensemble."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from matrix_link.electronic_pmm import read_gdv_tda_checkpoint
from matrix_apoc.pmm import assign_pmm_roots, tda_transition_overlaps

HARTREE_TO_EV = 27.211386245988


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory', type=Path)
    p.add_argument('--host', required=True)
    p.add_argument('--gdv', required=True)
    args = p.parse_args(); root = args.run_directory
    plan = json.loads((root/'control_plan.json').read_text())
    result = []
    # Reference artifacts can be copied to the host without changing the checkpoints.
    for control in plan['controls']:
        if control['host'] != args.host: continue
        point = control['id']; tag = control['cluster']
        checkpoint = root/'controls'/f'{point}.chk'
        if not checkpoint.exists(): continue
        # A saved checkpoint alone does not certify convergence. Require this Link1
        # section to have completed before accepting any state from its checkpoint.
        text = (root/'controls'/'controls.log').read_text()
        completed = text.split('Normal termination')[:-1]
        if not any(f'%Chk={point}.chk' in block for block in completed): continue
        data = read_gdv_tda_checkpoint(checkpoint, root/'direct_exports'/point, gdv_executable=args.gdv)
        with np.load(root/'references'/tag/'reference.npz', allow_pickle=False) as z:
            c, x, occupied, virtual, eref = (z[k] for k in ('coefficients', 'amplitudes', 'occupied', 'virtual', 'excitation_energies_hartree'))
        active = np.unique(occupied); arrivals = np.unique(virtual)
        active2 = np.unique(data['occupied']); arrivals2 = np.unique(data['virtual'])
        cross = c.T @ data['overlap'] @ data['coefficients']
        left = x.reshape(len(x), len(active), len(arrivals))
        right = data['amplitudes'].reshape(len(data['amplitudes']), len(active2), len(arrivals2))
        soo = cross[np.ix_(active, active2)]; svv = cross[np.ix_(arrivals, arrivals2)]
        score = tda_transition_overlaps(left, right, soo, svv)
        order = assign_pmm_roots(score)
        edirect = data['excitation_energies_hartree'][order]
        row = dict(id=point, cluster=tag, role=control['role'], frame_index=control['frame_index'],
                   frame_id=control['frame_id'], descriptor_distance_angstrom=control['descriptor_distance_angstrom'])
        for state, index in [('Lb', 1), ('La', 0)]:
            value = float(abs(score[index, order[index]]))
            other = np.delete(abs(score[index]), order[index])
            row.update({f'{state}_direct_fluctuation_ev': float((edirect[index]-eref[index])*HARTREE_TO_EV),
                        f'{state}_transition_density_overlap': value,
                        f'{state}_assignment_row_margin': value-float(other.max()),
                        f'{state}_direct_root': int(order[index])+1})
        result.append(row); print(json.dumps(row), flush=True)
    (root/'direct_control_results.json').write_text(json.dumps(result, indent=2)+'\n')
    if (root/'results'/'ensemble.npz').exists():
        with np.load(root/'results'/'ensemble.npz') as z:
            correction = z['fluctuations_ev']
            model = str(z['model']) if 'model' in z else 'legacy-centroid-reference'
            identity = str(z['pmm_cache_identity_sha256']) if 'pmm_cache_identity_sha256' in z else ''
        for row in result:
            row['pmm_model'] = model
            row['pmm_cache_identity_sha256'] = identity
            for state, index in [('Lb', 0), ('La', 1)]:
                row[f'{state}_PMM_fluctuation_ev'] = float(correction[row['frame_index'], index])
                row[f'{state}_error_ev'] = row[f'{state}_PMM_fluctuation_ev']-row[f'{state}_direct_fluctuation_ev']
        (root/'direct_control_results.json').write_text(json.dumps(result, indent=2)+'\n')
        if result:
            with (root/'direct_control_results.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(result[0])); w.writeheader(); w.writerows(result)


if __name__ == '__main__': main()
