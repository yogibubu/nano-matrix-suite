#!/usr/bin/env python3
"""Diagnose induced electronic response from already completed GDV jobs.

This is not a production PMM model: the native per-configuration Fock matrices
are used only to identify the missing response, not to predict unseen frames.
No electronic calculation or fitted coefficient is introduced.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from matrix_apoc.electrostatic_pmm import project_tda_one_body, diagonalize_pmm
from matrix_gaussian.scf_checkpoint import packed_symmetric_to_square

EV = 27.211386245988


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory', type=Path)
    args = p.parse_args(); root = args.run_directory
    with np.load(root/'reference_isolated/reference.npz') as z:
        native_c = z['coefficients']
    with np.load(root/'reference_exact/reference.npz') as z:
        ref = dict(z)
    c = ref['coefficients']
    transform = np.linalg.solve(native_c.T, c.T).T
    params = {k: ref[k] for k in ['coefficients', 'amplitudes', 'occupied', 'virtual']}
    # F_lib = L^{-T} F_Gaussian L^{-1}, since C_lib = L C_Gaussian.
    inverse = np.linalg.inv(transform)
    focks = {}
    for path in sorted((root/'audit_fock').glob('*focks*.npz')):
        with np.load(path) as z:
            for name in z.files:
                f = packed_symmetric_to_square(z[name], len(c))
                focks[name] = inverse.T @ f @ inverse
    f0 = focks['vacuum']
    base = ref['excitation_energies_hartree']
    plan = json.loads((root/'control_plan.json').read_text())
    direct = json.loads((root/'exact_electrostatic/direct_controls.json').read_text())
    by_id = {row['id']: row for row in direct['results']}
    with np.load(root/'membership.npz') as z:
        labels, representatives = z['labels'], z['representative_indices']
    projected, energies = {}, {}
    for name, f in focks.items():
        v = project_tda_one_body(f-f0, **params)
        projected[name] = v
        energies[name], _ = diagonalize_pmm(base, v)
    rows = []
    for control in plan['controls']:
        name, cluster = control['id'], control['cluster']
        if name not in by_id or name not in focks:
            continue
        i = control['frame_index']; rep = int(representatives[int(labels[i])])
        with np.load(root/'exact_electrostatic/cache'/f'frame_{i:05d}.npz') as member:
            with np.load(root/'exact_electrostatic/cache'/f'frame_{rep:05d}.npz') as center:
                row = dict(id=name)
                for state, index in [('Lb', 1), ('La', 0)]:
                    bare_delta = (member['perturbation_hartree'][index, index]
                                  -center['perturbation_hartree'][index, index])*EV
                    total_delta = (projected[name][index, index]-projected[cluster][index, index])*EV
                    value = float((energies[name][index]-energies[cluster][index])*EV)
                    actual = by_id[name][state+'_direct_fluctuation_ev']
                    row[state] = dict(direct_tda_ev=actual,
                        bare_diagonal_delta_ev=float(bare_delta),
                        induced_fock_diagonal_delta_ev=float(total_delta-bare_delta),
                        native_delta_fock_diagnostic_ev=value, diagnostic_error_ev=value-actual)
        rows.append(row)
    report = dict(purpose='diagnosis only: native Focks are not available for unseen frames',
        new_electronic_jobs=0, controls=len(rows), results=rows,
        MAE_ev={state:sum(abs(row[state]['diagnostic_error_ev']) for row in rows)/len(rows)
                for state in ['Lb', 'La']})
    (root/'audit_fock/response_diagnostic.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
