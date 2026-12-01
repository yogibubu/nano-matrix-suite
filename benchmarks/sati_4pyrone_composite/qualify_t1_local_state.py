#!/usr/bin/env python3
"""Qualify a local T1 ground state without changing its composite quartic."""
import argparse
from collections import Counter
from math import factorial
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import T1_FCHK, B3_T1_FCHK, RESULTS
from run_variational_overlaps import projected_field
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
from matrix_trinity.vibronic_local_states import solve_local_quartic_ground_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ho-cutoff', type=int, default=16)
    args = parser.parse_args()
    rev, b3 = map(read_gaussian_fchk, (T1_FCHK, B3_T1_FCHK))
    log = B3_T1_FCHK.parent/'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log'
    field, transport = projected_field(b3, rev, log, np.array([9, 18, 22]))
    previous = json.loads((RESULTS/'variational_active_expansion_confinement.json').read_text())
    witness = next(x['confinement'] for x in previous['fields'] if x['surface']=='T1' and x['modes_1based']==[10,19,23])
    direction = np.array(witness['direction'])
    source_direction = np.zeros(27)
    source_direction[np.array(transport['source_inplane_modes_1based'])-1] = np.array(transport['source_from_target_dimensionless']) @ direction
    qff = read_gaussian_reduced_normal_qff(log)
    contributions = []
    for key, value in qff.quartic_cm.items():
        multiplicity = factorial(4)
        for count in Counter(key).values():
            multiplicity //= factorial(count)
        term = multiplicity*value*np.prod(source_direction[list(key)])/24
        if term != 0:
            contributions.append(dict(source_modes_1based=[k+1 for k in key], derivative_cm=value,
                                      ray_quartic_coefficient_cm=float(term)))
    contributions.sort(key=lambda x: abs(x['ray_quartic_coefficient_cm']), reverse=True)
    source_sum = sum(x['ray_quartic_coefficient_cm'] for x in contributions)
    target_value = float(np.einsum('ijkl,i,j,k,l',field.quartic_cm,direction,direction,direction,direction)/24)
    fingerprint = hashlib.sha256(field.cubic_cm.tobytes()+field.quartic_cm.tobytes()+field.frequencies_cm.tobytes()).hexdigest()
    cases = []
    states = []
    for width, points in ((4.,31),(5.,39),(6.,47),(5.,49),(7.,55),(6.,59)):
        name = f't1_local_10_19_23_L{int(width)}_grid{points}_ho{args.ho_cutoff}'
        state = solve_local_quartic_ground_state(field, half_width=width, grid_points=points,
                                                 maximum_total_quanta=args.ho_cutoff)
        np.savez_compressed(RESULTS/(name+'.npz'), basis=state.basis, energies_cm=state.energies_cm,
            eigenvectors=state.eigenvectors, frequencies_cm=state.frequencies_cm,
            diagnostics_json=np.array(json.dumps(json_safe(state.diagnostics))), field_sha256=np.array(fingerprint))
        cases.append(dict(file=name+'.npz', state_sha256=hashlib.sha256((RESULTS/(name+'.npz')).read_bytes()).hexdigest(),
                          **state.diagnostics))
        states.append(state)
        print(name, float(state.energies_cm[0]), 'outer probability',state.diagnostics['outer_box_probability'],
              'HO norm',state.diagnostics['ho_projection_retained_norm'], flush=True)
    comparisons = []
    for a,b,label in ((0,1,'box4_to_5'),(1,2,'box5_to_6'),(1,3,'grid39_to_49_at_box5'),
                      (2,4,'box6_to_7'),(2,5,'grid47_to_59_at_box6')):
        overlap = float(abs(np.vdot(states[a].eigenvectors[:,0],states[b].eigenvectors[:,0]))**2)
        comparisons.append(dict(control=label, energy_change_cm=float(states[b].energies_cm[0]-states[a].energies_cm[0]),
                                squared_wavefunction_overlap=overlap))
    passed = all(abs(c['energy_change_cm'])<1e-3 and 1-c['squared_wavefunction_overlap']<1e-8
                 for c in comparisons[3:]) and cases[2]['outer_box_probability']<1e-7 and cases[4]['outer_box_probability']<1e-7
    report = dict(schema='matrix.sati.t1_local_state_qualification.v1', active_t1_modes_1based=[10,19,23],
        local_state_numerical_controls_passed=passed, global_bound_state_claimed=False,
        accepted_local_state_files=[cases[i]['file'] for i in (2,4,5)] if passed else [],
        potential_modified=False, field_sha256=fingerprint,
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (T1_FCHK,B3_T1_FCHK,log)},
        transport=transport, source_ray_coefficient_cm=source_sum, transported_ray_coefficient_cm=target_value,
        source_transport_difference_cm=source_sum-target_value, dominant_source_quartic_ray_terms=contributions[:12],
        cases=cases, comparisons=comparisons,
        scope='finite-box localized T1 ground state; box/grid/HO checks do not establish a lifetime or globally bound state')
    output=RESULTS/f't1_local_state_qualification_ho{args.ho_cutoff}.json'
    output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
    print('local controls passed:',passed, 'source transport error:',source_sum-target_value)
    print(json.dumps(comparisons,indent=2))


if __name__=='__main__':
    main()
