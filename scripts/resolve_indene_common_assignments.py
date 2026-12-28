"""Common-domain, one-to-one indene assignment using the saved Hamiltonian."""
import json
from time import perf_counter
import numpy as np
from complete_indene_comparison import ROOT
from complete_formamide_comparison import iterate_formamide_targets
from full_metric_benchmark_common import require_compute_host
from matrix_pdvci.algebraic import PDVCI
from matrix_pdvci.vp2td_input import load_reference

require_compute_host()
base = ROOT/'harmonically_coupled_full_kinetic'
report = json.loads((ROOT/'final_comparison/indene_comparison.json').read_text())
names = ('mu0','mu1','mu2', *(f'character{i}' for i in range(45)))
reference, _ = load_reference(base/'complete_reference', use_native=False, properties=names)
vacuum = (0,)*len(reference.frequencies_cm)
joint = base/'joint_all_assignments'
joint.mkdir(exist_ok=True)
anchors = []
for row in report['rows']:
    with np.load(row['final']['solution']) as z:
        anchors.append((z['states'], z['vectors'][:,z['tracked_roots'][1]]))
frame = None
last = None
for ceiling in (4500, 5000):
    output = joint/f'E{ceiling}'
    output.mkdir(exist_ok=True)
    saved = output/'mixed_refinement.json'
    if not saved.exists():
        if ceiling == 4500:
            path = report['rows'][5]['final']['solution']
        else:
            path = base/'target_windows_Q3_reference_ground_membership0.1_targeted_guarded_E5000/W5000/mode06/mixed_refinement_solution.npz'
        with np.load(path) as z:
            domain = tuple(sorted(map(tuple,z['states'])))
        position = {state:i for i,state in enumerate(domain)}
        if frame is None:
            initial = np.zeros((len(domain),46),complex)
            initial[position[vacuum],0] = 1
            for j,(states,vec) in enumerate(anchors,1):
                for state, value in zip(states,vec):
                    i = position.get(tuple(state))
                    if i is not None:
                        initial[i,j] = value
            frame = (np.asarray(domain),initial)
        seeds = [vacuum]
        for idx in np.argsort(-abs(frame[1][:,1:]),axis=0).T:
            seeds.append(next(tuple(frame[0][j]) for j in idx if tuple(frame[0][j]) not in seeds))
        solver = PDVCI(reference,domain,max_states=len(domain),resonance_domain=domain,
                       fixed_normal_form_states=(vacuum,),resonance_expansion='targeted')
        print('JOINT_COMMON_BEGIN',ceiling,len(domain),flush=True)
        record = iterate_formamide_targets(reference,solver,seeds,domain,output,
            dict(candidate_energy_ceiling_cm=ceiling, maximum_total_SAM_quanta=3,
                 fixed_reference_ground=True, minimum_relative_character=None,
                 external_state_sums=0),
            len(domain),[],last,0,0.,perf_counter(),True,
            target_modes=tuple(range(45)),tracking_frame=frame,compact_moments=True)
    else:
        record = json.loads(saved.read_text())
    with np.load(output/'mixed_refinement_solution.npz') as z:
        selected = z['tracked_roots']
        assert len(set(selected)) == 46
        frame = (z['states'], z['vectors'][:,selected])
    row = record['history'][-1]
    last = (np.asarray(row['origins_cm']),np.asarray(row['intensities_km_mol']))
    print('JOINT_COMMON_END',ceiling,row['frequency_change_cm'],row['intensity_relative_change'],
        row['state_tracking']['unresolved_overlap_labels'],flush=True)
