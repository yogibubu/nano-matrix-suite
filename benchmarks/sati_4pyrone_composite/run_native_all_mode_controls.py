#!/usr/bin/env python3
"""Oracle-only high-level 1D controls and connected cuts of frozen fields."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.native_pes_controls import solve_modal_sine_grid
from matrix_trinity.native_modal_couplings import sample_connected_modal_cuts
from run_wang_landau_fgr import json_safe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Oracle required for scientific calculations')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    def write(path, data):
        temporary = path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps(json_safe(data), indent=2, allow_nan=False)+'\n')
        temporary.replace(path)
    root = args.source_campaign/'zaff4-final-refinement1'
    manifest = json.loads((root/'paper-models/manifest.json').read_text())
    selected = {row['state']: row for row in manifest['states']}
    for state, relative, active in [('S0', 'final/S0', [19,21,22]),
                                     ('T1', 'T1-final/T1', [9,18,22])]:
        output = args.output/state; output.mkdir()
        source = root/relative
        digest = selected[state]['field_sha256']
        field_path = Path(selected[state]['field'])
        if hashlib.sha256(field_path.read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen field identity mismatch')
        for directory in ('one-dimensional', 'extended-box'):
            evidence = json.loads((source/directory/'result.json').read_text())
            if evidence['field_sha256'] != digest:
                raise ValueError('Archived 1D potential belongs to a different field')
        with np.load(source/'one-dimensional/frame.npz', allow_pickle=False) as data:
            frame = {key: data[key] for key in
                     ('reference_angstrom', 'displacements_angstrom', 'frequencies_cm')}
        frequencies = frame['frequencies_cm']; rows = []
        for mode, frequency in enumerate(frequencies, 1):
            cases = []
            for width, points in ((6,191), (6,383), (8,511)):
                path = (source/'one-dimensional'/f'mode{mode:02d}-completed-L6-n{points}.npz'
                        if width == 6 else source/'extended-box'/f'modes{mode}-completed-L8-n511.npz')
                with np.load(path, allow_pickle=False) as data:
                    axis = data['axis']; potential = data['potential_cm']
                expected = -width+2*width/(points+1)*np.arange(1,points+1)
                if not np.allclose(axis, expected, rtol=0, atol=1e-13):
                    raise ValueError('Archived sine-grid coordinates mismatch')
                solved = solve_modal_sine_grid([frequency], potential, half_width=width, levels=16)
                np.savez_compressed(output/f'mode{mode:02d}-L{width}-n{points}.npz', **solved)
                cases.append(dict(width=width, points=points,
                    energies_cm=solved['energies_cm'],
                    gaps_cm=solved['energies_cm']-solved['energies_cm'][0],
                    harmonic_level_shifts_cm=solved['energies_cm']-frequency*(np.arange(16)+.5),
                    outer_box_probability=solved['outer_box_probability'],
                    residuals_cm=solved['residuals_cm'],
                    input_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            rows.append(dict(mode_1based=mode, harmonic_frequency_cm=frequency, cases=cases,
                grid_level_changes_cm=cases[1]['energies_cm']-cases[0]['energies_cm'],
                box_level_changes_cm=cases[2]['energies_cm']-cases[1]['energies_cm']))
            write(output/'one-dimensional-controls.json', dict(state=state, field_sha256=digest,
                records=rows, completed_modes=len(rows), requested_modes=len(frequencies),
                levels=16, potential_reevaluated=False,
                scope='independent 1D cuts, constant modal kinetic metric; not molecular rate convergence'))
            print(state, '1D levels', mode, '/', len(frequencies), flush=True)
        field = load_native_pic_field(field_path)
        origin = field.energy(frame['reference_angstrom'])
        def potential(q):
            xyz = frame['reference_angstrom']+np.einsum('pm,mac->pac', q, frame['displacements_angstrom'])
            return (field.energies(xyz, batch_size=32)-origin)*CM_PER_HARTREE
        core = np.array(active)
        candidates = np.setdiff1d(np.arange(len(frequencies)), core)
        # Signed axes and mixed directions. All anchors have a declared harmonic energy.
        directions = np.array([[1,0,0], [0,1,0], [0,0,1], [1,1,0],
                               [1,0,1], [0,1,1], [1,1,1]], float)
        directions /= np.linalg.norm(directions, axis=1)[:,None]
        energies = [5000.,15000.,30000.] if state == 'S0' else [1000.,3000.,6000.]
        anchors = [np.zeros(3)]
        for energy in energies:
            for direction in directions:
                q = direction*np.sqrt(2*energy/frequencies[core])
                anchors.extend([q, -q])
        shifts = np.arange(-3.,4.)*(2 if state == 'S0' else 1)
        def progress(data):
            write(output/'coupling-progress.json', dict(data, state=state))
        cuts = sample_connected_modal_cuts(potential, mode_count=len(frequencies),
            core_modes=core, core_configurations=anchors, candidate_modes=candidates,
            candidate_displacements=shifts, potential_identifier=digest,
            maximum_points=10000, batch_size=128, progress=progress)
        np.savez_compressed(output/'connected-cuts.npz', **{k:v for k,v in cuts.items() if k!='diagnostics'})
        ranking = []
        for i, mode in enumerate(candidates):
            values = cuts['connected_cm'][i]; location = np.unravel_index(np.argmax(abs(values)), values.shape)
            ranking.append(dict(mode_1based=int(mode+1), maximum_absolute_connected_cm=float(np.max(abs(values))),
                rms_connected_cm=float(np.sqrt(np.mean(values**2))),
                maximum_core_configuration=cuts['core_configurations'][location[0]],
                maximum_candidate_displacement=float(shifts[location[1]]),
                signed_connected_at_maximum_cm=float(values[location])))
        ranking.sort(key=lambda row: -row['maximum_absolute_connected_cm'])
        write(output/'connected-controls.json', dict(state=state, field_sha256=digest,
            core_modes_1based=core+1, harmonic_anchor_energies_cm=energies,
            candidate_displacements=shifts, ranking=ranking, diagnostics=cuts['diagnostics'],
            interpretation='finite-cut ranking only; no mode discarded and no rate convergence claimed'))
        # Also distinguish moderate candidate motion inside the energy domain
        # from the largest excursions in the unrestricted diagnostic cuts.
        limit = energies[-1]; domain_ranking = []
        for i, mode in enumerate(candidates):
            mask = ((cuts['mixed_energies_cm'][i] >= 0)
                & (cuts['mixed_energies_cm'][i] <= limit)
                & (cuts['core_energies_cm'][:,None] <= limit)
                & (cuts['candidate_energies_cm'][i,None,:] <= limit)
                & (abs(shifts)[None,:] <= 2))
            values = cuts['connected_cm'][i][mask]
            domain_ranking.append(dict(mode_1based=int(mode+1), sampled_points=int(mask.sum()),
                maximum_absolute_connected_cm=float(np.max(abs(values), initial=0)),
                rms_connected_cm=float(np.sqrt(np.mean(values**2))) if len(values) else None))
        domain_ranking.sort(key=lambda row: -row['maximum_absolute_connected_cm'])
        write(output/'connected-domain-controls.json', dict(state=state, field_sha256=digest,
            energy_cap_cm=limit, maximum_candidate_absolute_displacement=2, ranking=domain_ranking,
            scope='finite cuts in declared energy domain; no rate error bound or mode pruning'))
        print(state, 'connected cuts complete', cuts['diagnostics'], flush=True)
    write(args.output/'complete.json', dict(completed=True, elapsed_seconds=time.monotonic()-started,
        execution_host=socket.gethostname(), memory_gib=128, fields=selected,
        new_electronic_points=0, fields_modified=False, all_mode_rate_converged=False))


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
