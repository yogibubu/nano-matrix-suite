#!/usr/bin/env python3
"""Reuse the L8 samples and acquire only outer strips for L10/L12 controls."""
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
from run_wang_landau_fgr import json_safe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-campaign', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    a.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    def write(path, data):
        temporary = path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps(json_safe(data), indent=2, allow_nan=False)+'\n')
        temporary.replace(path)
    root = a.source_campaign/'zaff4-final-refinement1'
    manifest = json.loads((root/'paper-models/manifest.json').read_text())
    selected = {row['state']:row for row in manifest['states']}
    for state, relative in [('S0','final/S0'), ('T1','T1-final/T1')]:
        source = root/relative; output = a.output/state; output.mkdir()
        field_path = Path(selected[state]['field']); digest = selected[state]['field_sha256']
        if hashlib.sha256(field_path.read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen field identity mismatch')
        evidence = json.loads((source/'extended-box/result.json').read_text())
        if evidence['field_sha256'] != digest:
            raise ValueError('Archived L8 cut belongs to another field')
        field = load_native_pic_field(field_path)
        with np.load(source/'one-dimensional/frame.npz', allow_pickle=False) as d:
            reference=d['reference_angstrom']; dx=d['displacements_angstrom']; frequencies=d['frequencies_cm']
        origin = field.energy(reference); rows=[]
        fine_axis = -12+np.arange(1,768)/32
        missing = np.r_[np.arange(128), np.arange(639,767)]
        for mode, frequency in enumerate(frequencies, 1):
            path=source/'extended-box'/f'modes{mode}-completed-L8-n511.npz'
            with np.load(path, allow_pickle=False) as d:
                old_axis=d['axis']; old_potential=d['potential_cm']
            if not np.allclose(fine_axis[128:639], old_axis, atol=1e-13, rtol=0):
                raise ValueError('Nested L8/L12 grid mismatch')
            values=np.empty(767); values[128:639]=old_potential
            xyz=reference+fine_axis[missing,None,None]*dx[mode-1]
            values[missing]=(field.energies(xyz,batch_size=32)-origin)*CM_PER_HARTREE
            # Check the public evaluator and the archived energy origin on reused points.
            check=np.array([128,383,638])
            check_xyz=reference+fine_axis[check,None,None]*dx[mode-1]
            mismatch=float(np.max(abs((field.energies(check_xyz)-origin)*CM_PER_HARTREE-values[check])))
            if mismatch>1e-6:
                raise ValueError('Archived/public potential origin or frame mismatch')
            cases=[]
            for width, start, stop in [(8,128,639), (10,64,703), (12,0,767)]:
                potential=values[start:stop]; axis=fine_axis[start:stop]
                solved=solve_modal_sine_grid([frequency],potential,half_width=width,levels=16)
                np.savez_compressed(output/f'mode{mode:02d}-L{width}.npz',axis=axis,potential_cm=potential,**solved)
                cases.append(dict(width=width, points=len(axis), energies_cm=solved['energies_cm'],
                    outer_box_probability=solved['outer_box_probability'], residuals_cm=solved['residuals_cm']))
            rows.append(dict(mode_1based=mode,harmonic_frequency_cm=frequency,cases=cases,
                L8_to_L10_level_changes_cm=cases[1]['energies_cm']-cases[0]['energies_cm'],
                L10_to_L12_level_changes_cm=cases[2]['energies_cm']-cases[1]['energies_cm'],
                archived_public_potential_max_error_cm=mismatch,
                archived_input_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            write(output/'result.json',dict(state=state,field_sha256=digest,records=rows,
                completed_modes=len(rows),requested_modes=len(frequencies),levels=16,
                newly_acquired_points_per_mode=259,reused_points_per_mode=511,
                scope='independent 1D finite-box controls; no coupled rate convergence certificate'))
            print(state,'L8/L10/L12',mode,'/',len(frequencies),flush=True)
    write(a.output/'complete.json',dict(completed=True,elapsed_seconds=time.monotonic()-started,
        execution_host=socket.gethostname(),memory_gib=128,fields=selected,
        new_electronic_points=0,fields_modified=False,all_mode_rate_converged=False))


if __name__ == '__main__':
    with threadpool_limits(limits=4):main()
