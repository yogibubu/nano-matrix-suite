#!/usr/bin/env python3
"""Contraction and DVR convergence at an unchanged set of fitted parameters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from fit_general_manifest import build_model
from matrix_rovib import solve_lam_rotation
from matrix_rovib.lam_fit import track_lam_rotation_states


def compare_levels(reference, current, observations):
    """Compute exact primitive overlaps through the small LAM cross-Gram matrix."""
    prefix = {
        J:range(1+max((item[side]['reference_index'] for item in observations
            for side in ('lower','upper') if item[side]['J']==J), default=-1))
        for J in reference.blocks
    }
    mappings, diagnostic = track_lam_rotation_states(reference, current, diagnostic_indices=prefix)
    frequencies = []
    for row in observations:
        energy = []
        for side in ('lower','upper'):
            selector = row[side]; J = selector['J']
            energy.append(current.blocks[J].energies_MHz[mappings[J][selector['reference_index']]])
        frequencies.append(energy[1]-energy[0])
    return np.asarray(frequencies), diagnostic


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--base-states',type=int,default=81)
    parser.add_argument('--base-primitive-basis',choices=('auto','fourier','dvr'),default='auto')
    parser.add_argument('--check-states',type=int,default=121)
    parser.add_argument('--states-scan',type=int,nargs='+')
    parser.add_argument('--grid',type=int,default=39)
    parser.add_argument('--check-grid',type=int,default=45)
    args=parser.parse_args()
    checkpoint=json.loads(args.checkpoint.read_text())
    values={row['path'].removeprefix('operator.'):row['value'] for row in checkpoint['variables']}
    observations=checkpoint['observations']
    observed=np.asarray([row['frequency_MHz'] for row in observations])
    training=np.asarray([row['role']=='training' for row in observations])
    started=time.perf_counter()
    checks=[]
    with threadpool_limits(limits=1):
        surface,manifest,*_=build_model(args.grid)
        reference=solve_lam_rotation(surface,j_values=range(13),lam_state_count=args.base_states,
            level_count=200,operator_manifest=manifest,operator_parameters_MHz=values,workers=args.workers,
            primitive_basis=args.base_primitive_basis)
        base=np.asarray([reference.blocks[row['upper']['J']].energies_MHz[row['upper']['reference_index']]
             - reference.blocks[row['lower']['J']].energies_MHz[row['lower']['reference_index']]
             for row in observations])
        previous_frequencies = base
        scanned_states = args.states_scan or [args.check_states]
        for grid,states in [(args.grid,n) for n in scanned_states]+[(args.check_grid,scanned_states[-1])]:
            surface,manifest,*_=build_model(grid)
            candidate=solve_lam_rotation(surface,j_values=range(13),lam_state_count=states,
                level_count=200,operator_manifest=manifest,operator_parameters_MHz=values,workers=args.workers)
            # Two different DVR grids have no direct pointwise overlap. Both
            # embed the same band-limited periodic wavefunctions; pad Fourier
            # coefficients to a common grid before forming their cross-Gram.
            if grid!=args.grid:
                old_shape=(args.grid,args.grid)
                old=reference.basis.vectors.reshape(old_shape+(-1,))
                ft=np.fft.fftshift(np.fft.fftn(old,axes=(0,1),norm='ortho'),axes=(0,1))
                padded=np.zeros((grid,grid,ft.shape[-1]),dtype=complex)
                offset=(grid-args.grid)//2
                padded[offset:offset+args.grid,offset:offset+args.grid]=ft
                interpolated=np.fft.ifftn(np.fft.ifftshift(padded,axes=(0,1)),axes=(0,1),norm='ortho')
                from dataclasses import replace
                comparison=replace(reference,basis=replace(reference.basis,vectors=interpolated.reshape(grid*grid,-1)))
            else:
                comparison=reference
            frequencies,diagnostic=compare_levels(comparison,candidate,observations)
            shift=frequencies-base
            residual=frequencies-observed
            item={'grid_sizes':[grid,grid],'lam_states':states,
                'retained_lam_states':len(candidate.basis.energies_MHz),
                'rms_change_from_fitted_contraction_MHz':float(np.sqrt(np.mean(shift**2))),
                'maximum_change_from_fitted_contraction_MHz':float(np.max(np.abs(shift))),
                'rms_change_from_previous_check_MHz':float(np.sqrt(np.mean((frequencies-previous_frequencies)**2))),
                'maximum_change_from_previous_check_MHz':float(np.max(np.abs(frequencies-previous_frequencies))),
                'all_line_rms_MHz':float(np.sqrt(np.mean(residual**2))),
                'training_rms_MHz':float(np.sqrt(np.mean(residual[training]**2))),
                'validation_rms_MHz':float(np.sqrt(np.mean(residual[~training]**2))),
                'overlap_diagnostics':diagnostic}
            checks.append(item); print(json.dumps(item),flush=True)
            previous_frequencies = frequencies
    payload={'schema':'matrix.lock.general_lam_benchmark_convergence.v1',
        'checkpoint':str(args.checkpoint),'checkpoint_sha256':__import__('hashlib').sha256(args.checkpoint.read_bytes()).hexdigest(),
        'system':'2,4-dimethylfluorobenzene','line_count':len(observations),
        'baseline':{'grid_sizes':[args.grid]*2,'lam_states':args.base_states,
            'primitive_representation':reference.basis.primitive_representation,
            'all_line_rms_MHz':float(np.sqrt(np.mean((base-observed)**2)))},
        'checks':checks,'wall_seconds':time.perf_counter()-started}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2)+'\n')


if __name__=='__main__': main()
