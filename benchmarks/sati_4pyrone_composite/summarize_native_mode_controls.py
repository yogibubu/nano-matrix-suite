#!/usr/bin/env python3
"""Record state-specific mode characters and completed finite-cut controls."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK
from matrix_gaussian.fchk import read_gaussian_fchk
from run_wang_landau_fgr import json_safe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-campaign',type=Path,required=True)
    p.add_argument('--controls-root',type=Path,required=True)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    states={};inputs={};lines=[]
    for state,relative,fchk,core in [('S0','final/S0',S0_FCHK,[20,22,23]),
                                   ('T1','T1-final/T1',T1_FCHK,[10,19,23])]:
        folder=a.controls_root/'high-level-boxes'/state
        paths=[folder/'result.json',a.controls_root/'modes-controls'/state/'one-dimensional-controls.json',
               a.controls_root/'modes-controls'/state/'connected-controls.json']
        box,grid,coupling=[json.loads(path.read_text()) for path in paths]
        if box['completed_modes']!=27 or grid['completed_modes']!=27:
            raise ValueError('All 27 mode controls must be complete')
        if len({d['field_sha256'] for d in (box,grid,coupling)})!=1:
            raise ValueError('Potential identity differs among mode controls')
        frame_path=a.source_campaign/'zaff4-final-refinement1'/relative/'one-dimensional/frame.npz'
        with np.load(frame_path,allow_pickle=False) as d:
            xyz=d['reference_angstrom'];dx=d['displacements_angstrom']
        masses=read_gaussian_fchk(fchk).masses_amu
        centered=xyz-np.average(xyz,axis=0,weights=masses)
        _,_,axes=np.linalg.svd(centered*np.sqrt(masses[:,None]),full_matrices=False)
        normal=axes[-1]
        perpendicular=np.sum(masses[None,:]*(dx@normal)**2,axis=1)/np.sum(masses[None,:,None]*dx**2,axis=(1,2))
        rows=[]
        for b,g in zip(box['records'],grid['records']):
            mode=b['mode_1based']
            if mode!=g['mode_1based']:raise ValueError('Mode order mismatch')
            energies=np.asarray(b['cases'][-1]['energies_cm']);w=b['harmonic_frequency_cm']
            rows.append(dict(mode_1based=mode,harmonic_frequency_cm=w,
                native_1d_fundamental_cm=float(energies[1]-energies[0]),
                fundamental_shift_cm=float(energies[1]-energies[0]-w),
                perpendicular_mass_weighted_fraction=float(perpendicular[mode-1]),
                in_three_mode_core=mode in core,
                maximum_16_level_grid_change_cm=max(abs(x) for x in g['grid_level_changes_cm']),
                maximum_16_level_box_L10_to_L12_change_cm=max(abs(x) for x in b['L10_to_L12_level_changes_cm']),
                maximum_16_level_L12_outer_probability=max(b['cases'][-1]['outer_box_probability'])))
        states[state]=dict(field_sha256=box['field_sha256'],records=rows,
            maximum_grid_change_cm=max(r['maximum_16_level_grid_change_cm'] for r in rows),
            maximum_box_change_cm=max(r['maximum_16_level_box_L10_to_L12_change_cm'] for r in rows),
            maximum_outer_probability=max(r['maximum_16_level_L12_outer_probability'] for r in rows),
            reference_plane_maximum_distance_angstrom=float(np.max(abs(centered@normal))))
        for path in paths+[frame_path]:inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        lines.extend([r'\begin{table}[p]',r'\centering',r'\small',
            r'\caption{State-specific '+('$S_0$' if state=='S0' else '$T_1$')+r' mode controls. Frequencies and shifts are in cm$^{-1}$. '
            r'$P_\perp$ is the percentage of mass-weighted displacement perpendicular to the reference plane. '
            r'An asterisk identifies the current coupled three-mode core. '
            r'$\nu_{\rm 1D}$ is a frozen ZAFF single-mode fundamental with all other coordinates fixed; it is not a coupled molecular fundamental. '
            r'$\epsilon_{16}$ is the largest absolute L10-to-L12 change among the first 16 levels at fixed grid spacing 1/32. '
            r'Mode indices are defined independently for each electronic state.}',
            r'\begin{tabular}{rrrrrr}',r'\toprule',
            r'Mode & $P_\perp$ (\%) & $\omega$ & $\nu_{\rm 1D}$ & $\nu_{\rm 1D}-\omega$ & $\epsilon_{16}$\\',r'\midrule'])
        for r in rows:
            label=str(r['mode_1based'])+('$^*$' if r['in_three_mode_core'] else '')
            lines.append(f"{label} & {100*r['perpendicular_mass_weighted_fraction']:.1f} & {r['harmonic_frequency_cm']:.2f} & {r['native_1d_fundamental_cm']:.2f} & {r['fundamental_shift_cm']:.2f} & {r['maximum_16_level_box_L10_to_L12_change_cm']:.1e}"+r'\\')
        lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}',''])
    report=dict(schema='matrix.benchmark.native_all_mode_controls_summary.v1',states=states,
        input_sha256=inputs,all_mode_rate_converged=False,memory_gib=128,
        scope='single-mode and connected finite-cut controls; no discarded modes or coupled-rate error bound')
    (a.controls_root/'mode-summary.json').write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
    (a.controls_root/'mode-control-tables.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:{key:value for key,value in v.items() if key!='records'} for k,v in states.items()},indent=2))


if __name__=='__main__':main()
