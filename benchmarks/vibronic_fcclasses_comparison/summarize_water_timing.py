"""Summarize measured timing ranges and a common spectral-window strength."""
import json
from pathlib import Path
import re
import socket
import numpy as np
from scipy import constants
from matrix_gf.harmonic import CM_PER_HARTREE

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_fcclasses_20261029/matched-water-timing-v2')


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    source=json.loads((ROOT/'result.json').read_text());rows=[]
    refinement=ROOT/'native-TD-refinement.json'
    if refinement.exists():
        source['rows']=[r for r in source['rows'] if not (r['program']=='native' and r['method']=='TD')]+json.loads(refinement.read_text())['rows']
    optimized=ROOT/'native-optimized-final.json'
    if optimized.exists():
        source['rows']=[r for r in source['rows'] if r['program']!='native']+json.loads(optimized.read_text())['rows']
    factor=constants.Avogadro*constants.e**2/(40*constants.epsilon_0*constants.m_e*constants.c**2*np.log(10))*2/3/CM_PER_HARTREE
    native={}
    for method in ('TI','TD'):
        name=f'native-{method}'+('-optimized-final' if optimized.exists() else '-fine' if method=='TD' and refinement.exists() else '')
        z=np.load(ROOT/f'{name}-1/spectrum.npz');native[method]=(z['wavenumbers_cm'],z['molar_epsilon'])
    for program in ('native','l718','FCclasses3'):
        for method in ('TI','TD'):
            selected=[r for r in source['rows'] if r['program']==program and r['method']==method]
            name=f'{program}-{method}'+('-optimized-final' if program=='native' and optimized.exists() else '-fine' if program=='native' and method=='TD' and refinement.exists() else '')
            directory=ROOT/f'{name}-1'
            if program=='native':
                axis,profile=native[method];full=selected[0]['native']['recovered_strength_fraction']
                full_scope='TI exact positive dipole sum; TD numerical integral over full FFT grid'
            elif program=='FCclasses3':
                sp=np.loadtxt(directory/f'spec_Int_{method}.dat');axis=sp[:,0]*8065.544005;profile=sp[:,1]
                log=(directory/'fcc.out').read_text()
                full=(float(re.findall(r'zero-order moment stick spectrum\s+([\d.EeD+\-]+)',log)[-1].replace('D','E'))
                    if method=='TI' else None)
                full_scope='TI thermally weighted stick zero-order moment; TD no finite transition selection'
            else:
                log=(directory/f'water_fc_{method.lower()}.log').read_text();part=log[log.index('Final Spectrum'):]
                data=[line.split() for line in part.splitlines() if re.match(r'^\s+[\d.]+\s+[-+\d.]+[DE][-+]\d+',line)
                    and len(line.split()) in (2,3)]
                sp=np.array([[float(row[0]),float(row[-1].replace('D','E'))] for row in data])
                axis,profile=sp.T;full=1. if method=='TI' else None
                full_scope='TI printed 100.00%, rounded to 0.01 percentage point; TD no finite transition selection'
            common=np.interp(axis,*native['TI']);peak=max(profile)
            times=[r['whole_process_wall_seconds'] for r in selected]
            cpu=[r['whole_process_cpu_seconds'] for r in selected]
            row=dict(program=program,method=method,wall_median_seconds=float(np.median(times)),wall_range_seconds=[min(times),max(times)],
                cpu_median_seconds=float(np.median(cpu)),reported_full_strength_fraction=full,full_fraction_scope=full_scope,
                finite_window_strength_fraction=float(np.trapezoid(profile/(factor*axis),axis)),
                profile_error_over_external_peak=float(max(abs(common-profile))/peak),
                profile_L1_over_external_area=float(np.trapezoid(abs(common-profile),axis)/np.trapezoid(profile,axis)),
                grid_points=len(axis),window_bounds_cm=[float(axis[0]),float(axis[-1])])
            if program=='native':row['inside_process_wall_median_seconds']=float(np.median([r['native']['inside_process_wall_seconds'] for r in selected]))
            rows.append(row)
    result=dict(host=socket.getfqdn(),temperature_K=298.15,HWHM_cm=50.,repetitions=3,rows=rows,
        common_strength_definition='Integral of epsilon(wavenumber)/(constant*wavenumber), relative to the exact unit dipole sum',
        caveats=['Shared server, no exclusive-host claim; different program grids and screening remain explicit',
            'A separate approximately one-second S2 TI trial overlapped part of this campaign',
            'Full TI recovery and finite output-window recovery are distinct quantities',
            'TD includes the infinite harmonic manifold, but its finite time/frequency grid still needs numerical control'],
        scope='Small three-mode execution comparison; does not establish large-molecule scaling')
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
