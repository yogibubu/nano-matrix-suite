"""Matched full-grid TD benchmark for any saved real harmonic FC/HT model.

Run on Oracle. Reuse the general exporter and standalone executor; save every
completed process before advancing, so interrupted campaigns resume unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
from time import perf_counter

import numpy as np
from matrix_trinity.fcclasses_export import export_fcclasses_harmonic
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_native import write_native_harmonic_input


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--native-executable', type=Path, required=True)
    p.add_argument('--fcclasses-executable', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--positive-points', type=int, default=32769)
    p.add_argument('--window-fs', type=float, default=10000.)
    p.add_argument('--refine', action='store_true')
    p.add_argument('--hwhm-cm',type=float,default=50.)
    p.add_argument('--match-fft-export-count',action='store_true')
    p.add_argument('--reference-spectrum', type=Path, help='Existing FCclasses spectrum; match exported point count')
    a = p.parse_args()
    if a.repeats < 1 or a.positive_points < 3 or a.window_fs <= 0 or a.hwhm_cm <= 0:
        raise ValueError('Positive run/grid controls required')
    a.output.mkdir(parents=True, exist_ok=True)
    z = np.load(a.model)
    model = HarmonicVibronicModel(z['wi'], z['wf'], z['J'], z['shift'],
        float(z['gap']), z['mu'], z['gradient'])
    identity = dict(model_sha256=digest(a.model), native_sha256=digest(a.native_executable),
        fcclasses_sha256=digest(a.fcclasses_executable), positive_points=a.positive_points,
        window_fs=a.window_fs, repeats=a.repeats, HWHM_cm=a.hwhm_cm,
        match_fft_export_count=a.match_fft_export_count,
        reference_grid_sha256=None if a.reference_spectrum is None else digest(a.reference_spectrum))
    manifest = a.output / 'input-identity.json'
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError('Existing campaign has different input, executable or controls')
    manifest.write_text(json.dumps(identity, indent=2)+'\n')
    source = a.output / 'physical-input'; meta = export_fcclasses_harmonic(model, source)
    shutil.copyfile(a.model, source/'model.npz')
    dt = a.window_fs/(a.positive_points-1)
    low, high, grain = model.origin_cm-1000, model.origin_cm+14000, 5.
    if a.match_fft_export_count:
        grain=(high-low)/(2*(a.positive_points-1)-1)
    if a.reference_spectrum is not None:
        grid=np.loadtxt(a.reference_spectrum)[:,0]*8065.544005
        # FCclasses exports its full one-sided FFT diagnostic interval.
        # Keep the declared physical comparison window inside both Nyquist
        # intervals, but match its total exported point count for I/O cost.
        grain=(high-low)/(len(grid)-1)
    write_native_harmonic_input(model, source/'native.dat', method='TD', operator='FCHT',
        temperature_K=0., gaussian_sigma_cm=a.hwhm_cm/np.sqrt(2*np.log(2)),
        time_step_fs=dt, time_points=a.positive_points, fft_padding_factor=1,
        lower_cm=low, upper_cm=high, grain_cm=grain)
    # Same already qualified IMPLICIT interface and spectral controls as S1/S2.
    text=f'''$$$
PROPERTY = OPA
MODEL = AH
DIPOLE = HTi
DE = {meta['electronic_gap_eV']:.15g}
TEMP = 0
BROADFUN = GAU
HWHM = {a.hwhm_cm/8065.544005:.15g}
METHOD = TD
NVIB = {len(z['wi'])}
NORMALMODES = IMPLICIT
DIPDER_COORD = NORMALMODE1
ELDIP_FILE = eldip.dat
FREQ1_FILE = freq1.dat
FREQ2_FILE = freq2.dat
DUSCH_FILE = dusch.dat
DISP_FILE = disp.dat
SPCMIN = {(model.origin_cm-1000)/8065.544005:.15g}
SPCMAX = {(model.origin_cm+14000)/8065.544005:.15g}
NTIME = {a.positive_points-1}
TIMETOT = {a.window_fs:.15g}
CLASSIC = NO
'''
    (source/'fcc.inp').write_text(text)
    env={**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
    rows=[]
    for repeat in range(a.repeats):
        order=('native','FCclasses3') if repeat%2 == 0 else ('FCclasses3','native')
        for program in order:
            out=a.output/f'{program}-{repeat+1}'; out.mkdir(exist_ok=True)
            record=out/'timing.json'
            if record.exists():
                rows.append(json.loads(record.read_text())); continue
            for name in ('freq1.dat','freq2.dat','dusch.dat','disp.dat','eldip.dat','fcc.inp'):
                shutil.copyfile(source/name, out/name)
            command=[str(a.native_executable), str(source/'native.dat'), str(out/'result')] if program=='native' else [str(a.fcclasses_executable),'fcc.inp']
            start=perf_counter()
            with (out/'console.log').open('w') as stream:
                subprocess.run(command, cwd=out, stdout=stream, stderr=subprocess.STDOUT,
                    check=True, env=env, timeout=1200)
            elapsed=perf_counter()-start
            if program=='FCclasses3' and 'FCclasses finished' not in (out/'fcc.out').read_text():
                raise RuntimeError('Incomplete FCclasses execution')
            row=dict(program=program,repeat=repeat+1,whole_process_wall_seconds=elapsed)
            if program=='native': row['execution']=json.loads((out/'result-result.json').read_text())
            record.write_text(json.dumps(row,indent=2)+'\n'); rows.append(row)
            print(json.dumps(row),flush=True)
    fcc=np.loadtxt(a.output/'FCclasses3-1/spec_Int_TD.dat')
    native=np.loadtxt(a.output/'native-1/result-spectrum.tsv',skiprows=1)
    axis=fcc[:,0]*8065.544005
    if (a.reference_spectrum is not None or a.match_fft_export_count) and native.shape[0]!=len(fcc):
        raise RuntimeError('Different export point counts')
    keep=(axis>=native[0,0]-1e-6)&(axis<=native[-1,0]+1e-6)
    axis=axis[keep];fcc=fcc[keep]
    predicted=np.interp(axis,native[:,0],native[:,1])
    errors=dict(peak=float(np.max(abs(predicted-fcc[:,1]))/np.max(abs(fcc[:,1]))),
        integrated=float(np.trapezoid(abs(predicted-fcc[:,1]),axis)/np.trapezoid(fcc[:,1],axis)))
    np.savez_compressed(a.output/'profiles.npz',wavenumbers_cm=axis,native=predicted,fcclasses=fcc[:,1])
    if a.refine:
        path=source/'fine.dat'; prefix=a.output/'fine'
        if not prefix.with_name(prefix.name+'-result.json').exists():
            write_native_harmonic_input(model,path,method='TD',operator='FCHT',temperature_K=0.,
                gaussian_sigma_cm=a.hwhm_cm/np.sqrt(2*np.log(2)), time_step_fs=dt/2,
                time_points=2*a.positive_points-1,fft_padding_factor=1,
                lower_cm=low,upper_cm=high,grain_cm=grain)
            subprocess.run([str(a.native_executable),str(path),str(prefix)],check=True,env=env,timeout=1200)
        fine=np.loadtxt(prefix.with_name(prefix.name+'-spectrum.tsv'),skiprows=1)
        errors['native_half_step_peak']=float(np.max(abs(fine[:,1]-native[:,1]))/np.max(abs(fine[:,1])))
    report=dict(identity,host=socket.getfqdn(),CPU=platform.processor(),modes=len(z['wi']),
        rows=rows,errors=errors,export_points=native.shape[0],
        FCclasses_export_window_cm=[float(fcc[0,0]*8065.544005),float(fcc[-1,0]*8065.544005)],
        exported_window_cm=[low,high],comparison_points=len(axis),threads=1,exclusive_host=False,operator='FC+HT',temperature_K=0.,
        scope='Whole cold process from prepared physical input through spectral export; compilation and electronic calculations excluded',
        spectral_coverage='Complete harmonic manifold, finite Fourier grid',
        medians={k:float(np.median([r['whole_process_wall_seconds'] for r in rows if r['program']==k])) for k in ('native','FCclasses3')})
    report['speed_ratio']=report['medians']['FCclasses3']/report['medians']['native']
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
