"""Matched 27-mode TD FC+HT whole-process timings, run only on Oracle.

All molecular information is input data for the same general native executor.
Previously completed spectra remain the independent reference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
from time import perf_counter
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_native import write_native_harmonic_input

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_fcclasses_20261029')
BINARY=Path('/home/enzo/software/pocketfft-4d865cba/matrix-vibronic')
FCC=Path('/home/enzo/software/fcclasses3-3.0.4-installed/bin/fcclasses3')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fcclasses-executable',type=Path,default=FCC)
    parser.add_argument('--native-executable',type=Path,default=BINARY)
    parser.add_argument('--output',default='standalone-27mode-general-v1')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--native-time-points',type=int,default=4097)
    parser.add_argument('--native-padding',type=int,default=8)
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if Path(args.output).name!=args.output or args.repeats<1:raise ValueError('Named output and positive repetitions required')
    out=ROOT/args.output;out.mkdir(exist_ok=True)
    rows=[]
    for case in ('pyrone-S2-FCHT','pyrone-S1-FCHT'):
        source=ROOT/case;z=np.load(source/'model.npz')
        model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
        reference=np.load(source/'comparison.npz');dt=float(json.loads((source/'comparison.json').read_text())['time_step_fs'])
        path=out/(case+'.dat')
        write_native_harmonic_input(model,path,method='TD',operator='FCHT',temperature_K=0.,
            gaussian_sigma_cm=50/np.sqrt(2*np.log(2)),time_step_fs=dt,
            time_points=args.native_time_points,fft_padding_factor=args.native_padding)
        for repeat in range(args.repeats):
            prefix=out/f'{case}-native-{repeat+1}';record=prefix.with_name(prefix.name+'-timing.json')
            if record.exists():rows.append(json.loads(record.read_text()));continue
            start=perf_counter()
            subprocess.run([str(args.native_executable),str(path),str(prefix)],capture_output=True,text=True,check=True,
                env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
            wall=perf_counter()-start
            meta=json.loads(prefix.with_name(prefix.name+'-result.json').read_text())
            data=np.loadtxt(prefix.with_name(prefix.name+'-spectrum.tsv'),skiprows=1)
            axis=reference['wavenumbers_cm'];keep=(axis>=data[0,0])&(axis<=data[-1,0]);axis=axis[keep]
            predicted=np.interp(axis,data[:,0],data[:,1]);external=reference['fcclasses_molar'][keep]
            python=reference['native_molar'][keep]
            row=dict(case=case,program='native-C++',repeat=repeat+1,whole_process_wall_seconds=wall,execution=meta,
                maximum_error_over_FCclasses_peak=float(max(abs(predicted-external))/max(external)),
                maximum_error_over_Python_peak=float(max(abs(predicted-python))/max(python)),
                L1_over_FCclasses_area=float(np.trapezoid(abs(predicted-external),axis)/np.trapezoid(external,axis)))
            short=ROOT/'standalone-27mode-fftw-v1'/f'{case}-native-1-spectrum.tsv'
            if args.native_time_points>4097 and short.exists():
                small=np.loadtxt(short,skiprows=1)
                if not np.allclose(data[:,0],small[:,0],rtol=0,atol=1e-9):raise RuntimeError('Different native output grids')
                row['peak_error_from_short_damped_window']=float(max(abs(data[:,1]-small[:,1]))/max(data[:,1]))
            record.write_text(json.dumps(row,indent=2)+'\n');rows.append(row);print(json.dumps(row),flush=True)
        for repeat in range(args.repeats):
            directory=out/f'{case}-FCclasses3-{repeat+1}';directory.mkdir(exist_ok=True)
            record=directory/'timing.json'
            if record.exists():rows.append(json.loads(record.read_text()));continue
            for name in ('freq1.dat','freq2.dat','dusch.dat','disp.dat','eldip.dat'):shutil.copyfile(source/name,directory/name)
            (directory/'fcc.inp').write_text((source/'fcc.inp').read_text()+'CLASSIC = NO\n')
            start=perf_counter()
            with (directory/'console.log').open('w') as stream:
                subprocess.run([str(args.fcclasses_executable),'fcc.inp'],cwd=directory,stdout=stream,stderr=subprocess.STDOUT,
                    check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
            wall=perf_counter()-start
            if 'FCclasses finished' not in (directory/'fcc.out').read_text():raise RuntimeError('Incomplete FCclasses')
            spectrum=np.loadtxt(directory/'spec_Int_TD.dat')
            if spectrum.shape[0]!=len(reference['fcclasses_molar']):raise RuntimeError('Different FCclasses export grid')
            row=dict(case=case,program='FCclasses3',repeat=repeat+1,whole_process_wall_seconds=wall,
                maximum_change_from_frozen_FCclasses_over_peak=float(max(abs(spectrum[:,1]-reference['fcclasses_molar']))/max(reference['fcclasses_molar'])))
            record.write_text(json.dumps(row,indent=2)+'\n');rows.append(row);print(json.dumps(row),flush=True)
    report=dict(host=socket.getfqdn(),rows=rows,binary_sha256=hashlib.sha256(args.native_executable.read_bytes()).hexdigest(),
        native_executable=str(args.native_executable),
        fcclasses_executable=str(args.fcclasses_executable),
        fcclasses_binary_sha256=hashlib.sha256(args.fcclasses_executable.read_bytes()).hexdigest(),
        scope='Whole process from physical prepared input to spectrum export; no compilation or electronic jobs',
        threads=1,exclusive_host=False,operator='Full FC+HT',temperature_K=0.,HWHM_cm=50.,
        native_time_points=args.native_time_points,native_padding=args.native_padding,
        TD_note='Same time step; native sampling/padding explicit. FCclasses samples to 10000 fs. Native damping tail and full Python reference checked.')
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
