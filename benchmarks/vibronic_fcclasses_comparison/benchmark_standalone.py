"""Whole-process native executable timing at unchanged water accuracy/coverage."""
import argparse
import shutil
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
from time import perf_counter
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_native import write_native_harmonic_input

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_fcclasses_20261029')
BINARY=Path('/home/enzo/software/pocketfft-4d865cba/matrix-vibronic')


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--native-executable',type=Path,default=BINARY)
    parser.add_argument('--fcclasses-executable',type=Path)
    parser.add_argument('--grain-cm',type=float,default=1.)
    parser.add_argument('--output',default='standalone-water-general-v1')
    args=parser.parse_args()
    if Path(args.output).name!=args.output:raise ValueError('Named benchmark output required')
    binary=args.native_executable
    z=np.load(ROOT/'water-FC-TI/model.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
    out=ROOT/args.output;out.mkdir(exist_ok=True);rows=[]
    for method in ('TI','TD'):
        path=out/(method+'.dat')
        write_native_harmonic_input(model,path,method=method,operator='FC',temperature_K=298.15,
            gaussian_sigma_cm=50/np.sqrt(2*np.log(2)),grain_cm=args.grain_cm)
        reference=np.load(ROOT/f'matched-water-timing-v2/native-{method}-optimized-final-1/spectrum.npz')
        for repeat in range(3):
            prefix=out/f'{method}-{repeat+1}'
            record=prefix.with_name(prefix.name+'-timing.json')
            if record.exists():rows.append(json.loads(record.read_text()));continue
            start=perf_counter()
            (subprocess.run([str(binary),str(path),str(prefix)],capture_output=True,text=True,
                env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},check=True))
            wall=perf_counter()-start
            meta=json.loads(prefix.with_name(prefix.name+'-result.json').read_text())
            data=np.loadtxt(prefix.with_name(prefix.name+'-spectrum.tsv'),skiprows=1)
            comparison=np.interp(data[:,0],reference['wavenumbers_cm'],reference['molar_epsilon'])
            error=float(max(abs(data[:,1]-comparison))/max(reference['molar_epsilon']))
            row=dict(program='C++',method=method,repeat=repeat+1,whole_process_wall_seconds=wall,
                error_over_native_reference_peak=error,execution=meta)
            record.write_text(json.dumps(row,indent=2)+'\n');rows.append(row);print(json.dumps(row),flush=True)
        if args.fcclasses_executable is not None:
            source=ROOT/'matched-water-timing-v2'/f'FCclasses3-{method}-1'
            for repeat in range(3):
                directory=out/f'FCclasses3-{method}-{repeat+1}';directory.mkdir(exist_ok=True)
                record=directory/'timing.json'
                if record.exists():rows.append(json.loads(record.read_text()));continue
                for item in source.iterdir():
                    if item.suffix=='.inp' or item.name in ('freq1.dat','freq2.dat','dusch.dat','disp.dat','eldip.dat'):
                        shutil.copyfile(item,directory/item.name)
                inputs=list(directory.glob('*.inp'))
                if len(inputs)!=1:raise ValueError('Unique approved FCclasses input required')
                start=perf_counter()
                with (directory/'console.log').open('w') as stream:
                    subprocess.run([str(args.fcclasses_executable),inputs[0].name],cwd=directory,
                        stdout=stream,stderr=subprocess.STDOUT,check=True,
                        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
                wall=perf_counter()-start
                spectrum=np.loadtxt(directory/f'spec_Int_{method}.dat')
                frozen=np.loadtxt(source/f'spec_Int_{method}.dat')
                if spectrum.shape!=frozen.shape:raise ValueError('FCclasses spectrum grid changed')
                row=dict(program='FCclasses3 FFTW',method=method,repeat=repeat+1,whole_process_wall_seconds=wall,
                    change_from_frozen_over_peak=float(max(abs(spectrum[:,1]-frozen[:,1]))/max(frozen[:,1])))
                record.write_text(json.dumps(row,indent=2)+'\n');rows.append(row);print(json.dumps(row),flush=True)
    report=dict(host=socket.getfqdn(),input='same physical model, no precomputed Gaussian or transition strengths',
        scope='Complete process includes Gaussian preparation, TI or analytic TD, transform/broadening and spectral export',
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),rows=rows,
        fcclasses_executable=str(args.fcclasses_executable),
        fcclasses_binary_sha256=(None if args.fcclasses_executable is None else hashlib.sha256(args.fcclasses_executable.read_bytes()).hexdigest()),
        native_output_grain_cm=args.grain_cm,native_output_points=len(data),
        compilation_excluded=True,electronic_jobs=0,BLAS_threads=1,
        TD_note='4097 sampled damped correlation points, eightfold FFT padding; same Fourier grid as prior 32769-point reference')
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
