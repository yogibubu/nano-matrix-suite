"""Three-run timing/strength recovery check on the same water AH-FC model.

Electronic checkpoints and existing approved l718 routes are reused verbatim.
Whole-process wall times include input, computation and spectrum export;
native in-process times are reported separately, never mixed with them.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import shutil
import socket
import subprocess
import sys
from time import perf_counter,process_time
import numpy as np
from scipy import constants
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_td import harmonic_vibronic_td
from matrix_gf.harmonic import CM_PER_HARTREE

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_fcclasses_20261029')
GDV=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_gaussian_fc_20261026')


def native_worker(method,time_points=4097):
    if method=='TI':
        from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
    start=perf_counter();cpu=process_time();z=np.load(ROOT/'water-FC-TI/model.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
    axis=model.origin_cm+np.arange(-500.,12001.);sigma=50/np.sqrt(2*np.log(2))
    if method=='TI':
        value=harmonic_vibronic_ti(model,temperature_K=298.15,operator='FC',maximum_initial_quanta=4,
            maximum_final_quanta=16,maximum_class=3,maximum_transitions=100000,
            maximum_integrals=2000000,workers=4,minimum_strength_au2=1e-18,target_fraction=.99999999)
        density=np.zeros(len(axis));energy_density=np.zeros_like(density)
        for line in value['lines']:
            energy=line['wavenumber_cm'];strength=line['weighted_strength_au2']
            shape=strength*np.exp(-.5*((axis-energy)/sigma)**2)/(sigma*np.sqrt(2*np.pi))
            density+=shape;energy_density+=energy*shape
        capture=value['diagnostics']['captured_fraction'];diagnostics=value['diagnostics']
    else:
        value=harmonic_vibronic_td(model,time_step_fs=.25,time_points=time_points,temperature_K=298.15,
            operator='FC',gaussian_sigma_cm=sigma,workers=4)
        density=np.interp(axis,value['wavenumbers_cm'],value['density_au2_per_cm'])
        energy_density=axis*density;diagnostics=value['diagnostics']
        capture=diagnostics['integrated_strength_au2']/diagnostics['zero_time_sum_rule']['total']
    factor=constants.Avogadro*constants.e**2/(40*constants.epsilon_0*constants.m_e*constants.c**2*np.log(10))
    np.savez_compressed('spectrum.npz',wavenumbers_cm=axis,molar_epsilon=factor*2/3/CM_PER_HARTREE*energy_density,
        strength_density=density)
    result=dict(method=method,temperature_K=298.15,recovered_strength_fraction=float(capture),
        finite_export_window_strength=float(np.trapezoid(density,axis)),diagnostics=diagnostics,
        inside_process_wall_seconds=perf_counter()-start,inside_process_cpu_seconds=process_time()-cpu)
    Path('native.json').write_text(json.dumps(result,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--native-worker',choices=('TI','TD'))
    parser.add_argument('--fcclasses-approved',action='store_true',help='Only after explicit BOLZTHR/CLASSIC approval')
    parser.add_argument('--refine-native-td',action='store_true')
    parser.add_argument('--optimized-native',action='store_true')
    parser.add_argument('--td-time-points',type=int,default=4097)
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if args.native_worker:native_worker(args.native_worker,args.td_time_points);return
    out=ROOT/'matched-water-timing-v2';out.mkdir(exist_ok=True)
    lock=(out/'execution.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=[]
    launcher=Path(sys.argv[0]).resolve()
    programs=['native','l718']+(['FCclasses3'] if args.fcclasses_approved else [])
    if args.refine_native_td or args.optimized_native:programs=['native']
    for program in programs:
        for method in (('TD',) if args.refine_native_td else ('TI','TD')):
            for repeat in range(3):
                name=f'{program}-{method}'+('-optimized-final' if args.optimized_native else '-fine' if args.refine_native_td else '')
                directory=out/f'{name}-{repeat+1}';directory.mkdir(exist_ok=True)
                record=directory/'timing.json'
                if record.exists():rows.append(json.loads(record.read_text()));continue
                if program=='native':
                    command=[sys.executable,str(launcher),'--native-worker',method]
                    if args.refine_native_td or (args.optimized_native and method=='TD'):command+=['--td-time-points','32769']
                elif program=='l718':
                    name='water_fc_'+method.lower();shutil.copyfile(GDV/(name+'.gjf'),directory/(name+'.gjf'))
                    command=['/home/enzo/gaussian_versions/gdv.j32/gdv/gdv',name+'.gjf']
                else:
                    source=ROOT/f'water-FC-{method}'
                    for name in ('freq1.dat','freq2.dat','dusch.dat','disp.dat','eldip.dat'):shutil.copyfile(source/name,directory/name)
                    (directory/'fcc.inp').write_text((source/'fcc.inp').read_text()+'BOLZTHR = 1e-12\nCLASSIC = NO\n')
                    command=['/home/enzo/software/fcclasses3-3.0.4-installed/bin/fcclasses3','fcc.inp']
                before=resource.getrusage(resource.RUSAGE_CHILDREN);start=perf_counter()
                with (directory/'console.log').open('w') as stream:
                    subprocess.run(command,cwd=directory,stdout=stream,stderr=subprocess.STDOUT,check=True,
                        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),
                            'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'})
                wall=perf_counter()-start;after=resource.getrusage(resource.RUSAGE_CHILDREN)
                row=dict(program=program,method=method,repeat=repeat+1,whole_process_wall_seconds=wall,
                    whole_process_cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime)
                if program=='native':row['native']=json.loads((directory/'native.json').read_text())
                elif program=='l718':
                    log=(directory/('water_fc_'+method.lower()+'.log')).read_text()
                    if 'Normal termination' not in log:raise ValueError('l718 not completed')
                    row['actual_temperature_K']=float(re.search(r'Temperature of simulation:\s*([\d.]+)',log)[1])
                    if method=='TI':row['reported_progression_percent']=float(re.findall(r'Final progression:\s*([\d.]+)%',log)[-1])
                else:
                    log=(directory/'fcc.out').read_text()
                    if 'FCclasses finished' not in log:raise ValueError('FCclasses not completed')
                    if method=='TI':row['reported_FC_recovery_per_mother_state']=[float(v.replace('D','E')) for v in re.findall(r'FINAL FCT\s+([\d.EeD+\-]+)',log)]
                record.write_text(json.dumps(row,indent=2)+'\n');rows.append(row)
    result=dict(host=socket.getfqdn(),method='B3LYP/6-31+G(d) Cartesian AH FC unit dipole',
        temperature_K=298.15,Gaussian_HWHM_cm=50.,new_electronic_points=0,
        repetitions=3,execution='sequential whole processes, no simultaneous comparison jobs',
        timing_scope='From prepared backend input through spectral export; process startup included',
        thread_budget=4,FCclasses_note='Serial main loop with up to four OpenBLAS threads',
        native_note='Each process imports Python and loads its compiled recurrence cache; in-process timings separate',rows=rows)
    filename='native-optimized-final.json' if args.optimized_native else 'native-TD-refinement.json' if args.refine_native_td else 'result.json'
    (out/filename).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
