"""Cold-process TI comparison at a declared minimum exact strength recovery.

The native adaptive selector stops at the target; FCclasses uses its qualified
fixed class budget. Both must pass the same exact operator-sum criterion.
Every completed process is saved and reused on resumption.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from time import perf_counter
import numpy as np
from scipy import constants
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,harmonic_strength_sum_rule


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--native-executable',type=Path,required=True)
    p.add_argument('--fcclasses-executable',type=Path,required=True)
    p.add_argument('--target',type=float,default=.54)
    p.add_argument('--fcclasses-budget',type=int,default=10000000)
    p.add_argument('--worker',type=Path)
    p.add_argument('--native-maximum-class',type=int)
    p.add_argument('--native-maximum-final-quanta',type=int,default=16)
    a=p.parse_args()
    if not 0<a.target<=1:raise ValueError('Target must be in (0,1]')
    z=np.load(a.source/'model.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
    if a.worker:
        from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
        from matrix_trinity import save_vibronic_columns
        from matrix_trinity.vibronic_workflow import vibronic_json_value
        result=harmonic_vibronic_ti(model,operator='FCHT',selection='adaptive',backend='cpp',
            native_executable=a.native_executable,workers=1,recurrence_workers=1,
            target_fraction=a.target,maximum_class=a.native_maximum_class,
            maximum_final_quanta=a.native_maximum_final_quanta,maximum_states=300000,maximum_transitions=300000,
            maximum_integrals=1000000,line_format='columns',selection_batch_size=4096,
            checkpoint_path=a.worker/'checkpoint.npz',checkpoint_interval_batches=1000,
            checkpoint_interval_seconds=3600.)
        columns=result.pop('line_columns');result.pop('lines',None)
        save_vibronic_columns(a.worker/'lines.npz',columns,compression_level=0)
        # Same Gaussian stick convolution and absolute conversion as benchmark_water.
        sigma=50/np.sqrt(2*np.log(2));axis=model.origin_cm+np.arange(-1000.,14001.,5.)
        profile=np.zeros_like(axis)
        prefactor=constants.Avogadro*constants.e**2/(40*constants.epsilon_0*constants.m_e*constants.c**2*np.log(10))*2/3/CM_PER_HARTREE
        with np.load(a.worker/'lines.npz') as saved:
            energies=saved['wavenumber_cm'];strengths=saved['weighted_strength_au2']
        for energy,strength in zip(energies,strengths):
            lo=np.searchsorted(axis,energy-12*sigma);hi=np.searchsorted(axis,energy+12*sigma)
            profile[lo:hi]+=prefactor*energy*strength*np.exp(-.5*((axis[lo:hi]-energy)/sigma)**2)/(sigma*np.sqrt(2*np.pi))
        np.savetxt(a.worker/'spectrum.tsv',np.column_stack([axis,profile]))
        (a.worker/'diagnostics.json').write_text(json.dumps(vibronic_json_value(result['diagnostics']),indent=2)+'\n')
        return
    a.output.mkdir(parents=True,exist_ok=True)
    identity=dict(model_sha256=hashlib.sha256((a.source/'model.npz').read_bytes()).hexdigest(),
        native_sha256=hashlib.sha256(a.native_executable.read_bytes()).hexdigest(),
        fcclasses_sha256=hashlib.sha256(a.fcclasses_executable.read_bytes()).hexdigest(),
        target=a.target,fcclasses_budget=a.fcclasses_budget,
        native_maximum_class=a.native_maximum_class,native_maximum_final_quanta=a.native_maximum_final_quanta)
    path=a.output/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Campaign identity changed')
    path.write_text(json.dumps(identity,indent=2)+'\n')
    total=harmonic_strength_sum_rule(model)['total'];det=abs(np.linalg.det(model.mode_map))
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
        'PYTHONPATH':os.pathsep.join(sys.path)}
    rows=[]
    for repeat in range(3):
        for program in (('native','FCclasses3') if repeat%2==0 else ('FCclasses3','native')):
            out=a.output/f'{program}-{repeat+1}';out.mkdir(exist_ok=True);record=out/'timing.json'
            if record.exists():rows.append(json.loads(record.read_text()));continue
            if program=='native':
                command=[sys.executable,str(Path(sys.argv[0]).resolve()),*sys.argv[1:],'--worker',str(out)]
            else:
                for name in ('freq1.dat','freq2.dat','dusch.dat','disp.dat','eldip.dat'):
                    shutil.copyfile(a.source/name,out/name)
                text=(a.source/'fcc.inp').read_text().replace('METHOD = TD','METHOD = TI')
                text='\n'.join(l for l in text.splitlines() if not l.startswith(('NTIME','TIMETOT','CLASSIC','C1MAX','C2MAX','MAXINT')))
                text+=f'\nCLASSIC = NO\nC1MAX = 30\nC2MAX = 30\nMAXINT = {a.fcclasses_budget}\n'
                (out/'fcc.inp').write_text(text)
                command=[str(a.fcclasses_executable),'fcc.inp']
            start=perf_counter()
            with (out/'console.log').open('w') as stream:
                subprocess.run(command,cwd=out,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=1200)
            wall=perf_counter()-start
            if program=='native':
                d=json.loads((out/'diagnostics.json').read_text());fraction=d['captured_fraction']
                extras=dict(evaluated_transitions=d['evaluated_transitions'])
            else:
                log=(out/'fcc.out').read_text()
                if 'FCclasses finished' not in log:raise RuntimeError('Incomplete FCclasses')
                raw=float(re.findall(r'zero-order moment stick spectrum\s+([\d.EeD+\-]+)',log)[-1].replace('D','E'))
                fraction=raw/det/total;extras={}
            if fraction<a.target:raise RuntimeError('Exact recovery target was not reached')
            row=dict(program=program,repeat=repeat+1,wall_seconds=wall,fraction=fraction,**extras)
            record.write_text(json.dumps(row,indent=2)+'\n');rows.append(row);print(json.dumps(row),flush=True)
    report=dict(identity,host=socket.getfqdn(),threads=1,exclusive_host=False,rows=rows,
        medians={k:float(np.median([r['wall_seconds'] for r in rows if r['program']==k])) for k in ('native','FCclasses3')},
        common_exact_strength_sum=total,
        scope='Cold process including Python imports/native setup or FCclasses startup, selection, assignments, Gaussian profile and export; native checkpoint included',
        completeness='Both exceed the declared minimum, with batch/class overshoot reported; not identical transition sets')
    report['speed_ratio']=report['medians']['FCclasses3']/report['medians']['native']
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
