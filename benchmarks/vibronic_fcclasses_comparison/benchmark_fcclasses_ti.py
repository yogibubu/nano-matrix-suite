"""Finite FCclasses3 TI budget/coverage curve on an unchanged saved model."""
import json
import os
from pathlib import Path
import re
import resource
import shutil
import socket
import subprocess
from time import perf_counter
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,harmonic_strength_sum_rule

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_fcclasses_20261029')


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    source=ROOT/'pyrone-S2-FCHT';z=np.load(source/'model.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
    total=harmonic_strength_sum_rule(model)['total'];det=abs(np.linalg.det(model.mode_map))
    rows=[]
    for budget in (100000,1000000,10000000):
        out=ROOT/f'pyrone-S2-FCHT-TI-MAXINT{budget}';out.mkdir(exist_ok=True)
        record=out/'benchmark.json'
        if record.exists():rows.append(json.loads(record.read_text()));continue
        for name in ('freq1.dat','freq2.dat','dusch.dat','disp.dat','eldip.dat','model.npz','export.json'):
            shutil.copyfile(source/name,out/name)
        text=(source/'fcc.inp').read_text().replace('METHOD = TD','METHOD = TI')
        text='\n'.join(line for line in text.splitlines() if not line.startswith(('NTIME','TIMETOT')))
        text+=f'\nCLASSIC = NO\nC1MAX = 30\nC2MAX = 30\nMAXINT = {budget}\n'
        (out/'fcc.inp').write_text(text)
        before=resource.getrusage(resource.RUSAGE_CHILDREN);start=perf_counter()
        with (out/'console.log').open('w') as stream:
            subprocess.run(['/home/enzo/software/fcclasses3-3.0.4-installed/bin/fcclasses3','fcc.inp'],
                cwd=out,stdout=stream,stderr=subprocess.STDOUT,check=True,
                env={**os.environ,'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'})
        wall=perf_counter()-start;after=resource.getrusage(resource.RUSAGE_CHILDREN)
        log=(out/'fcc.out').read_text()
        if 'FCclasses finished' not in log:raise ValueError('Incomplete FCclasses execution')
        value=lambda pattern:float(re.findall(pattern,log)[-1].replace('D','E'))
        raw_moment=value(r'zero-order moment stick spectrum\s+([\d.EeD+\-]+)')
        physical=raw_moment/det
        row=dict(host=socket.getfqdn(),MAXINT_per_class=budget,wall_seconds=wall,
            cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
            reported_fraction=value(r'RECOVERED FRACTION OF THE FULL SPECTRUM=\s*([\d.]+)'),
            raw_stick_strength=raw_moment,physical_stick_strength=physical,common_exact_strength_sum=total,
            recovered_fraction_common_sum=float(physical/total),
            computed_integrals=value(r'n integrals computed up to now\s+([\d.EeD+\-]+)'),
            maximum_class=int(max(map(int,re.findall(r'COMBINATION BANDS OF CLASS C(\d+)',log)))),
            normalization='Stick zero-order moment times abs(det(J_FCC)); exact common operator sum in denominator',
            repetitions=1,thread_budget=4)
        record.write_text(json.dumps(row,indent=2)+'\n');rows.append(row);print(json.dumps(row),flush=True)
    (ROOT/'S2-TI-cost-coverage.json').write_text(json.dumps(dict(cases=rows,
        scope='Finite class-C7 controls; MAXINT is per class, not a common transition budget',
        native_comparison='Use archived native selection cost/coverage; different algorithms and total integral counts'),indent=2)+'\n')


if __name__=='__main__':main()
