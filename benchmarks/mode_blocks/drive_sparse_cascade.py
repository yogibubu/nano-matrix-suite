"""Qualify a prepared molecular model, then resume verified cascade stages."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def status(path,**values):
    value=dict(updated_utc=datetime.now(timezone.utc).isoformat(),driver_pid=os.getpid(),**values)
    pending=path.with_suffix('.pending.json');pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','model','internal','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--wait-pid',type=int);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--seconds-per-stage',type=float,default=1800.)
    p.add_argument('--new-pairs-per-stage',type=int,default=150000)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    root=a.output.parent;logs=root/'logs';logs.mkdir(exist_ok=True);where=root/'production_status.json'
    scripts=Path(__file__).resolve().parent
    def run(script,extra,name):
        status(where,phase=name,active_script=script)
        with (logs/(name+'.log')).open('w') as out:
            subprocess.run([sys.executable,str(scripts/script),*extra],stdout=out,stderr=subprocess.STDOUT,check=True)
    def qualified(path):
        if not path.exists():return False
        value=json.loads(path.read_text())
        hashes=value.get('source_sha256',{})
        return bool(hashes) and all(Path(name).exists() and hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
                                   for name,digest in hashes.items())
    try:
        if a.wait_pid:
            status(where,phase='waiting-for-fixed-model',preparation_pid=a.wait_pid)
            while True:
                try:os.kill(a.wait_pid,0)
                except ProcessLookupError:break
                time.sleep(5)
        model=json.loads((a.model/'preparation_status.json').read_text())
        if model['phase']!='prepared':raise ValueError('Fixed-model assembly did not finish successfully')
        common=['--case',str(a.case),'--model',str(a.model)]
        if not qualified(root/'partition/partition.json'):
            run('qualify_cascade_partition.py',common+['--internal',str(a.internal),'--output',str(root/'partition')],'qualify_partition')
        if not qualified(root/'qualification/native_qualification.json'):
            run('qualify_sparse_cascade_native.py',common+['--output',str(root/'qualification')],'qualify_cold_hot_native')
        fixed_paths=[a.model/'reference.npz',a.model/'preparation.npz',a.case/'field.npz',a.case/'dipole.npz',
                     root/'partition/partition.json',root/'qualification/native_qualification.json']
        fixed={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in fixed_paths};protected={}
        previous=root/'verified_stages'
        completed=[int(x.name) for x in previous.iterdir() if x.is_dir() and x.name.isdigit()] if previous.exists() else []
        budget=a.new_pairs_per_stage;iteration=max(completed,default=-1)+1
        while True:
            for name,digest in {**fixed,**protected}.items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError('Immutable cascade input changed')
            run('run_sparse_cascade.py',common+['--output',str(a.output),'--workers',str(a.workers),
                '--maximum-seconds',str(a.seconds_per_stage),'--maximum-new-pairs',str(budget),'--target','.01'],f'acquire_{iteration:04d}')
            run('verify_sparse_cascade.py',common+['--output',str(a.output)],f'verify_{iteration:04d}')
            verified=json.loads((a.output/'verification.json').read_text())
            protected={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in a.output.glob('source_*.npz') if '.pending' not in x.name}
            snapshot=root/'verified_stages'/f'{iteration:04d}'
            snapshot.mkdir(parents=True,exist_ok=False)
            for name in ('report.json','verification.json','cascade.npz','spectrum.npz'):
                (snapshot/name).write_bytes((a.output/name).read_bytes())
            (snapshot/'provenance.json').write_text(json.dumps(dict(fixed_inputs=fixed,old_source_columns=protected),indent=2)+'\n')
            status(where,phase='converged' if verified['target_reached'] else 'verified-checkpoint',
                sources=verified['verified_sources'],unresolved_probability=verified['unresolved_probability'],
                verified_checkpoint=str(snapshot),new_electronic_jobs=0)
            if verified['target_reached']:break
            report=json.loads((a.output/'report.json').read_text())
            if report['status']=='pair-budget':budget=min(budget*2,model['states']*(model['states']+1)//2)
            iteration+=1
    except Exception as exc:
        status(where,phase='failed',reason=str(exc));raise


if __name__=='__main__':main()
