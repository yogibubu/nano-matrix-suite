"""Independent method/point queue with legacy MC checkpoint-boundary handoff."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time


def alive(pid):
    try:os.kill(pid,0)
    except ProcessLookupError:return False
    return True


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--method',choices=['MC','TD','TDA'],required=True);p.add_argument('--points',nargs='+',required=True);p.add_argument('--workers',type=int,required=True);p.add_argument('--threads',type=int,required=True);p.add_argument('--thread-budget',type=int,required=True);p.add_argument('--legacy-mc',action='append',default=[],help='PID:reserved_threads:point_directory');p.add_argument('--legacy-scf',action='append',default=[])
    a=p.parse_args();root=a.root.resolve();host=platform.node()
    assert (platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14') or host in {'oracle.sns.it','neo.sns.it'}
    assert a.threads>0 and a.workers>0 and a.thread_budget>=a.threads
    legacy=[dict(pid=int(v.split(':',2)[0]),threads=int(v.split(':',2)[1]),point=Path(v.split(':',2)[2]),kind=kind) for values,kind in [(a.legacy_mc,'MC'),(a.legacy_scf,'SCF')] for v in values]
    for item in legacy:
        command=subprocess.check_output(['ps','-p',str(item['pid']),'-o','command='],text=True).strip()
        assert 'run_cluster_electronic_shift.py' in command and item['point'].name in command
        item['command']=command
    lock=root/f'queue_{a.method}.lock'
    with lock.open('x') as stream:stream.write(str(os.getpid()))
    scratch=root/'scratch';scratch.mkdir(exist_ok=True)
    pending=list(a.points);active={};outcomes={};events=[]
    def event(**row):
        row.update(epoch=time.time(),host=host);events.append(row);print(json.dumps(row),flush=True)
        temporary=root/f'queue_{a.method}_state.tmp';temporary.write_text(json.dumps(dict(events=events,outcomes=outcomes,pending=pending,active={k:v[0].pid for k,v in active.items()}),indent=2)+'\n');temporary.replace(root/f'queue_{a.method}_state.json')
    try:
        while pending or active or any(alive(item['pid']) and not item.get('handoff') for item in legacy):
            for item in legacy:
                if item.get('handoff') or not alive(item['pid']):continue
                result=item['point']/('MC/result.json' if item['kind']=='MC' else 'TD/scf_complete.json')
                if result.exists() and (item['kind']=='SCF' or json.loads(result.read_text())['status']=='PASS'):
                    # Stop only after completed MC has been atomically saved;
                    # the independent TD owner runs on NEO, not in this child.
                    command=subprocess.check_output(['ps','-p',str(item['pid']),'-o','command='],text=True).strip()
                    assert command==item['command']
                    os.kill(item['pid'],signal.SIGTERM);item['handoff']=True
                    event(event='LEGACY_MC_COMPLETED_TD_DELEGATED' if item['kind']=='MC' else 'LEGACY_SCF_COMPLETED_TDA_DELEGATED',pid=item['pid'],point=str(item['point']))
            for point,(process,log) in list(active.items()):
                status=process.poll()
                if status is not None:
                    log.close();outcomes[point]=status;del active[point];event(event='END',point=point,method=a.method,returncode=status)
            reserved=sum(item['threads'] for item in legacy if alive(item['pid']) and not item.get('handoff'))
            while pending and len(active)<a.workers and reserved+(len(active)+1)*a.threads<=a.thread_budget:
                ready=[point for point in pending if not any(item['kind']=='SCF' and item['point'].name==point and not item.get('handoff') and alive(item['pid']) for item in legacy)]
                if not ready:break
                point=ready[0];pending.remove(point);log=(root/f'{point}_{a.method}.log').open('a')
                env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_MAX_ACTIVE_LEVELS='1',TMPDIR=str(scratch))
                command=[sys.executable,str(root/'code/run_cluster_electronic_shift.py'),str(root/'clusters'),str(root/'reference'),str(root/'points'),point,'--method',a.method,'--threads',str(a.threads)]
                for item in legacy:
                    if item['kind']=='SCF' and item['point'].name==point and (item['point']/'TD/scf_complete.json').exists():command+=['--scf-source',str(item['point']/'TD')]
                process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env)
                active[point]=(process,log);event(event='START',point=point,method=a.method,pid=process.pid,threads=a.threads,reserved_legacy_threads=reserved)
            if pending or active or any(alive(item['pid']) and not item.get('handoff') for item in legacy):time.sleep(.25)
        event(event='QUEUE_COMPLETE',method=a.method)
    finally:lock.unlink()


if __name__=='__main__':main()
