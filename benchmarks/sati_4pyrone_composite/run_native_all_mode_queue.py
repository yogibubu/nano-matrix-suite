#!/usr/bin/env python3
"""One-off Oracle dependency queue for paired FGR inclusion of every remaining mode."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys
import time


def dependency_status(controls_root, pid):
    """A failed/missing dependency cannot silently release the queued jobs."""
    complete=controls_root/'controls/complete.json'
    if complete.exists():
        result=json.loads(complete.read_text())
        if not result.get('completed'):raise RuntimeError('Three-mode controls report failure')
        for name in ('basis-rate-42000-46000.json','basis-rate-46000-50000.json'):
            report=json.loads((controls_root/'controls'/name).read_text())
            for value in report['rates'].values():
                if not math.isfinite(value['rate_s_1']):raise ValueError('Nonfinite three-mode rate')
        return True
    try:running=b'run_native_weekend_controls.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
    except FileNotFoundError:running=False
    if not running:raise RuntimeError('Three-mode process ended without successful final reports')
    return False


class AdoptedWorker:
    """Observe an existing scientific process without sending it a signal."""
    def __init__(self,pid,output):self.pid=pid;self.output=output
    def poll(self):
        try:
            if b'run_native_mode_increment.py' in Path(f'/proc/{self.pid}/cmdline').read_bytes():return None
        except FileNotFoundError:pass
        result=self.output/'result.json'
        return 0 if result.exists() and json.loads(result.read_text()).get('completed') else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-campaign',type=Path,required=True)
    p.add_argument('--controls-root',type=Path,required=True)
    p.add_argument('--dependency-pid',type=int,required=True)
    p.add_argument('--verification-report',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--queue-name',default='mode-convergence')
    p.add_argument('--resume-from-queue',type=Path)
    p.add_argument('--resume-state',action='store_true')
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    if not 1<=a.workers<=4:raise ValueError('Declared campaign limit: one to four concurrent processes')
    verification=json.loads(a.verification_report.read_text())
    if not verification.get('passed'):raise RuntimeError('Algorithm verification required before queue release')
    repository=Path(__file__).resolve().parents[2]
    for name,digest in verification['source_sha256'].items():
        if hashlib.sha256((repository/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Source changed after verification: '+name)
    if Path(a.queue_name).name!=a.queue_name or a.queue_name in ('.','..'):
        raise ValueError('queue name must be a single directory component')
    root=a.controls_root/a.queue_name;root.mkdir(parents=True,exist_ok=True)
    saved=None
    if (root/'queue-progress.json').exists():
        if not a.resume_state:raise FileExistsError('Existing queue state must be inspected before any relaunch')
        saved=json.loads((root/'queue-progress.json').read_text())
        try:
            if b'run_native_all_mode_queue.py' in Path('/proc/'+str(saved['queue_pid'])+'/cmdline').read_bytes():
                raise RuntimeError('Another live coordinator owns this queue')
        except FileNotFoundError:pass
    (root/'queue.pid').write_text(str(os.getpid())+'\n')
    def write(data):
        path=root/'queue-progress.json';temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temporary.replace(path)
    status=dict(stage='waiting for three-mode controls',dependency_pid=a.dependency_pid,
        queue_pid=os.getpid(),workers=a.workers,memory_gib_per_process=128,threads_per_process=4,
        verification_report_sha256=hashlib.sha256(a.verification_report.read_bytes()).hexdigest(),
        all_mode_rate_converged=False,jobs=saved['jobs'] if saved else [])
    write(status)
    try:
        while not dependency_status(a.controls_root,a.dependency_pid):time.sleep(20)
    except Exception as error:
        status.update(stage='dependency failed',failure=str(error));write(status);raise
    status['dependency_completed']=True
    if a.resume_from_queue is not None:
        shared=root/'shared';shared.mkdir(exist_ok=True)
        for source in (a.resume_from_queue/'shared').glob('*-core-potential.npz'):
            # Published parent caches are complete, immutable files.
            if not (shared/source.name).exists():shutil.copy2(source,shared/source.name)
        status['resumed_from_queue']=str(a.resume_from_queue)
    ranks={}
    for state in ('S0','T1'):
        evidence=json.loads((a.controls_root/'modes-controls'/state/'connected-domain-controls.json').read_text())
        ranks[state]=[row['mode_1based'] for row in evidence['ranking']]
        if len(ranks[state])!=24 or len(set(ranks[state]))!=24:raise ValueError('Every remaining mode must be represented once')
    jobs=[]
    for i in range(24):
        for state in ('S0','T1'):
            mode=ranks[state][i]
            jobs.append(dict(state=state,mode_1based=mode,name=f'{state}-mode{mode:02d}',status='pending'))
    if saved:
        if {j['name'] for j in saved['jobs']}!={j['name'] for j in jobs}:raise ValueError('Saved queue covers a different mode set')
        jobs=saved['jobs']
        for job in jobs:
            log=root/(job['name']+'.log')
            if (job['status']=='failed' and not job.get('moment_retry_count') and log.exists()
                    and 'initial-state Mehler moment grid exceeds declared budget' in log.read_text()):
                job.update(status='pending',moment_retry_count=1)
    status.update(stage='running individual mode-inclusion controls',jobs=jobs,
        interpretation='48 one-mode additions to frozen 3D parents; simultaneous multi-mode convergence remains separate')
    driver=Path(__file__).with_name('run_native_mode_increment.py');active={}
    for job in jobs:
        if job['status']=='running':
            active[job['name']]=(AdoptedWorker(job['pid'],root/job['name']),
                (root/(job['name']+'.log')).open('ab'))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    try:
        while any(job['status'] in ('pending','running') for job in jobs):
            for job in jobs:
                if len(active)>=a.workers:break
                if job['status']!='pending':continue
                output=root/job['name']
                log=(root/(job['name']+'.log')).open('ab')
                command=[sys.executable,'-u',str(driver),'--source-campaign',str(a.source_campaign),
                    '--controls-root',str(a.controls_root),'--state',job['state'],
                    '--extra-mode',str(job['mode_1based']),'--output',str(output)]
                if a.resume_from_queue is not None and (a.resume_from_queue/job['name']).exists():
                    command.extend(['--resume-acquisition-from',str(a.resume_from_queue/job['name'])])
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env)
                active[job['name']]=(process,log);job.update(status='running',pid=process.pid,started_utc=time.time())
            for job in jobs:
                if job['status']!='running':continue
                process,log=active[job['name']];code=process.poll()
                if code is None:continue
                log.close();del active[job['name']]
                result=root/job['name']/'result.json'
                success=code==0 and result.exists() and json.loads(result.read_text()).get('completed',False)
                log_path=root/(job['name']+'.log')
                retry=(not success and not job.get('moment_retry_count') and log_path.exists()
                    and 'initial-state Mehler moment grid exceeds declared budget' in log_path.read_text())
                job.update(status='completed' if success else 'pending' if retry else 'failed',
                    returncode=code,finished_utc=time.time())
                if retry:job['moment_retry_count']=1
            status['completed_jobs']=[job['name'] for job in jobs if job['status']=='completed']
            status['failed_jobs']=[job['name'] for job in jobs if job['status']=='failed'];write(status)
            if active:time.sleep(20)
        status['stage']='first inclusion sweep completed' if not status['failed_jobs'] else 'first inclusion sweep needs attention'
        status['all_mode_rate_converged']=False;write(status)
    finally:
        # Existing scientific processes are deliberately left running if this
        # coordinator is interrupted; their individual logs/checkpoints persist.
        for _,log in active.values():log.close()


if __name__=='__main__':main()
