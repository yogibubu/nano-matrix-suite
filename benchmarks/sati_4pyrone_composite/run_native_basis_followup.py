#!/usr/bin/env python3
"""One-off followup of requested occupation refinements after the inclusion sweep."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys
import time


def process_matches(pid,name):
    try:return name.encode() in Path('/proc',str(pid),'cmdline').read_bytes()
    except (FileNotFoundError,PermissionError):return False


def dependency_ready(path):
    data=json.loads(Path(path).read_text())
    states=[j['status'] for j in data['jobs']]
    if any(s not in ('pending','running','completed','failed') for s in states):
        raise ValueError('Unknown inclusion-control status')
    return bool(states) and all(s in ('completed','failed') for s in states)


def active_scientific_workers(root,proc_root=Path('/proc')):
    pids=set()
    for name in ('mode-convergence','mode-convergence-fast','basis-refinement'):
        path=root/name/'queue-progress.json'
        if not path.exists():continue
        for job in json.loads(path.read_text())['jobs']:
            if job.get('status')!='running' or 'pid' not in job:continue
            try:command=(proc_root/str(job['pid'])/'cmdline').read_bytes()
            except (FileNotFoundError,PermissionError):continue
            if any(token in command for token in
                    (b'run_native_mode_increment.py',b'run_native_basis_refinement.py')):
                pids.add(job['pid'])
    return len(pids)


def verified_requests(root,request):
    """Bind explicit refinement requests to immutable completed source results."""
    jobs=[]
    for item in request['jobs']:
        name=item['source_name']
        if Path(name).name!=name or name in ('.','..'):
            raise ValueError('Invalid source control name')
        source=root/'mode-convergence-fast'/name
        result_path=source/'result.json';raw=result_path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=item['source_result_sha256']:
            raise ValueError('Refinement request source changed')
        result=json.loads(raw)
        if not result.get('completed') or result['state']!='S0':
            raise ValueError('Successful S0 source required')
        cap=max(result['extra_occupation_caps'])+1
        jobs.append(dict(name=name+f'-cap{cap:02d}',source_name=name,state='S0',
            mode_1based=result['extra_mode_1based'],maximum_extra_quanta=cap,
            source_result_sha256=item['source_result_sha256'],status='pending'))
    if not jobs or len({j['name'] for j in jobs})!=len(jobs):
        raise ValueError('Nonempty unique refinement requests required')
    return jobs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-campaign',type=Path,required=True)
    parser.add_argument('--controls-root',type=Path,required=True)
    parser.add_argument('--verification-report',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    if not 1<=args.workers<=2:raise ValueError('One or two refinement processes required')
    repository=Path(__file__).resolve().parents[2]
    verification=json.loads(args.verification_report.read_text())
    if not verification.get('passed'):raise ValueError('Verified source bundle required')
    for name,sha in verification['source_sha256'].items():
        if hashlib.sha256((repository/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Source differs from qualified bundle: '+name)
    root=args.controls_root/'basis-refinement';root.mkdir(exist_ok=True)
    request=json.loads((root/'requests.json').read_text())
    jobs=verified_requests(args.controls_root,request)
    path=root/'queue-progress.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if process_matches(saved['queue_pid'],'run_native_basis_followup.py'):
            raise RuntimeError('Another live refinement coordinator exists')
        if {(j['name'],j['source_result_sha256']) for j in jobs}!={
                (j['name'],j['source_result_sha256']) for j in saved['jobs']}:
            raise ValueError('Saved followup covers different requests')
        jobs=saved['jobs']
    status=dict(stage='waiting for first inclusion sweep',queue_pid=os.getpid(),jobs=jobs,
        workers=args.workers,memory_gib_per_process=128,threads_per_process=4,
        all_mode_rate_converged=False)
    def write():
        status['completed_jobs']=[j['name'] for j in jobs if j['status']=='completed']
        status['failed_jobs']=[j['name'] for j in jobs if j['status']=='failed']
        temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status,indent=2)+'\n');temporary.replace(path)
    write()
    dependency=args.controls_root/'mode-convergence-fast/queue-progress.json'
    while not dependency_ready(dependency):time.sleep(20)
    if (args.controls_root/'convergence-protocol.json').exists():
        status['stage']='systematic pair and triple potential diagnostics';write()
        driver=Path(__file__).with_name('run_native_convergence_protocol.py')
        command=[sys.executable,'-u',str(driver),'--source-campaign',str(args.source_campaign),
            '--controls-root',str(args.controls_root),'--output',str(root/'protocol-controls')]
        env=dict(os.environ,OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',OMP_NUM_THREADS='4')
        with (root/'protocol-controls.log').open('ab') as log:
            process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env)
        if process.returncode:
            status['stage']='protocol diagnostics need attention';write()
            raise RuntimeError('Systematic protocol diagnostics failed; see protocol-controls.log')
    shared=root/'shared';shared.mkdir(exist_ok=True)
    source_shared=args.controls_root/'mode-convergence-fast/shared/S0-core-potential.npz'
    target_shared=shared/source_shared.name
    if target_shared.exists():
        if hashlib.sha256(target_shared.read_bytes()).digest()!=hashlib.sha256(source_shared.read_bytes()).digest():
            raise ValueError('Prepared parent cache differs')
    else:shutil.copy2(source_shared,target_shared)
    status['stage']='running requested basis refinements';write()
    active={};driver=Path(__file__).with_name('run_native_basis_refinement.py')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    for job in jobs:
        if job['status']=='running':active[job['name']]=(None,None)
    try:
        while any(j['status'] in ('pending','running') for j in jobs):
            available=max(0,4-active_scientific_workers(args.controls_root));started=0
            for job in jobs:
                if len(active)>=args.workers or started>=available:break
                if job['status']!='pending':continue
                output=root/job['name'];log=(root/(job['name']+'.log')).open('ab')
                command=[sys.executable,'-u',str(driver),'--source-campaign',str(args.source_campaign),
                    '--controls-root',str(args.controls_root),'--state','S0',
                    '--extra-mode',str(job['mode_1based']),'--output',str(output),
                    '--resume-acquisition-from',str(args.controls_root/'mode-convergence-fast'/job['source_name'])]
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env)
                job.update(status='running',pid=process.pid,started_utc=time.time())
                active[job['name']]=(process,log)
                started+=1
            for job in jobs:
                if job['status']!='running':continue
                process,log=active[job['name']]
                if process is None:
                    if process_matches(job['pid'],'run_native_basis_refinement.py'):continue
                    code=None
                else:
                    code=process.poll()
                    if code is None:continue
                result=root/job['name']/'result.json'
                success=result.exists() and json.loads(result.read_text()).get('completed') and code in (0,None)
                if log is not None:log.close()
                del active[job['name']]
                job.update(status='completed' if success else 'failed',returncode=code,finished_utc=time.time())
            write()
            if any(j['status'] in ('pending','running') for j in jobs):time.sleep(20)
        status['stage']='requested refinements completed' if all(j['status']=='completed' for j in jobs) else 'basis refinements need attention'
        write()
    finally:
        # As for the inclusion coordinator, interruption never signals workers.
        for _,log in active.values():
            if log is not None:log.close()


if __name__=='__main__':main()
