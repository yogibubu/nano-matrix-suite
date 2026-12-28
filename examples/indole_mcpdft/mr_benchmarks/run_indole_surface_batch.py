"""Durable, qualification-gated execution of the three approved MC surfaces.

No numerical setting is changed or relaxed after a failed calculation.
Completed points remain owned by compare_indole_surfaces.py. Existing live
children are adopted on restart rather than duplicated.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from verify_mc_pbe_gradients import host_check, sha


def alive(pid, output):
    result = subprocess.run(['ps', '-p', str(pid), '-o', 'command='],
                            capture_output=True, text=True)
    return result.returncode == 0 and str(output) in result.stdout


def write_status(root, phase, **fields):
    record = dict(phase=phase, updated_UTC=datetime.now(timezone.utc).isoformat(), **fields)
    temporary = root/'batch_status.tmp'
    temporary.write_text(json.dumps(record, indent=2)+'\n')
    temporary.replace(root/'batch_status.json')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path)
    p.add_argument('qualification', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--qualification-pid', type=int)
    p.add_argument('--response-max-cycle',type=int,choices=[60,240],default=60)
    p.add_argument('--case-workers', type=int, choices=[1, 2, 3], default=3)
    a = p.parse_args(); host = host_check()
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output/'batch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = Path(__file__).parent
    while not a.qualification.exists():
        write_status(a.output, 'waiting_for_indole_gradient_qualification', host=host,
                     qualifier_pid=a.qualification_pid)
        if a.qualification_pid is None or not alive(a.qualification_pid, a.qualification.parent):
            raise RuntimeError('No completed qualification and no matching live qualifier.')
        time.sleep(30)
    gate = json.loads(a.qualification.read_text())
    assert gate['status'] == 'PASS'
    assert gate['request']['source_sha256'] == sha(source/'mc_pbe_gradients.py')
    assert gate['request']['reference_sha256'] == sha(a.reference/'wavefunction.npz')
    request = dict(driver_sha256=sha(__file__), gradient_owner_sha256=sha(source/'mc_pbe_gradients.py'),
                   surface_owner_sha256=sha(source/'compare_indole_surfaces.py'),
                   qualification_sha256=sha(a.qualification),
                   reference_sha256=sha(a.reference/'wavefunction.npz'),
                   host=host, states=['S0', 'Lb', 'La'], case_workers=a.case_workers,response_max_cycle=a.response_max_cycle,
                   settings='Exactly those fixed in each surface request; no automatic relaxation')
    identity = a.output/'batch_request.json'
    if identity.exists():
        assert json.loads(identity.read_text()) == request
    else:
        identity.write_text(json.dumps(request, indent=2)+'\n')
    jobs_file = a.output/'batch_jobs.json'
    jobs = json.loads(jobs_file.read_text()) if jobs_file.exists() else {}
    children = {}
    while True:
        complete = []
        running = []
        for state in request['states']:
            folder = a.output/f'MC_{state}'
            result_file = folder/'result.json'
            if result_file.exists():
                result = json.loads(result_file.read_text())
                assert result['status'] == 'PASS'
                complete.append(state)
            elif state in jobs:
                if alive(jobs[state]['pid'], folder):
                    running.append(state)
                else:
                    if state in children:
                        children[state].poll()
                    write_status(a.output, 'surface_failed', state=state, job=jobs[state],
                                 completed=complete)
                    raise RuntimeError(f'{state} stopped without a qualified surface; retain all checkpoints.')
        if len(complete) == 3:
            write_status(a.output, 'MC_surfaces_complete', completed=complete, request=request)
            print('ALL_THREE_MC_SURFACES_COMPLETE', flush=True)
            return
        for state in request['states']:
            if state in complete or state in jobs or len(running) >= a.case_workers:
                continue
            folder = a.output/f'MC_{state}'
            command = [sys.executable, str(source/'compare_indole_surfaces.py'),
                       str(a.reference), 'MC', state, str(folder), '--qualification', str(a.qualification),'--response-max-cycle',str(a.response_max_cycle)]
            environment = dict(os.environ, OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            logfile = a.output/f'MC_{state}.log'
            with logfile.open('a') as stream:
                process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            jobs[state] = dict(pid=process.pid, command=command, log=str(logfile))
            children[state] = process
            jobs_file.write_text(json.dumps(jobs, indent=2)+'\n')
            running.append(state)
            print('MC_SURFACE_LAUNCHED', state, process.pid, flush=True)
        write_status(a.output, 'MC_surfaces_running', completed=complete, running=running, jobs=jobs)
        time.sleep(30)


if __name__ == '__main__':
    main()
