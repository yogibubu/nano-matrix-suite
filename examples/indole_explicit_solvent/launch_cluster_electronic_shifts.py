"""Bounded two-process Mac Studio queue and automatic complete-ensemble mean."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser();parser.add_argument('clusters',type=Path);parser.add_argument('reference',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--vacuum-pid',type=int);args=parser.parse_args()
    assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    output=args.output.resolve();output.mkdir(exist_ok=True,parents=True)
    code=Path(__file__).resolve().parent
    lock=output/'queue.lock'
    with lock.open('x') as stream:stream.write(str(os.getpid()))
    state={}
    def run(point):
        if point=='vacuum' and args.vacuum_pid is not None:
            print(json.dumps(dict(event='FOLLOW_EXISTING_VACUUM',pid=args.vacuum_pid)),flush=True)
            while True:
                try:os.kill(args.vacuum_pid,0)
                except ProcessLookupError:break
                time.sleep(5)
            done=output/'points/vacuum/result.json'
            status=0 if done.exists() and json.loads(done.read_text())['status']=='PASS' else 1
            return point,status
        env=dict(os.environ,OMP_NUM_THREADS='12',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TMPDIR=str(output/'scratch'))
        (output/'scratch').mkdir(exist_ok=True)
        with (output/f'{point}.log').open('a') as log:
            process=subprocess.Popen([sys.executable,str(code/'run_cluster_electronic_shift.py'),str(args.clusters.resolve()),str(args.reference.resolve()),str(output/'points'),point,'--threads','12'],stdout=log,stderr=subprocess.STDOUT,env=env)
            print(json.dumps(dict(event='START',point=point,pid=process.pid,time=time.time())),flush=True)
            status=process.wait()
        print(json.dumps(dict(event='END',point=point,returncode=status,time=time.time())),flush=True)
        return point,status
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for point,status in pool.map(run,['vacuum','C001','C002','C003','C004','C005','C006']):state[point]=status
        (output/'queue_result.json').write_text(json.dumps(state,indent=2)+'\n')
        subprocess.run([sys.executable,str(code/'average_cluster_solvent_shifts.py'),str(args.clusters.resolve()),str(output/'points'),str(output/'population_average.json')],check=True)
    finally:lock.unlink()


if __name__=='__main__':main()
