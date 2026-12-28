"""Bounded compute-host queue for the seven explicitly requested molecules."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('basis',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    out=args.root/'ee27_extension';out.mkdir(exist_ok=True)
    def run(name):
        dest=out/name;dest.mkdir(exist_ok=True)
        # A previous orchestration attempt may still be finishing an SCF.
        # Wait for it rather than running a second process on its checkpoint.
        while True:
            processes=subprocess.check_output(['ps','-axo','command'],text=True).splitlines()
            running=any('run_ee27_extension.py ' in x and (' '+name+' '+str(dest)) in x for x in processes)
            if not running:break
            time.sleep(5)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
        command=[sys.executable,str(Path(__file__).with_name('run_ee27_extension.py')),str(args.root),str(args.basis),name,str(dest)]
        with (dest/'launcher.log').open('a') as log:
            code=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env).returncode
        return name,dict(returncode=code,reference_complete=(dest/'raw_result.json').exists())
    result={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending=[pool.submit(run,n) for n in ['acetone','acetaldehyde','pyrazine','napthalene','pyridazne','pyrimidine','cyclopent']]
        for item in as_completed(pending):
            name,record=item.result();result[name]=record
            (out/'queue_status.json').write_text(json.dumps(result,indent=2)+'\n')
            print(name,record,flush=True)
    assert all(r['returncode']==0 and r['reference_complete'] for r in result.values())


if __name__=='__main__':main()
