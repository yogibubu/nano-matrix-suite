"""Run frozen calibration and outer evaluation with bounded low-priority fits."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--fit-timeout',type=float,default=2400.);a=p.parse_args()
    a.directory.mkdir(parents=True,exist_ok=True);os.nice(10)
    script=Path(__file__).with_name('validate_cascade_surrogate.py')
    status=a.directory/'run_status.json'
    def update(**values):
        status.write_text(json.dumps(dict(updated_utc=datetime.now(timezone.utc).isoformat(),driver_pid=os.getpid(),host='MAC-STUDIO',**values),indent=2)+'\n')
    try:
        for name in ('ME','M'):
            update(phase='fitting',model=name)
            with (a.directory/f'fit_{name}.log').open('w') as log:
                subprocess.run([sys.executable,str(script),'fit','--directory',str(a.directory),'--model',name],stdout=log,stderr=subprocess.STDOUT,timeout=a.fit_timeout,check=True)
        update(phase='evaluating-frozen-fits')
        with (a.directory/'evaluation.log').open('w') as log:
            subprocess.run([sys.executable,str(script),'evaluate','--directory',str(a.directory)],stdout=log,stderr=subprocess.STDOUT,timeout=300,check=True)
        update(phase='complete')
    except Exception as exc:
        update(phase='failed',reason=str(exc));raise


if __name__=='__main__':main()
