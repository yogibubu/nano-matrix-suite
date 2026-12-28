"""Continue the authorized calculation after the two electronic checkpoints finish."""
from datetime import datetime,timezone
import json,os
from pathlib import Path
import socket,subprocess,sys,time

r=Path(__file__).resolve().parent
assert socket.getfqdn()=='oracle.sns.it'
record=r/'continuation.json'
def status(value,**extra):
    record.write_text(json.dumps(dict(status=value,host=socket.getfqdn(),pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),**extra),indent=2)+'\n')
try:
    status('waiting_for_electronic_checkpoints')
    deadline=time.monotonic()+21600
    while True:
        states=[json.loads((r/('anthracene_'+s+'_FCHT')/'execution.json').read_text())['status'] for s in ['S0','S1']]
        if 'failed' in states:raise RuntimeError('Electronic job failed; preserve outputs for diagnosis')
        if states==['completed','completed']:break
        if time.monotonic()>deadline:raise TimeoutError('Electronic wait exceeded six hours; jobs remain preserved')
        time.sleep(10)
    status('computing_complete_anthracene_FCHT')
    executable='/local/scratch/home/enzo/matrix_jobs/sati_standalone_20261101/bin/sati-harmonic'
    subprocess.run([sys.executable,str(r/'compute.py'),str(r/'inputs'),str(r/'fcht-calculations'),'--molecule','anthracene','--property-root',str(r),'--executable',executable],check=True)
    status('waiting_for_four_original_profiles')
    while not (r/'calculations/summary.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Original profiles not complete; outputs remain preserved')
        time.sleep(10)
    subprocess.run([sys.executable,str(r/'analyze.py'),str(r)],check=True)
    status('comparison_completed')
except Exception as e:
    status('failed',error=repr(e));raise
