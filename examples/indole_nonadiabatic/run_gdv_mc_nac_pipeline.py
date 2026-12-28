#!/usr/bin/env python3
"""Continue the approved native SA-CASSCF response from its completed reference."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

root=Path(sys.argv[1]);assert socket.getfqdn()=='oracle.sns.it'
reference=root/'reference_fullrank';target=root/'nac'
plan=json.loads((target/'plan.json').read_text());assert plan['status']=='AUTHORIZED_FULL_DIAG'
assert hashlib.sha256((target/plan['input']).read_bytes()).hexdigest()==plan['input_sha256']
statusfile=root/'pipeline_status.json'

def status(value,**details):
    p=statusfile.with_suffix('.tmp');p.write_text(json.dumps(dict(status=value,pid=os.getpid(),**details),indent=2)+'\n');p.replace(statusfile)

status('WAITING_FOR_REFERENCE')
while True:
    text=(reference/'reference.log').read_text()
    if 'Error termination'in text:
        status('REFERENCE_STOPPED_PRESERVING_ALL_FILES');raise RuntimeError('reference stopped; no automatic restart')
    if 'Normal termination'in text:
        if 'MATRIX MC energies'not in text:
            status('REFERENCE_MISSING_MC_ENERGIES');raise RuntimeError('native MC energies must be present')
        break
    time.sleep(15)
chk=reference/'SA.chk';assert chk.exists()
if (target/'nac.log').exists():
    raise RuntimeError('preserve existing response and resume explicitly')
(target/'scratch').mkdir(exist_ok=True)
env=dict(os.environ,GAUSS_SCRDIR=str(target/'scratch'),OMP_NUM_THREADS='16',MKL_NUM_THREADS='16',OPENBLAS_NUM_THREADS='2')
with (target/plan['input']).open('rb')as inp,(target/'nac.log').open('wb')as log:
    child=subprocess.Popen(['/home/enzo/matrix/bin/matrix-gdv'],stdin=inp,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=target)
    record=dict(pid=child.pid,input_sha256=plan['input_sha256'],reference_checkpoint_sha256=hashlib.sha256(chk.read_bytes()).hexdigest(),host=socket.getfqdn())
    (target/'launch.json').write_text(json.dumps(record,indent=2)+'\n');status('NAC_RUNNING',native=record)
    code=child.wait()
text=(target/'nac.log').read_text()
if code or 'Normal termination'not in text or 'Derivative Coupling'not in text:
    status('NAC_STOPPED_PRESERVING_ALL_FILES',returncode=code);raise RuntimeError('native response requires inspection')
status('NATIVE_NAC_COMPLETE_ANALYSIS_REQUIRED')
