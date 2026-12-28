"""Copy only the authorized DVR campaign; verify every final remote file."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,subprocess,time
ROOT=Path(os.environ['FAM_CAMPAIGN_ROOT']).resolve();BASE=ROOT/os.environ.get('FAM_BACKUP_LOCAL_SUBDIR','DVR_three_H')
BASE.mkdir(parents=True,exist_ok=True)
REMOTE=os.environ.get('FAM_BACKUP_REMOTE_ROOT','/home/enzo/morpheus_fam/IR_FAM_20261024/DVR_three_H')
HOST=os.environ.get('FAM_BACKUP_HOST','oracle')
STATUS_REL=os.environ.get('FAM_BACKUP_STATUS_REL','status.json')
PHASE=os.environ.get('FAM_BACKUP_PHASE','acquisition')
TERMINAL=tuple(os.environ.get('FAM_BACKUP_TERMINAL_STAGES','source_acquisition_complete,failed').split(','))
PREFIX='' if PHASE=='acquisition' else PHASE+'_'


def save(value):
 p=BASE/(PREFIX+'backup_status.json');t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 while True:
  proc=subprocess.run(['rsync','-az','--partial','--timeout=90','-e','ssh -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3','--exclude=scratch/','--exclude=acquisition.lock',f'{HOST}:{REMOTE}/',str(BASE)+'/'],capture_output=True,text=True)
  try:r=json.loads((BASE/STATUS_REL).read_text())
  except (OSError,ValueError):r={}
  record=dict(updated_utc=datetime.now(timezone.utc).isoformat(),rsync_exit_code=proc.returncode,remote_stage=r.get('stage'),completed=r.get('completed'),failed=r.get('failed'),stderr_tail=proc.stderr[-1500:] if proc.returncode else '')
  save(record);print(json.dumps(record),flush=True)
  if proc.returncode==0 and r.get('stage') in TERMINAL:
   code="from pathlib import Path;import hashlib,json;p=Path('"+REMOTE+"');print(json.dumps({str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in p.rglob('*') if f.is_file() and 'scratch' not in f.relative_to(p).parts and f.name!='acquisition.lock'}))"
   remote=subprocess.run(['ssh','-o','ConnectTimeout=15','-o','ServerAliveInterval=15',HOST,'python3 -'],input=code,text=True,capture_output=True)
   if remote.returncode==0:
    manifest=json.loads(remote.stdout);different=[name for name,h in manifest.items() if not (BASE/name).is_file() or digest(BASE/name)!=h]
    if not different:
     (BASE/(PREFIX+'remote_files_verified.json')).write_text(json.dumps(dict(verified_utc=datetime.now(timezone.utc).isoformat(),remote_stage=r['stage'],files=manifest),indent=2)+'\n');record.update(verified=True,files=len(manifest));save(record);return
    record['verification_mismatches']=different;save(record)
  time.sleep(120)
if __name__=='__main__':main()
