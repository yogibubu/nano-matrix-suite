"""Copy an active remote acquisition to its local archive; file I/O only."""
from pathlib import Path
import argparse,subprocess,json,time,os
ROOT=Path(__file__).resolve().parent
REMOTE='oracle:/home/enzo/JPCL_interMol/Ia_coupled_H_oop_20261025/'
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--remote',default=REMOTE)
 parser.add_argument('--destination',type=Path,default=ROOT/'oracle_copy')
 parser.add_argument('--status-path',action='append',default=None)
 parser.add_argument('--completion-log',action='append',default=[])
 parser.add_argument('--terminal-stage',action='append',default=[],help='Additional explicit terminal numerical-job stages')
 parser.add_argument('--backup-status',type=Path,default=ROOT/'backup_status.json')
 args=parser.parse_args()
 destination=args.destination;destination.mkdir(parents=True,exist_ok=True)
 status_paths=args.status_path or ['status.json']
 while True:
  p=subprocess.run(['rsync','-a','--partial','--timeout=60','--exclude=scratch/','--exclude=*.chk','--exclude=acquisition.lock','--exclude=reusable_sources_*.tar.gz',args.remote,str(destination)+'/'],capture_output=True,text=True)
  complete=False
  if p.returncode==0:
   states=[]
   for name in status_paths:
    path=destination/name
    stage=json.loads(path.read_text()).get('stage','') if path.exists() else ''
    states.append(stage.startswith('source_acquisition_') or stage in ('acquisition_complete','acquisition_failed') or stage in args.terminal_stage)
   for name in args.completion_log:
    path=destination/name
    if not path.exists():states.append(False);continue
    with path.open('rb') as stream:
     stream.seek(max(0,path.stat().st_size-16000));tail=stream.read().decode(errors='replace')
    states.append(any(marker in tail for marker in ['Normal termination of Gaussian','Error termination','Program received signal SIGSEGV']))
   complete=all(states)
  args.backup_status.parent.mkdir(parents=True,exist_ok=True)
  args.backup_status.write_text(json.dumps(dict(pid=os.getpid(),last_sync_unix=time.time(),remote=args.remote,destination=str(destination),rsync_exit_code=p.returncode,all_jobs_terminal=complete,error=p.stderr[-1000:] if p.returncode else ''),indent=2)+'\n')
  if complete:break
  time.sleep(45)
if __name__=='__main__':main()
