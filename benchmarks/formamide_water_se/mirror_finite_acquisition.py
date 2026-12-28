"""Back up completed finite-acquisition sources; performs file transfer only."""
from pathlib import Path
import argparse, hashlib, json, shlex, subprocess, time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',required=True)
    parser.add_argument('--remote-root',required=True)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--interval',type=float,default=60.)
    parser.add_argument('--maximum-hours',type=float,default=24.)
    args=parser.parse_args();dest=args.destination.resolve();dest.mkdir(parents=True,exist_ok=True)
    completed=set();started=time.monotonic()
    while time.monotonic()-started<args.maximum_hours*3600:
        try:
            raw=subprocess.check_output(['ssh',args.host,'cat -- '+shlex.quote(args.remote_root+'/status.json')],stderr=subprocess.PIPE,timeout=60)
            status=json.loads(raw);(dest/'remote_status.json').write_bytes(raw)
            for name in ('acquisition_plan.json','plan_sha256.txt','acquisition_request.json','point_results.json','preflight.json','acquisition.log'):
                subprocess.run(['rsync','-a',args.host+':'+args.remote_root+'/'+name,str(dest)+'/'],check=False,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=120)
            for label in status['completed_ids']:
                if label in completed:continue
                if not label.replace('_','').replace('-','').isalnum():raise ValueError('Invalid source ID')
                local=dest/'points'/label;local.mkdir(parents=True,exist_ok=True)
                subprocess.run(['rsync','-a','--exclude=scratch/',args.host+':'+args.remote_root+'/points/'+label+'/',str(local)+'/'],check=True,timeout=900)
                result=json.loads((local/'result.json').read_text())
                for name,digest in result['sha256'].items():
                    if hashlib.sha256((local/name).read_bytes()).hexdigest()!=digest:raise ValueError('Backup checksum mismatch: '+label+'/'+name)
                completed.add(label);print('backed_up',label,flush=True)
            state=dict(remote_stage=status['stage'],backed_up_ids=sorted(completed),
                remote_completed_ids=status['completed_ids'],updated_unix=time.time(),host=args.host,
                operation='File transfer and SHA256 verification only; no local numerical calculation')
            (dest/'backup_status.json').write_text(json.dumps(state,indent=2)+'\n')
            if status['stage'] in ('acquisition_complete','acquisition_failed') and completed==set(status['completed_ids']):
                print('backup_finished',status['stage'],flush=True);return
        except Exception as exc:
            print('backup_retry',str(exc),flush=True)
        time.sleep(args.interval)
    raise RuntimeError('Backup monitor time limit; acquired remote files preserved')


if __name__=='__main__':main()
