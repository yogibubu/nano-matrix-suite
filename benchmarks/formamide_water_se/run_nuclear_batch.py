"""Run a bounded batch of already authorized remote nuclear calculations."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote nuclear work only')
    parser=argparse.ArgumentParser();parser.add_argument('request',type=Path);args=parser.parse_args();path=args.request.resolve();request=json.loads(path.read_text());root=path.parent;pending=list(request['cases']);running=[];finished=[]
    maximum=int(request['max_parallel'])
    if not 1<=maximum<=16:raise ValueError('Explicit bounded parallel job count required')
    def save():
        target=path.with_suffix('.status.json');temp=target.with_suffix('.tmp');temp.write_text(json.dumps(dict(pending=[c['label'] for c in pending],running=[dict(label=c['label'],pid=p.pid) for c,p in running],finished=finished,new_QM=0),indent=2)+'\n');temp.replace(target)
    while pending or running:
        while pending and len(running)<maximum:
            case=pending.pop(0);env=os.environ.copy();env.update(request['environment']);env.update(case['environment'])
            checkpoint=case.get('completed_artifact')
            if checkpoint:
                artifact=root/checkpoint['path'];expected=checkpoint['sha256']
                if len(expected)!=64 or hashlib.sha256(artifact.read_bytes()).hexdigest()!=expected:raise ValueError('Completed artifact changed: '+case['label'])
                finished.append(dict(label=case['label'],exit_code=0,resumed_completed_artifact=str(artifact),sha256=expected));save();continue
            with (root/(case['label']+'.log')).open('w') as stream:process=subprocess.Popen([request['python'],str(root/request['driver'])],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            running.append((case,process));save()
        for case,process in list(running):
            code=process.poll()
            if code is not None:
                running.remove((case,process));finished.append(dict(label=case['label'],exit_code=code));save()
        if running:time.sleep(1)
    if any(c['exit_code']!=0 for c in finished):raise RuntimeError('A nuclear batch member failed; inspect its saved log')


if __name__=='__main__':main()
