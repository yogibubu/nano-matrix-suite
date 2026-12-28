"""Run a fixed nuclear-only pipeline batch with a bounded worker count."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from datetime import datetime,timezone
import fcntl,json,os,subprocess,sys


def main():
    root=Path(os.environ['IA_CAMPAIGN_ROOT']);request=json.loads((root/'isotope_batch_config.json').read_text())
    if os.uname().nodename!=request['allowed_host']:raise RuntimeError('Wrong batch host')
    lock=(root/'isotope_batch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    results={}
    def one(label):
        config=json.loads((root/(label+'_config.json')).read_text())
        env=dict(os.environ,**config['environment']);env['IA_PIPELINE_LABEL']=label
        with (root/(label+'.log')).open('ab',buffering=0) as stream:
            code=subprocess.call([sys.executable,str(root/'run_measured_parent_pipeline.py')],cwd=root,
                env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
        return dict(exit_code=code,status=json.loads((root/(label+'_status.json')).read_text()))
    def save(stage):
        path=root/'isotope_batch_status.json';temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),
            configured=request['labels'],workers=request['workers'],results=results,new_QM=0),indent=2)+'\n');temp.replace(path)
    save('running')
    with ThreadPoolExecutor(max_workers=request['workers']) as pool:
        tasks={pool.submit(one,label):label for label in request['labels']}
        for task in as_completed(tasks):
            label=tasks[task]
            try:results[label]=task.result()
            except Exception as exc:results[label]=dict(exit_code=-1,error=str(exc))
            save('running');print(label,results[label]['exit_code'],flush=True)
    save('failed' if any(r['exit_code'] for r in results.values()) else 'complete')


if __name__=='__main__':main()
