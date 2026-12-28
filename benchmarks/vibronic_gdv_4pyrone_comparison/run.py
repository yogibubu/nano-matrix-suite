"""Execute the four approved same-checkpoint GDV/l718 molecular controls."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,hashlib,json,os,shutil,socket
from matrix_core import CalculationResources,CalculationLaunchAuthorization,build_calculation_launch_plan
from matrix_gaussian.jobs import run_gaussian_job


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('proposal',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    authorization=json.loads((a.proposal/'approval.json').read_text());raw=(a.proposal/'proposal.json').read_bytes();proposal=json.loads(raw)
    if authorization['status']!='approved' or authorization['proposal_sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError('Approved exact input plan required')
    gdv=Path('/home/enzo/gaussian_versions/gdv.j32/gdv');paths=':'.join(str(gdv/v) for v in ['bsd','local','extras','.'])
    resources=CalculationResources(1,1,128)
    for item in sorted(proposal['files'],key=lambda x:(x['method']!='TD',x['state'])):
        source=a.proposal/'inputs'/item['file'];folder=a.output/source.stem;folder.mkdir(parents=True,exist_ok=True)
        record=folder/'execution.json'
        if record.exists():
            existing=json.loads(record.read_text())
            if existing['status']=='completed':print('Preserving',source.stem,flush=True);continue
            raise RuntimeError('Inspect existing unfinished execution before retrying: '+source.stem)
        if hashlib.sha256(source.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Approved input changed')
        target=folder/source.name;shutil.copyfile(source,target)
        checkpoint_hashes={key:hashlib.sha256(Path(item[key]).read_bytes()).hexdigest() for key in ('initial_checkpoint','final_checkpoint')}
        plan=build_calculation_launch_plan(backend='Gaussian',input_path=target,command=[str(gdv/'gdv'),str(target)],resources=resources,workdir=folder)
        approval=CalculationLaunchAuthorization(plan.sha256,authorization['user_authorization'],datetime.now(timezone.utc).isoformat())
        (folder/'launch-plan.json').write_text(json.dumps(plan.to_dict(),indent=2)+'\n')
        (folder/'launch-authorization.json').write_text(json.dumps(approval.to_dict(),indent=2)+'\n')
        scratch=folder/'scratch';scratch.mkdir(exist_ok=True)
        env=dict(GAUSS_EXEDIR=paths,GAUSS_SCRDIR=str(scratch),GDVBASIS=str(gdv/'basis'),LD_LIBRARY_PATH=paths+':'+os.environ.get('LD_LIBRARY_PATH',''),PATH=paths+':'+os.environ['PATH'])
        meta=dict(status='running',host=socket.getfqdn(),started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),threads=1,memory_gb=128,checkpoint_sha256=checkpoint_hashes,input_sha256=item['sha256'],method=item['method'],state=item['state'])
        record.write_text(json.dumps(meta,indent=2)+'\n')
        try:
            result=run_gaussian_job(folder,input_path=target,executable=str(gdv/'gdv'),resources=resources,launch_authorization=approval,env=env)
            log=target.with_suffix('.log').read_text(errors='replace')
            success=result.exit_code==0 and log.rfind('Normal termination of Gaussian')>log.rfind('Error termination')
            meta.update(status='completed' if success else 'failed',exit_code=result.exit_code)
        except Exception as error:meta.update(status='failed',error=repr(error))
        meta['finished_utc']=datetime.now(timezone.utc).isoformat();record.write_text(json.dumps(meta,indent=2)+'\n')
        print(source.stem,meta['status'],flush=True)
        if meta['status']!='completed':raise RuntimeError('Inspect failed input; no automatic keyword changes')


if __name__=='__main__':main()
