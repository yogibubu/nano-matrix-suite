"""Execute only the explicitly authorized finite torsional input manifest."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import argparse,hashlib,json,os,shutil,socket
from matrix_core import CalculationResources,CalculationLaunchAuthorization,build_calculation_launch_plan
from matrix_gaussian.jobs import run_gaussian_job,formchk_checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('proposal',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    approved=json.loads((a.proposal/'approval.json').read_text())
    plan=json.loads((a.proposal/'proposal.json').read_text())
    if approved['status']!='approved' or hashlib.sha256((a.proposal/'proposal.json').read_bytes()).hexdigest()!=approved['proposal_sha256']:raise ValueError('Approved exact proposal required')
    if (not isinstance(plan['new_electronic_job_budget'],int)
            or plan['new_electronic_job_budget']<1
            or len(plan['files'])!=plan['new_electronic_job_budget']):
        raise ValueError('Exact finite approved budget required')
    gdv=Path('/home/enzo/gaussian_versions/gdv.j32/gdv');paths=':'.join(str(gdv/v) for v in ['bsd','local','extras','.'])
    resources=CalculationResources(1,32,128)
    def run(item):
        source=a.proposal/item['file'];name=source.stem;folder=a.output/name;folder.mkdir(parents=True,exist_ok=True)
        record=folder/'execution.json'
        if record.exists():
            previous=json.loads(record.read_text())
            if previous['status']=='completed':print('Preserving',name,flush=True);return
            raise RuntimeError('Existing unfinished job requires explicit inspection: '+name)
        if hashlib.sha256(source.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Input changed')
        text=source.read_text();route=next(x for x in text.splitlines() if x.startswith('#'))
        if route!=item['route'] or '%mem=128GB' not in text or '%nprocshared=32' not in text:raise ValueError('Approved route/resources changed')
        target=folder/source.name;shutil.copyfile(source,target)
        launch=build_calculation_launch_plan(backend='Gaussian',input_path=target,command=[str(gdv/'gdv'),str(target)],resources=resources,workdir=folder)
        authorization=CalculationLaunchAuthorization(launch.sha256,approved['user_authorization'],datetime.now(timezone.utc).isoformat())
        (folder/'launch-plan.json').write_text(json.dumps(launch.to_dict(),indent=2)+'\n')
        (folder/'launch-authorization.json').write_text(json.dumps(authorization.to_dict(),indent=2)+'\n')
        scratch=folder/'scratch';scratch.mkdir(exist_ok=True)
        env=dict(GAUSS_EXEDIR=paths,GAUSS_SCRDIR=str(scratch),GDVBASIS=str(gdv/'basis'),LD_LIBRARY_PATH=paths+':'+os.environ.get('LD_LIBRARY_PATH',''),PATH=paths+':'+os.environ['PATH'])
        meta=dict(status='running',host=socket.getfqdn(),started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),route=route,threads=32,memory_gb=128,input_sha256=item['sha256'])
        record.write_text(json.dumps(meta,indent=2)+'\n')
        try:
            result=run_gaussian_job(folder,input_path=target,executable=str(gdv/'gdv'),resources=resources,launch_authorization=authorization,env=env)
            log=target.with_suffix('.log').read_text(errors='replace')
            success=result.exit_code==0 and log.rfind('Normal termination of Gaussian')>log.rfind('Error termination')
            meta.update(status='completed' if success else 'failed',exit_code=result.exit_code)
            if success:formchk_checkpoint(folder/(name+'.chk'),executable=str(gdv/'formchk'))
        except Exception as error:meta.update(status='failed',error=repr(error))
        meta['finished_utc']=datetime.now(timezone.utc).isoformat();record.write_text(json.dumps(meta,indent=2)+'\n')
        print(name,meta['status'],flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,plan['files']))


if __name__=='__main__':main()
