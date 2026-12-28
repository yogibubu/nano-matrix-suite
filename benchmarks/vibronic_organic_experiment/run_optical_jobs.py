"""Launch the two explicitly authorized anthracene optical-property inputs."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import argparse,hashlib,json,os
from pathlib import Path
import shutil,socket
from matrix_core import CalculationResources,CalculationLaunchAuthorization,build_calculation_launch_plan
from matrix_gaussian.jobs import run_gaussian_job,formchk_checkpoint


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    authorization=json.loads((root/'approved-optical-inputs.json').read_text())
    if authorization['status']!='approved':raise ValueError('Explicit user authorization required')
    gdv=Path('/home/enzo/gaussian_versions/gdv.j32/gdv');paths=':'.join(str(gdv/v) for v in ['bsd','local','extras','.'])
    def run(state):
        name='anthracene_'+state+'_FCHT';folder=root/name;folder.mkdir(exist_ok=True);record=folder/'execution.json'
        if record.exists():print('Preserving existing execution',state,flush=True);return
        source=root/'optical-inputs'/(name+'.gjf')
        if hashlib.sha256(source.read_bytes()).hexdigest()!=authorization['files'][source.name]:raise ValueError('Approved input changed')
        target=folder/(name+'.gjf');shutil.copyfile(source,target)
        lines=target.read_text().splitlines();route=next(v for v in lines if v.startswith('#'))
        if route!='#p PBE1PBE/6-31G(d) TD=(Singlets,Root=1) Freq' or '%mem=128GB' not in lines or '%nprocshared=32' not in lines:raise ValueError('Approved route/resources required')
        resources=CalculationResources(1,32,128)
        plan=build_calculation_launch_plan(backend='Gaussian',input_path=target,command=[str(gdv/'gdv'),str(target)],resources=resources,workdir=folder)
        approval=CalculationLaunchAuthorization(plan.sha256,'User: Autorizzo entrambi i calcoli (1 November 2026)',datetime.now(timezone.utc).isoformat())
        (folder/'launch-plan.json').write_text(json.dumps(plan.to_dict(),indent=2)+'\n');(folder/'launch-authorization.json').write_text(json.dumps(approval.to_dict(),indent=2)+'\n')
        scratch=folder/'scratch';scratch.mkdir(exist_ok=True)
        env=dict(GAUSS_EXEDIR=paths,GAUSS_SCRDIR=str(scratch),GDVBASIS=str(gdv/'basis'),LD_LIBRARY_PATH=paths+':'+os.environ.get('LD_LIBRARY_PATH',''),PATH=paths+':'+os.environ['PATH'])
        meta=dict(status='running',host=socket.getfqdn(),started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),memory_gb=128,threads=32,route=route)
        record.write_text(json.dumps(meta,indent=2)+'\n')
        try:
            result=run_gaussian_job(folder,input_path=target,executable=str(gdv/'gdv'),resources=resources,launch_authorization=approval,env=env)
            text=target.with_suffix('.log').read_text(errors='replace')
            success=result.exit_code==0 and text.rfind('Normal termination of Gaussian')>text.rfind('Error termination')
            meta.update(status='completed' if success else 'failed',exit_code=result.exit_code)
            if success:formchk_checkpoint(folder/(name+'.chk'),executable=str(gdv/'formchk'))
        except Exception as error:meta.update(status='failed',error=repr(error))
        meta['finished_utc']=datetime.now(timezone.utc).isoformat();record.write_text(json.dumps(meta,indent=2)+'\n');print(state,meta['status'],flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,['S0','S1']))


if __name__=='__main__':main()
