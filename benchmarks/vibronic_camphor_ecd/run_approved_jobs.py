"""Run the three explicitly authorized camphor ECD jobs, preserving results."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import argparse,fcntl,json,os,socket
import numpy as np
from matrix_core import CalculationResources,CalculationLaunchAuthorization,build_calculation_launch_plan
from matrix_gaussian.jobs import run_gaussian_job,formchk_checkpoint
from matrix_gaussian.fchk import _read_fchk_blocks


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    lock=(root/'launcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    proposal=json.loads((root/'proposal.json').read_text())
    if proposal['status']!='approved' or proposal['finite_electronic_budget']!=3:raise RuntimeError('Approved three-job budget required')
    gdv=Path('/home/enzo/gaussian_versions/gdv.j32/gdv');paths=':'.join(str(gdv/v) for v in ('bsd','local','extras','.'));resources=CalculationResources(1,32,128)
    def run(name):
        folder=root/name;folder.mkdir(exist_ok=True);target=folder/(name+'.gjf');source=root/'inputs'/(name+'.gjf')
        if not target.exists():target.write_bytes(source.read_bytes())
        text=target.read_text();route=next(line for line in text.splitlines() if line.startswith('#'))
        if route!=proposal['routes'][name]:raise RuntimeError('Route differs from approved text')
        log=target.with_suffix('.log');content=log.read_text(errors='replace') if log.exists() else ''
        if content.rfind('Normal termination of Gaussian')>content.rfind('Error termination'):
            print('Preserving completed job',name,flush=True);return True
        launch=build_calculation_launch_plan(backend='Gaussian',input_path=target,command=[str(gdv/'gdv'),str(target)],resources=resources,workdir=folder)
        auth=CalculationLaunchAuthorization(launch.sha256,proposal['authorization'],proposal['approved_at_utc'])
        (folder/'launch-plan.json').write_text(json.dumps(launch.to_dict(),indent=2)+'\n');(folder/'launch-authorization.json').write_text(json.dumps(auth.to_dict(),indent=2)+'\n')
        record=dict(status='running',host=socket.getfqdn(),started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),input_file=str(target));(folder/'execution.json').write_text(json.dumps(record,indent=2)+'\n')
        scratch=folder/'scratch';scratch.mkdir(exist_ok=True)
        env=dict(GAUSS_EXEDIR=paths,GAUSS_SCRDIR=str(scratch),GDVBASIS=str(gdv/'basis'),LD_LIBRARY_PATH=paths+':'+os.environ.get('LD_LIBRARY_PATH',''),PATH=paths+':'+os.environ['PATH'])
        try:
            result=run_gaussian_job(folder,input_path=target,executable=str(gdv/'gdv'),resources=resources,launch_authorization=auth,env=env)
            content=log.read_text(errors='replace') if log.exists() else '';success=result.exit_code==0 and content.rfind('Normal termination of Gaussian')>content.rfind('Error termination')
            if success:formchk_checkpoint(folder/(name+'.chk'),executable=str(gdv/'formchk'))
            record.update(status='completed' if success else 'failed',exit_code=result.exit_code)
        except Exception as error:
            success=False;record.update(status='failed',error=repr(error))
        record['finished_utc']=datetime.now(timezone.utc).isoformat();(folder/'execution.json').write_text(json.dumps(record,indent=2)+'\n');print(name,record['status'],flush=True);return success
    with ThreadPoolExecutor(max_workers=2) as pool:
        ground=pool.submit(run,'S0_opt_freq');excited=pool.submit(run,'S1_opt_freq')
        if ground.result():
            checkpoint=root/'S0_opt_freq/S0_opt_freq.fchk'
            if not checkpoint.exists():formchk_checkpoint(checkpoint.with_suffix('.chk'),executable=str(gdv/'formchk'))
            blocks=_read_fchk_blocks(checkpoint);xyz=np.asarray(blocks['Current cartesian coordinates']).reshape(-1,3)*.529177210903
            symbols=[line.split()[0] for line in (root/'inputs/camphor_SS.xyz').read_text().splitlines()[2:]]
            coords='\n'.join(f'{s} {x:.12f} {y:.12f} {z:.12f}' for s,(x,y,z) in zip(symbols,xyz))
            name='S1_properties_at_S0';route=proposal['routes'][name]
            source=root/'inputs'/(name+'.gjf');source.write_text(f'%Mem=128GB\n%NProcShared=32\n%Chk={name}.chk\n{route}\n\nCamphor ECD properties at converged S0\n\n0 1\n{coords}\n\n')
            pool.submit(run,name).result()
        excited.result()

if __name__=='__main__':main()
