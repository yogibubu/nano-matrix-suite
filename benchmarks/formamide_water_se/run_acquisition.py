"""Acquire a frozen sparse E/G/H/property plan on an approved remote host."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import os,json,hashlib,subprocess,fcntl,traceback,time
import numpy as np
from matrix_gaussian import read_gaussian_fchk,lower_to_symmetric
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']).resolve()
def now():return datetime.now(timezone.utc).isoformat()
def save(path,value):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
def acquire(p,plan):
 folder=ROOT/'points'/p['id'];folder.mkdir(parents=True,exist_ok=True);x=np.asarray(p['geometry_A']);n=len(x);gdv=Path(plan['gdv_directory']);cores=str(plan['cores_per_job'])
 env=dict(os.environ,GAUSS_EXEDIR=f'{gdv}/bsd:{gdv}',GDVBASIS=str(gdv/'basis'),GAUSS_SCRDIR=str(folder/'scratch'),GAUSS_PDEF=cores,OMP_NUM_THREADS=cores)
 env['PATH']=f'{gdv}:{gdv}/bsd:'+env.get('PATH','');(folder/'scratch').mkdir(exist_ok=True)
 log=folder/'output.log';fchk=folder/'state.fchk'
 if log.exists() and 'Normal termination of Gaussian' not in log.read_text(errors='replace')[-6000:]:
  if not plan.get('wait_for_existing_running_jobs',False):raise RuntimeError('Incomplete existing electronic job; no implicit rerun')
  process=json.loads((folder/'process.json').read_text());existing_pid=int(process['pid'])
  while 'Normal termination of Gaussian' not in log.read_text(errors='replace')[-6000:]:
   if 'Error termination' in log.read_text(errors='replace')[-6000:]:raise RuntimeError('Existing electronic job failed; no implicit rerun')
   try:
    os.kill(existing_pid,0)
    if Path(f'/proc/{existing_pid}/cwd').resolve()!=folder.resolve():raise RuntimeError('Existing process identity changed')
   except ProcessLookupError:raise RuntimeError('Existing incomplete job is no longer running; no implicit rerun')
   time.sleep(10)

 if not log.exists():
  xyz='\n'.join(a+' '+' '.join(f'{v:.14f}' for v in row) for a,row in zip(plan['atoms'],x))
  text=f"%chk=state.chk\n%mem={plan['memory_GB_per_job']}GB\n%nprocshared={cores}\n#p {plan['method_route']}\n\nCoupled native LAM source {p['id']} {p['role']}\n\n0 1\n{xyz}\n\n@{ROOT/'jun-cc-pVTZ.gbs'}\n\n"
  (folder/'input.gjf').write_text(text)
  with (folder/'launch.log').open('w') as output:
   proc=subprocess.Popen([str(gdv/'bsd/gdvtest'),'-p',cores,'input.gjf','output.log'],cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
   save(folder/'process.json',dict(pid=proc.pid,started_utc=now(),host=os.uname().nodename));code=proc.wait()
  if code or 'Normal termination of Gaussian' not in log.read_text(errors='replace')[-6000:]:raise RuntimeError(f'Gaussian failed, exit {code}')
 if not fchk.exists():
  with (folder/'formchk.log').open('w') as output:subprocess.run([str(gdv/'formchk'),'state.chk','state.fchk'],cwd=folder,env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
 f=read_gaussian_fchk(fchk)
 if len(f.atomic_numbers)!=n or list(f.atomic_numbers)!=[6,8,7,1,1,1,1,8,1]:raise ValueError('Atomic identity/order differs from frozen source')
 y=f.cartesian_coordinates_bohr*.529177210903;m=f.masses_amu;a=y-np.average(y,axis=0,weights=m);b=x-np.average(x,axis=0,weights=m);u,_,v=np.linalg.svd((a*m[:,None]).T@b);R=u@np.diag([1,1,np.linalg.det(u@v)])@v;error=float(np.max(abs(a@R-b)))
 if error>2e-7:raise ValueError('Frozen source geometry changed')
 T=np.kron(np.eye(n),R.T)
 data=dict(q=np.array(p['q']),geometry_A=x,masses_amu=m,energy_hartree=np.asarray(f.total_energy_hartree),gradient_hartree_per_bohr=T@f.cartesian_gradient_hartree_per_bohr.reshape(-1),hessian_hartree_per_bohr2=T@lower_to_symmetric(f.cartesian_hessian_lower)@T.T,dipole_au=np.asarray(f.dipole_moment_au)@R,dipole_jacobian_au_per_bohr=R.T@np.asarray(f.dipole_derivatives_au_per_bohr).reshape(3*n,3).T@T.T,source_to_chart_rotation=R,alignment_max_error_A=np.asarray(error))
 if any(not np.all(np.isfinite(v)) for v in data.values()):raise ValueError('Nonfinite source property')
 np.savez_compressed(folder/'source_payload.npz',**data)
 result=dict(stage='complete',role=p['role'],q=p['q'],energy_hartree=float(data['energy_hartree']),alignment_max_error_A=error,fchk_sha256=hashlib.sha256(fchk.read_bytes()).hexdigest(),updated_utc=now())
 save(folder/'result.json',result);return result

def main():
 if os.uname().nodename not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):raise RuntimeError('Verified Oracle or Mac Studio host required')
 lock=(ROOT/'acquisition.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 raw=(ROOT/'acquisition_plan.json').read_bytes();plan=json.loads(raw);request=json.loads((ROOT/'request.json').read_text())
 if hashlib.sha256(raw).hexdigest()!=request['frozen_plan_sha256']:raise ValueError('Frozen plan changed')
 if plan['status']!='qualified' or plan['failures'] or len(plan['points'])!=plan['QM_budget']:raise ValueError('Unqualified source plan')
 records={};errors=[]
 def status(stage):save(ROOT/'status.json',dict(stage=stage,updated_utc=now(),host=os.uname().nodename,pid=os.getpid(),budget=plan['QM_budget'],workers=plan['workers'],cores_per_job=plan['cores_per_job'],completed=sum(v['stage']=='complete' for v in records.values()),failed=len(errors),failed_ids=errors))
 status('acquiring')
 with ThreadPoolExecutor(max_workers=plan['workers']) as pool:
  tasks={pool.submit(acquire,p,plan):p for p in plan['points']}
  for future in as_completed(tasks):
   p=tasks[future]
   try:record=future.result()
   except Exception as e:record=dict(stage='failed',error=str(e),traceback=traceback.format_exc());errors.append(p['id'])
   records[p['id']]=record;save(ROOT/'point_results.json',records);status('acquiring');print(now(),p['id'],record['stage'],flush=True)
 status('source_acquisition_failed' if errors else 'source_acquisition_complete')
 if errors:raise RuntimeError('Frozen source acquisition has failures; no extra points or reruns authorized')
if __name__=='__main__':main()
