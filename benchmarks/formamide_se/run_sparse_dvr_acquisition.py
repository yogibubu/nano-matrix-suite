"""Remote-only, fixed-budget E/G/H/dipole acquisition for a frozen DVR plan.

No electronic geometry optimization, adaptive samples, or isotope jobs.
Existing completed points are qualified and reused; incomplete jobs fail closed.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import fcntl,hashlib,json,os,subprocess,traceback
import numpy as np
from matrix_gaussian import read_gaussian_fchk,lower_to_symmetric

ROOT=Path(os.environ['FAM_CAMPAIGN_ROOT']).resolve()
BASE=ROOT/'DVR_three_H'
REQ=json.loads((BASE/'acquisition_request.json').read_text())
BOHR=.529177210903

def save(path,value):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
def now():return datetime.now(timezone.utc).isoformat()
def payload(source,target):
 f=read_gaussian_fchk(source)
 if list(f.atomic_numbers)!=[6,8,7,1,1,1]:raise RuntimeError('Unexpected atom identity/order')
 m=f.masses_amu;x=f.cartesian_coordinates_bohr*BOHR
 a=x-np.average(x,axis=0,weights=m);b=target-np.average(target,axis=0,weights=m)
 u,_,v=np.linalg.svd((a*m[:,None]).T@b);R=u@np.diag([1,1,np.linalg.det(u@v)])@v
 error=float(np.max(abs(a@R-b)))
 if error>2e-7:raise RuntimeError('Electronic backend changed the frozen geometry')
 T=np.kron(np.eye(len(m)),R.T)
 data=dict(energy_hartree=np.asarray(f.total_energy_hartree),gradient_hartree_per_bohr=T@f.cartesian_gradient_hartree_per_bohr.reshape(-1),hessian_hartree_per_bohr2=T@lower_to_symmetric(f.cartesian_hessian_lower)@T.T,dipole_au=np.asarray(f.dipole_moment_au)@R,dipole_jacobian_au_per_bohr=R.T@np.asarray(f.dipole_derivatives_au_per_bohr).reshape(18,3).T@T.T,source_to_chart_rotation=R,alignment_max_error_A=np.asarray(error))
 if any(not np.all(np.isfinite(a)) for a in data.values()):raise RuntimeError('Nonfinite source data')
 return data

def point(p):
 folder=BASE/'points'/p['id'];folder.mkdir(parents=True,exist_ok=True)
 x=np.array(p['geometry_A']);gdv=Path(REQ['gdv_directory']);cores=str(REQ['cores_per_job'])
 env=dict(os.environ,GAUSS_EXEDIR=f'{gdv}/bsd:{gdv}',GDVBASIS=str(gdv/'basis'),GAUSS_SCRDIR=str(folder/'scratch'),GAUSS_PDEF=cores,OMP_NUM_THREADS=cores)
 env['PATH']=f'{gdv}:{gdv}/bsd:'+env.get('PATH','')
 (folder/'scratch').mkdir(exist_ok=True);log=folder/'output.log'
 if log.exists() and 'Normal termination of Gaussian' not in log.read_text(errors='replace')[-5000:]:
  raise RuntimeError('Existing incomplete output; refusing electronic resubmission')
 if not log.exists():
  xyz='\n'.join(a+' '+' '.join(f'{v:.14f}' for v in row) for a,row in zip(['C','O','N','H','H','H'],x))
  text=f"%chk=state.chk\n%mem={REQ['memory_GB_per_job']}GB\n%nprocshared={cores}\n#p {REQ['method_route']}\n\nNative ESALC-I three-H DVR point {p['id']}\n\n0 1\n{xyz}\n\n@{ROOT/'jun-cc-pVTZ.gbs'}\n\n"
  (folder/'input.gjf').write_text(text)
  with (folder/'launch.log').open('w') as out:
   proc=subprocess.Popen([str(gdv/'bsd/gdvtest'),'-p',cores,'input.gjf','output.log'],cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
   save(folder/'process.json',dict(pid=proc.pid,started_utc=now(),host=os.uname().nodename));code=proc.wait()
  if code or 'Normal termination of Gaussian' not in log.read_text(errors='replace')[-5000:]:raise RuntimeError(f'Gaussian failed, exit={code}')
 source=folder/'state.fchk'
 if not source.exists():
  with (folder/'formchk.log').open('w') as out:subprocess.run([str(gdv/'formchk'),'state.chk','state.fchk'],cwd=folder,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
 data=payload(source,x)
 np.savez_compressed(folder/'source_payload.npz',q=p['q'],geometry_A=x,**data)
 record=dict(stage='complete',q=p['q'],role=p['role'],energy_hartree=float(data['energy_hartree']),updated_utc=now(),host=os.uname().nodename)
 save(folder/'result.json',record)
 return record

def main():
 if 'oracle' not in os.uname().nodename:raise RuntimeError('Electronic jobs are authorized only on Oracle')
 lock=(BASE/'acquisition.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 raw=(BASE/'preflight.json').read_bytes()
 if hashlib.sha256(raw).hexdigest()!=REQ['approved_plan_sha256']:raise RuntimeError('Approved plan digest changed')
 plan=json.loads(raw)
 if REQ['authorization']!='explicit_user_approval_32_points':raise RuntimeError('Missing authorization')
 if len(plan['points'])!=32 or plan['proposed_new_QM_budget']!=32 or plan['invalid_geometry_points']:raise RuntimeError('Invalid finite acquisition plan')
 if REQ['method_route']!=plan['proposed_method']:raise RuntimeError('Electronic method differs from approved plan')
 records={};errors=[]
 def status(stage,**extra):save(BASE/'status.json',dict(stage=stage,updated_utc=now(),host=os.uname().nodename,pid=os.getpid(),budget=32,workers=REQ['workers'],cores_per_job=REQ['cores_per_job'],completed=sum(r['stage']=='complete' for r in records.values()),failed=len(errors),**extra))
 status('acquiring')
 with ThreadPoolExecutor(max_workers=REQ['workers']) as pool:
  tasks={pool.submit(point,p):p for p in plan['points']}
  for future in as_completed(tasks):
   p=tasks[future]
   try:record=future.result()
   except Exception as e:
    record=dict(stage='failed',error=str(e),traceback=traceback.format_exc(),q=p['q']);errors.append(p['id'])
   records[p['id']]=record;save(BASE/'point_results.json',records);status('acquiring',latest=p['id'])
   print(now(),p['id'],record['stage'],flush=True)
 status('failed' if errors else 'source_acquisition_complete',failed_ids=errors)
 if errors:raise RuntimeError('One or more frozen source points failed; no new points were added')
if __name__=='__main__':main()
