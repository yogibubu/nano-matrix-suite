"""One unconstrained remote Gaussian optimization and harmonic classification."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,subprocess,traceback,re,math
ROOT=Path(os.environ.get("FAM_OPT_JOB_DIR",Path(__file__).resolve().parent))
REQ=json.loads((ROOT/'request.json').read_text())
def save(name,value):
 p=ROOT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def status(stage,**values):save('status.json',dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**values))
def subtract(a,b):return [x-y for x,y in zip(a,b)]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def norm(a):return math.sqrt(dot(a,a))
def planarity(x):
 n=cross(subtract(x[1],x[0]),subtract(x[2],x[0]));n=[v/norm(n) for v in n]
 h={f'H{i+1}':dot(subtract(x[i],x[0]),n) for i in (3,4,5)}
 return dict(hydrogen_signed_heights_from_CON_plane_A=h,maximum_absolute_height_A=max(abs(v) for v in h.values()))
def read_coords(p):
 lines=p.read_text().splitlines()
 for i,line in enumerate(lines):
  if line.startswith('Current cartesian coordinates'):
   count=int(line.split('N=')[1]);vals=[];j=i+1
   while len(vals)<count:vals.extend(float(v.replace('D','E')) for v in lines[j].split());j+=1
   return [[v*.529177210903 for v in vals[k:k+3]] for k in range(0,count,3)]
 raise RuntimeError('Final Cartesian coordinates absent from fchk')
def main():
 if REQ['host_required'] not in os.uname().nodename:raise RuntimeError('QM optimization is authorized only on Oracle')
 gdv=Path(REQ['gdv_directory']);scratch=ROOT/'scratch';scratch.mkdir(exist_ok=True)
 env=dict(os.environ,GAUSS_EXEDIR=f'{gdv}/bsd:{gdv}',GDVBASIS=str(gdv/'basis'),GAUSS_SCRDIR=str(scratch),GAUSS_PDEF=str(REQ['processors']),OMP_NUM_THREADS=str(REQ['processors']));env['PATH']=f'{gdv}:{gdv}/bsd:'+env.get('PATH','')
 if (ROOT/'output.log').exists():raise RuntimeError('Refusing to overwrite an existing Gaussian output')
 status('optimization_and_harmonic_running',host=os.uname().nodename,method=REQ['method'],basis=REQ['basis'],pid=os.getpid(),initial_planarity=planarity(REQ['initial_A']))
 with (ROOT/'launch.log').open('w') as out:
  proc=subprocess.Popen([str(gdv/'bsd/gdvtest'),'-p',str(REQ['processors']),'input.gjf','output.log'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT);save('process.json',dict(pid=proc.pid,host=os.uname().nodename));code=proc.wait()
 log=(ROOT/'output.log').read_text(errors='replace')
 if code or 'Normal termination of Gaussian' not in log[-5000:] or 'Optimization completed' not in log:raise RuntimeError(f'Optimization/frequency job failed, exit={code}')
 with (ROOT/'formchk.log').open('w') as out:subprocess.run([str(gdv/'formchk'),'state.chk','state.fchk'],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
 x=read_coords(ROOT/'state.fchk');freq=[float(v.replace('D','E')) for line in log.splitlines() if 'Frequencies --' in line for v in line.split('--')[1].split()];energy=[float(v.replace('D','E')) for v in re.findall(r'SCF Done:\s+E\([^)]*\)\s*=\s*([-+\d.DE]+)',log)]
 if REQ['method'].upper() == 'MP2':
  energy=[float(v.replace('D','E')) for v in re.findall(r'E(?:U|R)?MP2\s*=\s*([-+\d.DE]+)',log)]
 if not energy:raise RuntimeError('Electronic energies absent for requested method')
 if len(freq)!=12:raise RuntimeError(f'Expected 12 vibrational frequencies, found {len(freq)}')
 (ROOT/'optimized.xyz').write_text(f"6\n{REQ['method']}/{REQ['basis']} unconstrained optimized formamide\n"+'\n'.join(f'{a} {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}' for a,p in zip(REQ['atoms'],x))+'\n')
 result=dict(method=REQ['method'],basis=REQ['basis'],host=os.uname().nodename,geometric_constraints=False,symmetry_constraints=False,initial_planarity=planarity(REQ['initial_A']),final_planarity=planarity(x),initial_A=REQ['initial_A'],optimized_A=x,harmonic_frequencies_cm=freq,imaginary_frequency_count=sum(v<0 for v in freq),minimum_harmonic_frequency_cm=min(freq),initial_electronic_energy_hartree=energy[0],final_electronic_energy_hartree=energy[-1],electronic_energy_lowering_cm=(energy[-1]-energy[0])*219474.6313632,optimization_steps=len(re.findall(r'Step number\s+\d+',log)),harmonic_minimum=all(v>0 for v in freq),anharmonic_jobs=0)
 save('result.json',result);status('complete',harmonic_minimum=result['harmonic_minimum'],maximum_absolute_height_A=result['final_planarity']['maximum_absolute_height_A'],minimum_frequency_cm=min(freq));print(json.dumps(result),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
