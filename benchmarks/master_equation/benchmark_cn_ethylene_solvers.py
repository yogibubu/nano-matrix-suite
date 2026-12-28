"""Matched molecular source-response/CSE timings; run on verified Mac Studio.

A prepared-component comparison, not a whole-program speed ranking. TUMME
retains its full CSE calculation; the shared source response solves only the
constrained zero-frequency equations. Their different work is documented.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import argparse,contextlib,io,json,os,resource,subprocess,sys,time,hashlib


def worker(root,path,owner):
 import numpy as np
 from threadpoolctl import threadpool_limits,threadpool_info
 sys.path.insert(0,str(root/'packages/matrix-kinetics/src'))
 sys.path.insert(0,str(root/'reference/TUMME2023/src'))
 from compare_mess_molecular_snapshot import read_snapshot,constrained_capture,snapshot_collision
 from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder
 from matrix_kinetics.master_equation.network import ChemicalMasterEquation
 from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K,C_CM_S
 if owner=='tumme':
  import me_lib
 h,ws,inner,outer,bim=read_snapshot(path);ta,ref,step,incm,herz,_,_=h
 T=HC_OVER_KB_CM_K*ta/incm;off=np.r_[0,np.cumsum([w['n'] for w in ws])];n=int(off[-1])
 blocks=[StateMeasure(str(w['index']+1),(ref-np.arange(w['n'])*step)/incm,np.full(w['n'],step/incm),np.log(w['rho']*step),'source zero',('RRHO','electronic')) for w in ws]
 def chemistry():
  builder=MasterEquationBuilder(blocks,T)
  for b in inner:
   idx=np.arange(len(b['nos']));builder.add_isomerization(str(b['a']+1),str(b['b']+1),idx,idx,b['nos']*incm/(2*np.pi*herz*C_CM_S))
  for b in outer:
   rate=np.zeros(ws[b['a']]['n']);k=len(b['nos']);rate[:k]=b['nos']/(2*np.pi*ws[b['a']]['rho'][:k]*herz)
   builder.add_sink(str(b['a']+1),('REACS','AN')[b['b']],rate)
  return builder.build()
 bath=snapshot_collision(ws,off,herz,n);chemical=chemistry()
 expected=chemical.generator+bath if owner=='tumme' else None
 q=np.concatenate([w['boltz']*step for w in ws])
 if owner=='tumme':
  rxn=[[None for _ in range(4)] for _ in range(4)]
  for i in range(2):
   a,b=off[i:i+2]
   for j,name in enumerate(('REACS','AN')):
    loss=chemical.sink_rates[name][a:b]
    if np.any(loss):
     rxn[i][j+2]=NS(kE=loss)
     rxn[j+2][i]=NS(dk=loss*q[a:b]/bim[j])
   j=1-i;ab,bb=off[j:j+2];count=min(b-a,bb-ab)
   rates=np.array([chemical.generator[ab+k,a+k] for k in range(count)])
   if count<b-a:rates=np.r_[rates,np.zeros(b-a-count)]
   rxn[i][j]=NS(kE=rates)
  wells=[]
  for i,w in enumerate(ws):
   a,b=off[i:i+2];frequency=w['frequency']/herz
   wells.append(NS(size=w['n'],collid=NS(Z=frequency),kernel=np.eye(w['n'])+bath[a:b,a:b].toarray()/frequency,sqrt_bolztmann=np.sqrt(q[a:b]),Q_real=w['real_weight'],Q_static=q[a:b].sum()))
  gvr=NS(well_stack=wells,bim_stack=[NS(Q_real=bim[j]) for j in range(2)],rxn_map=rxn,cycle_param=NS(T=T,p=1.,ener_step=step/incm,ener_ref=ref/incm),precision='double',printkernelname=None,merge_threshold=1.)
 def error(x):raise RuntimeError(x)
 samples=[];assemblies=[];solutions=[];result=None;matrix_difference=None
 baseline=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 with threadpool_limits(limits=1):
  for repeat in range(6):
   start=time.perf_counter()
   if owner=='ours':
    c=chemistry();eq=ChemicalMasterEquation(tuple(blocks),c.generator+bath,c.sink_rates,T)
    ready=time.perf_counter();capture,K=constrained_capture(eq,c,ws,off,step,bim)
    done=time.perf_counter();result=capture['REACS']
    owned_bytes=sum(x.nbytes for x in (eq.generator.data,eq.generator.indices,eq.generator.indptr))+K.factor_storage_bytes
    del K,eq,c
   else:
    ready=start;reference=me_lib.MasterEquation()
    with contextlib.redirect_stdout(io.StringIO()):reference.solveRateConstant(gvr,NS(error=error))
    done=time.perf_counter()
    result={'loss_cm3_s':float(reference.K[2,2]),'stabilization_cm3_s':reference.K[2,:2].tolist(),'prompt_product_cm3_s':{'AN':float(reference.K[2,3])},'chemical_eigenvalues_s-1':reference.L[:2].tolist()}
    if repeat==0:
     matrix_difference=float(np.max(abs(reference.W+expected.toarray())))/max(-expected.diagonal())
     if matrix_difference>1e-12:raise AssertionError('TUMME receives a different generator')
    owned_bytes=sum(value.nbytes for value in vars(reference).values() if isinstance(value,np.ndarray))
   if repeat:
    samples.append(done-start);assemblies.append(ready-start);solutions.append(done-ready)
 pools=threadpool_info();peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 return {'owner':owner,'snapshot':path.name,'states':n,'samples_s':samples,'median_s':float(np.median(samples)),'assembly_median_s':float(np.median(assemblies)),'solution_median_s':float(np.median(solutions)),'peak_process_RSS_bytes':peak,'prepared_input_peak_RSS_bytes':baseline,'retained_operator_array_bytes':owned_bytes,'generator_relative_difference':matrix_difference,'rates':result,'libraries':pools}


def main():
 if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise SystemExit('verified Mac Studio required')
 root=Path(__file__).resolve().parents[2];p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',choices=['ours','tumme']);p.add_argument('--snapshot',type=Path);p.add_argument('folder',type=Path,nargs='?');p.add_argument('--reuse-reference-report',type=Path);args=p.parse_args()
 if args.worker:
  print(json.dumps(worker(root,args.snapshot,args.worker)));return
 base=args.folder;output=base/'performance_compact';output.mkdir(exist_ok=True)
 baseline=json.loads(args.reuse_reference_report.read_text()) if args.reuse_reference_report else None
 snapshots=sorted([*base.glob('snapshot_*.dat'),*base.glob('*K/snapshot_*.dat')]);records=[]
 env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
 for path in snapshots:
  row={'snapshot':str(path.relative_to(base))}
  for owner in (('ours',) if baseline else ('ours','tumme')):
   cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',owner,'--snapshot',str(path)]
   proc=subprocess.run(cmd,env=env,text=True,capture_output=True,timeout=180)
   if proc.returncode:raise RuntimeError(proc.stderr)
   row[owner]=json.loads(proc.stdout.splitlines()[-1]);print(json.dumps({'done':row['snapshot'],'owner':owner,'median_s':row[owner]['median_s']}),flush=True)
  if baseline:row['tumme']=next(x for x in baseline['rows'] if x['snapshot']==row['snapshot'])['tumme']
  (output/(path.stem+'.json')).write_text(json.dumps(row,indent=2)+'\n');records.append(row)
 # Original MESS library method, with grid construction/export outside timing.
 executable=root/'qualification/mess_snapshot_adapter/mess_snapshot';mess=baseline['mess_repeats'] if baseline else []
 for folder in ([] if baseline else [base,base/'200K',base/'500K']):
  original=folder/('low300.inp' if folder==base else 'comparison.inp');text=original.read_text()
  for repeat in range(6):
   run=output/f'mess_{folder.name}_{repeat}';run.mkdir(exist_ok=True)
   for name in ('flux_lr.dat','flux_sr.dat'):(run/name).symlink_to((folder/name).resolve()) if not (run/name).exists() else None
   (run/'case.inp').write_text(text)
   env['MATRIX_MESS_NO_SNAPSHOT']='1'
   timing=run/'method_timing.dat'
   if timing.exists():timing.unlink()
   with (run/'console').open('w') as log:
    start=time.perf_counter();proc=subprocess.run(['/usr/bin/time','-l',str(executable),'case.inp'],cwd=run,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180);elapsed=time.perf_counter()-start
   if proc.returncode:raise RuntimeError((run/'console').read_text())
   if repeat:
    lines=[list(map(float,x.split())) for x in timing.read_text().splitlines()]
    import re
    rss=int(re.search(r'(\d+)\s+maximum resident set size',(run/'console').read_text())[1])
    mess.append({'source':folder.name,'repeat':repeat,'whole_process_s':elapsed,'peak_process_RSS_bytes':rss,'method_samples':lines})
 report={'rows':records,'mess_repeats':mess,'scope':__doc__,'reference_sources_sha256':{str(x.relative_to(root/'reference')):hashlib.sha256(x.read_bytes()).hexdigest() for x in (root/'reference/TUMME2023/src').glob('*.py')},'threads':1,'warmup_discarded':1,'measured_repeats':5,'reference_reused_from':str(args.reuse_reference_report) if baseline else None}
 (output/'performance.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
