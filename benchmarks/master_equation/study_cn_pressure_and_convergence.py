"""Finite fixed-input pressure and physical sensitivity study on Mac Studio."""
from pathlib import Path
import json,subprocess,os,re,sys,time,hashlib


def main():
 if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise SystemExit('verified Mac Studio required')
 root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'packages/matrix-kinetics/src'))
 import numpy as np
 from threadpoolctl import threadpool_limits
 from matrix_kinetics.master_equation.pressure_scan import PreparedPressureScan
 from matrix_kinetics.master_equation.source_response import ConstrainedSourceSolver
 from matrix_kinetics.master_equation.network import ChemicalMasterEquation
 from compare_mess_molecular_snapshot import prepare_snapshot_problem
 base=root/'qualification/cn_ethylene_source_20261107';out=base/'physical_study';out.mkdir(exist_ok=True)
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--reuse-pressure-scan',action='store_true');args=parser.parse_args()
 scan_rows=json.loads((out/'pressure_scan.json').read_text()) if args.reuse_pressure_scan else []
 with threadpool_limits(limits=1):
  for T in (() if args.reuse_pressure_scan else (200,300,500)):
   parent=base if T==300 else base/f'{T}K'
   path=parent/f'snapshot_{T}K_0.001atm.dat'
   chemical,bath,sources=prepare_snapshot_problem(path);unit=bath/.001
   start=time.perf_counter();prepared=PreparedPressureScan(chemical,unit);setup=time.perf_counter()-start
   pressures=np.geomspace(.001,1.,9);times={k:[] for k in ('fresh','prepared','ordering')};errors=[]
   for repeat in range(6):
    results={}
    for mode in times:
     start=time.perf_counter()
     for P in pressures:
      if mode=='fresh':
       eq=ChemicalMasterEquation(chemical.blocks,chemical.generator+unit*P,chemical.sink_rates,chemical.temperature_K)
       solver=ConstrainedSourceSolver(eq)
      else:solver=prepared.solver(P,reuse_ordering=mode=='ordering')
      result=solver.solve(sources);results[(mode,float(P))]=np.r_[result.well_fluxes[:,0],result.sink_fluxes['AN'][0]]
     if repeat:times[mode].append(time.perf_counter()-start)
    for P in pressures:
     reference=results[('fresh',float(P))]
     for mode in ('prepared','ordering'):
      errors.append(float(np.max(abs(results[(mode,float(P))]-reference))/sources[:,0].sum()))
   scan_rows.append({'T':T,'states':chemical.size,'pressures_atm':pressures.tolist(),'preparation_s':setup,'medians_s':{n:float(np.median(t)) for n,t in times.items()},'samples_s':times,'relative_observable_difference_scaled_to_capture':max(errors),'ordering_hits':prepared.ordering_cache.hits,'ordering_misses':prepared.ordering_cache.misses})
   print(json.dumps(scan_rows[-1]),flush=True)
   del prepared,chemical,bath,unit,sources,solver,result,eq
 (out/'pressure_scan.json').write_text(json.dumps(scan_rows,indent=2)+'\n')
 # Finite plan: four step levels at 300 K; independently increase the energy
 # ceiling at fixed h=0.05. Collision sensitivity is not a convergence test.
 specs=[(300,f'h{h:g}',h,30,260) for h in (.1,.05,.025)]
 specs += [(T,f'ceiling{upper}',.05,upper,260) for T in (300,500) for upper in (40,50)]
 specs += [(500,'h0.05',.05,30,260)]
 specs += [(300,f'alpha{alpha}',.05,50,alpha) for alpha in (208,312)]
 results=[];environment=os.environ.copy();environment.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MATRIX_MESS_EXPORT_ONLY='1')
 executable=root/'qualification/mess_snapshot_adapter/mess_snapshot';source=(base/'low300.inp').read_text()
 for T,name,h,upper,alpha in specs:
  folder=out/f'{T}K_{name}';folder.mkdir(exist_ok=True)
  for f in ('flux_lr.dat','flux_sr.dat'):
   if not (folder/f).exists():(folder/f).symlink_to((base/f).resolve())
  text=source.replace('WithCRM\n','')
  text=re.sub(r'TemperatureList\[K\].*',f'TemperatureList[K] {T}',text)
  text=re.sub(r'(?m)^EnergyStepOverTemperature\s+\S+',f'EnergyStepOverTemperature {h}',text)
  text=re.sub(r'(?m)^ExcessEnergyOverTemperature\s+\S+',f'ExcessEnergyOverTemperature {upper}',text)
  text=re.sub(r'Factor\[1/cm\]\s+260',f'Factor[1/cm] {alpha}',text)
  previous=(folder/'case.inp').read_text() if (folder/'case.inp').exists() else None
  (folder/'case.inp').write_text(text)
  qualified=folder/'response.json'
  if qualified.exists():results.extend(json.loads(qualified.read_text()));continue
  existing=list(folder.glob('snapshot_*.dat'))
  if previous!=text or len(existing)!=2 or any(p.stat().st_size==0 for p in existing):
   with (folder/'console').open('w') as log:
    subprocess.run([str(executable),'case.inp'],cwd=folder,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
  local=[]
  with threadpool_limits(limits=1):
   for path in sorted(folder.glob('snapshot_*.dat')):
    chemical,bath,sources=prepare_snapshot_problem(path)
    eq=ChemicalMasterEquation(chemical.blocks,chemical.generator+bath,chemical.sink_rates,chemical.temperature_K)
    sol=ConstrainedSourceSolver(eq).solve(sources[:,:1])
    P=float(re.search(r'K_(\S+)atm',path.name)[1]);r={'observable':'forward CN + ethylene source response','T':T,'P':P,'step_over_temperature':h,'ceiling_over_temperature':upper,'alpha_cm':alpha,'states':eq.size,'source_total':float(sol.source_totals[0]),'coefficients':[*sol.well_fluxes[:,0].tolist(),float(sol.sink_fluxes['AN'][0])],'residual':float(sol.relative_residuals[0]),'input_sha256':hashlib.sha256(text.encode()).hexdigest()}
    local.append(r);print(json.dumps(r),flush=True)
    del sol,eq,chemical,bath,sources
  qualified.write_text(json.dumps(local,indent=2)+'\n');results.extend(local)
 (out/'physical_results.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
