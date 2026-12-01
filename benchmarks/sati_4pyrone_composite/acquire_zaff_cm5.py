#!/usr/bin/env python3
"""Acquire the KEYMAKER ZAFF PBE0/def2-SVP CM5/Mayer population baseline."""
from pathlib import Path
import sys,json,hashlib,socket,subprocess,os,argparse,resource
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
from matrix_core import resolve_keymaker_protocol
from matrix_core.architect_zaff_reference import load_architect_zaff_reference_protocol
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_chem.topology.elements import atomic_symbol
p=argparse.ArgumentParser();p.add_argument('--analyze',type=Path);a=p.parse_args()
BASE=ROOT/'native_zaff_4pyrone_20261023';OUT=BASE/'cm5-pbe0-def2svp';GDV=Path('/example/compute-workspace/gaussian_versions/gdv.j32/gdv')
if a.analyze:
 resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
 from matrix_apoc.service import analyze_source,save_apoc_analysis
 from matrix_apoc import evaluate_cm5_quality
 from threadpoolctl import threadpool_limits
 directory=a.analyze;request=json.loads((directory/'request.json').read_text());source=directory/'population.fchk'
 with threadpool_limits(limits=8):analysis=analyze_source(source,source_format='gaussian-fchk',grid_level=4)
 if np.max(abs(analysis.geometry.coordinates_angstrom-np.array(request['coordinates_angstrom'])))>1e-6:raise RuntimeError('population geometry differs from frozen reference')
 if analysis.geometry.multiplicity!=request['multiplicity']:raise RuntimeError('population multiplicity differs')
 quality=evaluate_cm5_quality(analysis.observables,np.asarray(request["atomic_numbers"]),multiplicity=request["multiplicity"])
 if not quality.passed:raise RuntimeError('APOC CM5 quality rejected: '+str(quality))
 save_apoc_analysis(directory/'apoc-analysis.json',analysis)
 protocol=resolve_keymaker_protocol('apoc-electronic-analysis.v1')
 result=dict(schema='matrix.architect.cm5_acquisition.v1',state=request['state'],population_method='PBE0/def2-SVP',protocol_id=protocol.protocol_id,protocol_sha256=protocol.sha256,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),raw_cm5_charges_e=analysis.observables.cm5_charges.tolist(),charge_sum_e=float(np.sum(analysis.observables.cm5_charges)),multiplicity=analysis.geometry.multiplicity,geometry_unchanged=True,quality_passed=True,execution_host=socket.gethostname(),memory_gib=128)
 (directory/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);sys.exit(0)
# Freeze the installed hierarchy's declared population level before acquisition.
hierarchy=load_architect_zaff_reference_protocol()
policy=hierarchy
if policy['population']['method']!='PBE0/def2-SVP':raise RuntimeError('population protocol changed')
OUT.mkdir(exist_ok=True)
paths={
 'S0':Path('/example/compute-workspace/matrix/jobs/20261022-061632-gdv32-4pyrone_S0_rDSD_D3_def2TZVP_opt_freq/4pyrone_S0_rDSD_D3_def2TZVP'),
 'T1':Path('/example/compute-workspace/matrix/jobs/20261022-071754-gdv32-4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq/4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq')}
def run(state):
 directory=OUT/state;directory.mkdir(exist_ok=True);source=paths[state].with_suffix('.fchk');old=paths[state].with_suffix('.chk');raw=read_gaussian_fchk(source);xyz=raw.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM
 request=dict(state=state,population_method='PBE0/def2-SVP',hierarchy=policy['protocol_id'],coordinates_angstrom=xyz.tolist(),atomic_numbers=raw.atomic_numbers.tolist(),charge=0,multiplicity=3 if state=='T1' else 1,geometry_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),memory_GB=128,threads=8)
 text=json.dumps(request,sort_keys=True,indent=2)+'\n';path=directory/'request.json'
 if path.exists() and path.read_text()!=text:raise RuntimeError('immutable population request differs')
 path.write_text(text)
 if (directory/'result.json').exists():return
 log=directory/'population.log'
 if not log.exists():
  route='#p '+('U' if state=='T1' else '')+'PBE1PBE/Def2SVP SP Guess=Read NoSymm Int=UltraFine SCF=(XQC,MaxCycle=512)'
  lines=[f'%oldchk={old}','%chk=population.chk','%mem=128GB','%nprocshared=8',route,'','KEYMAKER ZAFF population baseline: frozen revDSD geometry','',f'0 {request["multiplicity"]}']
  lines += [f'{atomic_symbol(int(z))} {r[0]:.15f} {r[1]:.15f} {r[2]:.15f}' for z,r in zip(raw.atomic_numbers,xyz)]
  (directory/'population.gjf').write_text('\n'.join(lines)+'\n\n');scratch=directory/'scratch';scratch.mkdir(exist_ok=True)
  with (directory/'launcher.log').open('wb') as stream:subprocess.run([str(GDV/'gdv'),'population.gjf'],cwd=directory,env=dict(os.environ,GAUSS_SCRDIR=str(scratch)),stdout=stream,stderr=subprocess.STDOUT,check=True)
 text=log.read_text(errors='replace')
 if 'Normal termination of Gaussian' not in text or text.rfind('Error termination')>text.rfind('Normal termination of Gaussian'):raise RuntimeError('GDV population failed: '+state)
 subprocess.run([str(GDV/'formchk'),'population.chk','population.fchk'],cwd=directory,stdout=subprocess.DEVNULL,check=True)
 subprocess.run([sys.executable,str(Path(__file__).resolve()),'--analyze',str(directory)],env=dict(os.environ,OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8'),check=True)
 print(state,'PBE0 CM5/Mayer complete',flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,('S0','T1')))
