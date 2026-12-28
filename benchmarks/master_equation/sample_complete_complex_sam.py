"""Resident frozen-WL measure of the twelve-SAM field; resumable checkpoints."""
import os
from pathlib import Path
import sys,subprocess,json,pickle,hashlib,ast
assert subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()=='Mac Studio di Vincenzo'
root=Path(os.environ['MATRIX_ME_RUN_ROOT']);job=root/'molecular'
for pool in (job/'coordinate_owner/packages',root/'packages'):
 for source in sorted(pool.glob('*/src')):sys.path.insert(0,str(source))
import numpy as np
from matrix_trinity.mixed_statistical import occupation_shells
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
folder=job/'output/master_equation/complex_12SAM';model=pickle.loads((folder/'HDC_model.pickle').read_bytes());T=np.array([200.,250.,298.,350.,400.,500.,600.]);beta=1.4387768775039338/T
for shell in (4,3,2):
 try:matched=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=shell,max_partition_states=10000);break
 except ValueError as e: print('shell',shell,e,flush=True)
states=np.array(list(occupation_shells(12,shell)),int)
def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [serial(v) for v in x]
 return x
source=job/'shared_rates/frozen_compute_reference_lam_rates.py';module=ast.parse(source.read_text());node=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='frozen_measure');ns=dict(np=np,hashlib=hashlib,json=json,pickle=pickle,T=T,HC_OVER_KB_CM_K=1.4387768775039338,_certified_polynomial_cutoff=_certified_polynomial_cutoff,sample_integer_windowed_wang_landau=sample_integer_windowed_wang_landau,serial=serial)
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns);weights,wl=ns['frozen_measure'](model,states,shell,folder)
energies=model.energies(states)-model.zero_point_cm;frozen=weights@np.exp(-beta[:,None]*energies).T;exact=np.exp(-beta[:,None]*energies).sum(axis=1);full=np.exp(matched['log_partition']+beta*model.zero_point_cm);tail=full-exact;full_WL=frozen+tail
report=dict(temperatures_K=T.tolist(),maximum_explicit_quanta=shell,finite_states=len(states),finite_partition_exact=exact.tolist(),complete_partition_exact=full.tolist(),complete_partition_WL=full_WL.mean(axis=0).tolist(),WL_relative_difference=(full_WL.mean(axis=0)/full-1).tolist(),WL_relative_standard_error=(full_WL.std(axis=0,ddof=1)/np.sqrt(len(weights))/full_WL.mean(axis=0)).tolist(),tail_fraction=(tail/full).tolist(),ground_cm=model.zero_point_cm,source_evaluations=0,frozen_WL=wl,shared_measure_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
(folder/'matched_partition.pickle').write_bytes(pickle.dumps(matched));(folder/'statistics.json').write_text(json.dumps(serial(report),indent=2)+'\n');print(json.dumps(serial(report),indent=2),flush=True)
