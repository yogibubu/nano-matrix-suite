from pathlib import Path
import hashlib, importlib.util, json, subprocess, time
from dataclasses import replace
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_rovib import solve_lam_rotation
from matrix_rovib.lam_fit import _lam_variable, _apply_lam_variables, _multi_lam_fourier_field
from matrix_rovib.lam_checkpoint import read_lam_workspace, lam_restart_contract
root=Path.cwd();case=root/'examples/lock/acetone_qm_blind'
spec=importlib.util.spec_from_file_location('acetone_input',case/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
r=json.loads((root/'docs/reports/lock_acetone_physical_600_20261019.json').read_text());seed,data=m._inputs(case);detail=json.loads((case/'qm_effective_surface.json').read_text())
with threadpool_limits(limits=1):
 start=time.perf_counter();base=m._surface(seed,54);rho=base.rho.copy();rho[...,1]*=-1
 potential=sum(t['value']*29979.2458*_multi_lam_fourier_field(base,','.join(t['functions']),','.join(map(str,t['harmonics']))) for t in detail['potential_terms'])
 base=replace(base,potential_MHz=potential,F_MHz=np.broadcast_to(np.array(detail['kinetic_mean'])*29979.2458,base.grid_shape+(2,2)).copy(),rho=rho)
 local=r['request']['datasets'][0]['request'];variables=tuple(_lam_variable(v,base,k,{}) for k,v in enumerate(local['variables']));values=np.array([v['value'] for v in r['result']['variables']]);surface=_apply_lam_variables(base,variables,values)
 workspace=root/'docs/reports/lock_acetone_physical_600_20261019.workspace.npz'
 saved=read_lam_workspace(workspace,contract=lam_restart_contract({'acetone':base},r['request']))['native']['acetone'];reference=saved['reference']
 solved=solve_lam_rotation(surface,j_values=range(7),lam_state_count=600,level_count=256,lam_basis=reference.basis,reproject_lam_core=True,diagonalizer_backend='scipy',fourier_cutoffs=[24,24],workers=1,assembly_backend='compiled')
 def frequencies(s):
  return np.array([s.blocks[o['upper'].J].energies_MHz[o['upper'].reference_index]-s.blocks[o['lower'].J].energies_MHz[o['lower'].reference_index] for o in saved['observations']])
 expected=frequencies(reference);calculated=frequencies(solved);difference=float(np.max(abs(calculated-expected)));assert difference<1.e-6,difference
 metrics={}
 for role in ('training','validation'):
  residual=[v-o['frequency_MHz'] for v,o in zip(calculated,local['observations'],strict=True) if o['role']==role];metrics[role]=dict(count=len(residual),rms_MHz=float(np.sqrt(np.mean(np.square(residual)))))
 assert metrics['training']['count']==35 and metrics['validation']['count']==9
 assert all(abs(metrics[role]['rms_MHz']-r['metrics'][role]['rms_MHz'])<1.e-6 for role in metrics)
 report=dict(success=True,maximum_cross_host_difference_MHz=difference,metrics=metrics,seconds=time.perf_counter()-start,assembly_backends=solved.assembly_backends,workspace_sha256=hashlib.sha256(workspace.read_bytes()).hexdigest(),code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),scope='Replay of the accepted 600-function fixed Galerkin checkpoint; physical restart contract verified; no refit or reassignment')
(root/'build/lock_mac_studio_checkpoint_20261019.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report),flush=True)
