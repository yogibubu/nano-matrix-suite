#!/usr/bin/env python3
"""Run paired S0 basis controls once the saved variational states are complete."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
RESULTS=Path(__file__).resolve().parent/'results'
base=[sys.executable,str(Path(__file__).with_name('run_variational_spectator_fgr.py')),'--active-s0','19','20','22','23','--active-t1','10','19','23','--initial-local-state',str(RESULTS/'t1_local_10_19_23_L6_grid47_ho12.npz'),'--local-state-qualification',str(RESULTS/'t1_local_state_qualification_ho12.json'),'--final-cutoff','40','--workers','4','--levels','6000','--maximum-harmonic-pairs','7000000','--maximum-grid-entries','512000000','--maximum-control-grid-entries','128000000','--samples-per-replica','128','--replicas','8','--pilot-rounds','0','--max-spectator-quanta','45','--energy-max','26113.876978447453','--exact-control-quanta','0','--proposal-from-report',str(RESULTS/'t1_local_residual_8k_seed661117.json'),'--proposal-statistic','residual','--defensive-fraction','0.2','--persistent-cache',str(RESULTS/'t1_local_observables.sqlite'),'--seed','831711']
def run(energy):
 setup=RESULTS/f't1_local_s0_add19_E{energy}k_levels6000_setup.json'
 state=RESULTS/f's0_active19_20_22_23_E{energy}k_levels6000.npz'
 output=RESULTS/f't1_local_s0_add19_E{energy}k_1k_seed831711.json'
 if output.exists():raise RuntimeError('do not overwrite completed or failed production evidence')
 while True:
  try:data=json.loads(setup.read_text())
  except (FileNotFoundError,json.JSONDecodeError):time.sleep(5);continue
  if 'rates' not in data or not data['diagnostics']['active_energy_coverage_passed']:
   return dict(energy_bound_kcm=energy,status='blocked by failed setup or insufficient active energy coverage',setup=str(setup))
  break
 args=base+['--final-energy-cutoff',str(energy*1000),'--maximum-states','9000' if energy==30 else '14000','--maximum-dense-mib','8192' if energy==30 else '18000','--final-state',str(state),'--output',str(output)]
 if energy==34:args+=['--real-arithmetic']
 print('Starting paired 1k S0 control:',energy,flush=True)
 completed=subprocess.run(args,cwd=ROOT)
 return dict(energy_bound_kcm=energy,status='complete' if completed.returncode==0 else 'failed; no rate inferred',output=str(output))
with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(run,(30,34)))
(RESULTS/'s0_active_control_workflow.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2),flush=True)
