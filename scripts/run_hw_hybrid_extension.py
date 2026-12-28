"""Run the saved hybrid fluoroethylene HW extension on its declared compute host."""
from pathlib import Path
import os,sys,json,subprocess,shutil,socket
base=Path('/Users/vincenzobarone/matrix_jobs/fluoroethylene_hw_h31_20261120')
assert socket.gethostname().startswith('Mac-2')
os.chdir(base);os.environ['PYTHONPATH']=':'.join(map(str,(base/'packages').glob('*/src')))+':'+str(base)
for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
root=base/'hybrid_SE_CC_20261121';source=root/'perturbative_normal_20261121_axial';source.mkdir(exist_ok=True)
shutil.copy2(base/'perturbative_normal_20261121_axial/retained_plan.json',source/'retained_plan.json')
upper=json.dumps(json.loads((source/'retained_plan.json').read_text())['upper'])
closed=root/'perturbative_overtone_closure_20261121';closed.mkdir(exist_ok=True)
def run(script,args,log):
 with Path(log).open('a') as f:subprocess.run([sys.executable,str(base/'scripts'/script),*map(str,args)],check=True,stdout=f,stderr=subprocess.STDOUT)
run('prepare_fluoroethylene_normal_hw.py',['--campaign',root,'--label','hybrid_se_cc','--output',source],root/'normal_prepare.log')
print('HYBRID_NORMAL_JETS_READY',flush=True)
run('prepare_overtone_coordinate_contact.py',['--campaign',root,'--output',closed],root/'coordinate_prepare.log')
print('HYBRID_POINT_MAP_READY',flush=True)
for chart in ('rectilinear','curvilinear'):
 for kind in ('physical','vector'):
  args=['--operators',source/f'operators_{chart}.npz','--upper',upper,'--wave-checkpoint','--output',closed/f'{chart}_{kind}.json']
  if kind=='vector':args+=['--rotationless-reference']
  run('calculate_normal_polyad_hw.py',args,closed/f'{chart}_{kind}.log')
  print('HYBRID_RAW',chart,kind,flush=True)
run('audit_overtone_retained_contact.py',['--directory',closed],closed/'audit.log')
for chart in ('rectilinear','curvilinear'):
 run('normalise_polyad_hw.py',['--physical',closed/f'{chart}_physical_closed.json','--reference',closed/f'{chart}_vector_closed.json','--operators',source/f'operators_{chart}.npz','--output',closed/f'{chart}_HW_closed.json'],closed/f'{chart}_normalisation.log')
print('HYBRID_J1_COMPLETE',flush=True)
# Reuse the now generic finite rotational campaign and current zero-angular
# reference. The entry script's base path is its campaign parameter here.
runner=(base/'scripts/run_hw_rotational_extension.py').read_text()
runner=runner.replace("root=Path('/Users/vincenzobarone/matrix_jobs/fluoroethylene_hw_h31_20261120')",f'root=Path({str(root)!r})')
# Packages/scripts remain owned by the parent checkout; no duplicated algorithm.
(root/'packages').symlink_to(base/'packages') if not (root/'packages').exists() else None
(root/'scripts').symlink_to(base/'scripts') if not (root/'scripts').exists() else None
exec(compile(runner,'existing_rotational_campaign','exec'))
run('analyse_hw_rotational_gap.py',['--campaign',root],root/'rotational_extension_20261121/gap_analysis.log')
run('report_hw_rotational_gap.py',['--directory',root/'rotational_extension_20261121'],root/'rotational_extension_20261121/report.log')
print('HYBRID_ALL_COMPLETE',flush=True)
