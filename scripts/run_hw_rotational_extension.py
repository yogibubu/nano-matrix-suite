"""Resume the saved fluoroethylene HW rotational extension on its declared compute host."""
from pathlib import Path
import os,sys,json,subprocess,shutil,socket
root=Path('/Users/vincenzobarone/matrix_jobs/fluoroethylene_hw_h31_20261120')
assert socket.gethostname().startswith('Mac-2')
os.chdir(root)
os.environ['PYTHONPATH']=':'.join(map(str,(root/'packages').glob('*/src')))+':'+str(root)
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
source=root/'perturbative_normal_20261121_axial';old=root/'perturbative_overtone_closure_20261121'
plan=json.loads((source/'retained_plan.json').read_text());upper=json.dumps(plan['upper'])
out=root/'rotational_extension_20261121';out.mkdir(exist_ok=True)
(out/'execution.json').write_text(json.dumps(dict(host=socket.gethostname(),upper=plan['upper'],new_electronic_jobs=0,new_cases=8,upper_J_max=5,stretchings='perturbative',P_vibrational_parents=4),indent=2))
for ju in range(1,6):
 d=out/f'J{ju}';d.mkdir(exist_ok=True)
 for f in ('coordinate_contact.npz','coordinate_contact.json'):
  if not (d/f).exists():shutil.copy2(old/f,d/f)
 for chart in ('rectilinear','curvilinear'):
  if ju==1:
   for suffix in ('physical.json','physical.waves.npz'):
    if not (d/f'{chart}_{suffix}').exists():shutil.copy2(old/f'{chart}_{suffix}',d/f'{chart}_{suffix}')
  else:
   with (d/f'{chart}_physical.log').open('a') as log:
    subprocess.run([sys.executable,'scripts/calculate_normal_polyad_hw.py','--operators',str(source/f'operators_{chart}.npz'),'--upper',upper,'--lower-J',str(ju-1),'--upper-J',str(ju),'--wave-checkpoint','--output',str(d/f'{chart}_physical.json')],check=True,stdout=log,stderr=subprocess.STDOUT)
  print('COMPLETED_RAW',ju,chart,flush=True)
 with (d/'audit.log').open('w') as log:
  subprocess.run([sys.executable,'scripts/audit_overtone_retained_contact.py','--directory',str(d),'--physical-only'],check=True,stdout=log,stderr=subprocess.STDOUT)
 for chart in ('rectilinear','curvilinear'):
  with (d/f'{chart}_normalisation.log').open('w') as log:
   subprocess.run([sys.executable,'scripts/normalise_polyad_hw.py','--physical',str(d/f'{chart}_physical_closed.json'),'--reference',str(old/f'{chart}_vector_closed.json'),'--operators',str(source/f'operators_{chart}.npz'),'--output',str(d/f'{chart}_HW_closed.json')],check=True,stdout=log,stderr=subprocess.STDOUT)
 print('COMPLETED_J',ju,flush=True)
print('COMPLETED_ALL',flush=True)
