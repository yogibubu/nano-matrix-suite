"""Finalize the saved fluoroethylene HW controls through the existing campaign scripts."""
from pathlib import Path
import os,sys,json,subprocess,shutil,socket
base=Path('/Users/vincenzobarone/matrix_jobs/fluoroethylene_hw_h31_20261120');assert socket.gethostname().startswith('Mac-2')
os.chdir(base);os.environ['PYTHONPATH']=':'.join(map(str,(base/'packages').glob('*/src')))+':'+str(base)
for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
py=sys.executable

def run(name,args,log):
 with Path(log).open('w') as f:subprocess.run([py,str(base/'scripts'/name),*map(str,args)],check=True,stdout=f,stderr=subprocess.STDOUT)
def normalize(root,d,chart):
 run('normalise_polyad_hw.py',['--physical',d/f'{chart}_physical_closed.json','--reference',root/'perturbative_overtone_closure_20261121'/f'{chart}_vector_closed.json','--operators',root/'perturbative_normal_20261121_axial'/f'operators_{chart}.npz','--output',d/f'{chart}_HW_closed.json'],d/f'{chart}_normalisation.log')
def finalise(root):
 closed=root/'perturbative_overtone_closure_20261121'
 run('audit_overtone_retained_contact.py',['--directory',closed],closed/'audit.log')
 for c in ('rectilinear','curvilinear'):normalize(root,closed,c)
 ext=root/'rotational_extension_20261121'
 for j in range(1,6):
  d=ext/f'J{j}'
  run('audit_overtone_retained_contact.py',['--directory',d,'--physical-only'],d/'audit.log')
  for c in ('rectilinear','curvilinear'):normalize(root,d,c)
 run('analyse_hw_rotational_gap.py',['--campaign',root],ext/'gap_analysis.log')
 run('report_hw_rotational_gap.py',['--directory',ext],ext/'report.log')
 shutil.copy2(base/'rotational_extension_20261121/verification_tests.log',ext/'verification_tests.log')
 run('verify_hw_rotational_extension.py',['--campaign',root],ext/'qualification.log')
 print('QUALIFIED',root,flush=True)
# Matched lower-level comparison: SAME three-parent resonant partition,
# all raw Hamiltonian/dipole/wave contractions reused unchanged.
matched=base/'matched_rev_three_parent_20261121';matched.mkdir(exist_ok=True)
partition=base/'hybrid_SE_CC_20261121/retained_partition.json';shutil.copy2(partition,matched/'retained_partition.json')
for name in ('packages','scripts','reference.json','perturbative_normal_20261121_axial'):
 if not (matched/name).exists():(matched/name).symlink_to(base/name)
for dest,source in [(matched/'perturbative_overtone_closure_20261121',base/'perturbative_overtone_closure_20261121')]+[(matched/'rotational_extension_20261121'/f'J{j}',base/'rotational_extension_20261121'/f'J{j}') for j in range(1,6)]:
 dest.mkdir(parents=True,exist_ok=True)
 for f in source.iterdir():
  if f.name in ('coordinate_contact.npz','coordinate_contact.json') or any(f.name==f'{c}_{kind}{suffix}' for c in ('rectilinear','curvilinear') for kind in ('physical','vector') for suffix in ('.json','.waves.npz')):
   if not (dest/f.name).exists():(dest/f.name).symlink_to(f)
finalise(matched)
hybrid=base/'hybrid_SE_CC_20261121';finalise(hybrid)
upper=json.dumps(json.loads((hybrid/'perturbative_normal_20261121_axial/retained_plan.json').read_text())['upper'])
pair=[[0]*12,[0]*12];pair[0][4]=1;pair[1][0]=2
for chart in ('rectilinear','curvilinear'):
 run('calculate_normal_polyad_hw.py',['--operators',hybrid/'perturbative_normal_20261121_axial'/f'operators_{chart}.npz','--upper',upper,'--h31-only','--h31-pair',json.dumps(pair),'--output',hybrid/f'{chart}_H31.json'],hybrid/f'{chart}_H31.log')
print('ALL_SCIENTIFIC_CONTROLS_COMPLETE',flush=True)
