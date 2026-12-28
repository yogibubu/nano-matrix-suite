"""Finite remote-only CC2013 postprocessing campaign using existing owners."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,json,os,shutil,subprocess,sys
from full_metric_benchmark_common import require_compute_host


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--campaign',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();host=require_compute_host()
 if not 1<=a.workers<=4:raise ValueError('frozen concurrency is at most four cases')
 base=a.base.resolve();root=a.campaign.resolve();os.chdir(base)
 os.environ['PYTHONPATH']=':'.join(map(str,(base/'packages').glob('*/src')))+':'+str(base/'scripts')+':'+str(base)
 for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
 def run(name,args,log):
  with Path(log).open('a') as f:subprocess.run([sys.executable,str(base/'scripts'/name),*map(str,args)],check=True,stdout=f,stderr=subprocess.STDOUT)
 source=root/'perturbative_normal_20261121_axial';source.mkdir(exist_ok=True);closed=root/'perturbative_overtone_closure_20261121';closed.mkdir(exist_ok=True)
 for name in ('packages','scripts'):
  if not (root/name).exists():(root/name).symlink_to(base/name)
 if not (source/'retained_plan.json').exists():shutil.copy2(base/'hybrid_SE_CC_20261121/perturbative_normal_20261121_axial/retained_plan.json',source/'retained_plan.json')
 upper=json.dumps(json.loads((source/'retained_plan.json').read_text())['upper'])
 run('prepare_fluoroethylene_normal_hw.py',['--campaign',root,'--label','hybrid_se_cc','--output',source],root/'normal_prepare.log');print('CC2013_NORMAL_READY',flush=True)
 run('prepare_overtone_coordinate_contact.py',['--campaign',root,'--output',closed],root/'coordinate_prepare.log');print('CC2013_COORDINATE_MAP_READY',flush=True)
 ext=root/'rotational_extension_20261121';ext.mkdir(exist_ok=True)
 jobs=[]
 for chart in ('rectilinear','curvilinear'):
  jobs.append((chart,'vector',1,closed/f'{chart}_vector.json'))
  for ju in range(1,6):
   d=closed if ju==1 else ext/f'J{ju}';d.mkdir(exist_ok=True)
   jobs.append((chart,'physical',ju,d/f'{chart}_physical.json'))
 def calculate(job):
  chart,kind,ju,target=job
  args=['--operators',source/f'operators_{chart}.npz','--upper',upper,'--wave-checkpoint','--lower-J',ju-1,'--upper-J',ju,'--output',target]
  if kind=='vector':args+=['--rotationless-reference']
  if not target.exists() and target.with_suffix('.amplitudes.json').exists() and target.with_suffix('.waves.npz').exists():
   rec=json.loads(target.with_suffix('.amplitudes.json').read_text())
   if rec['operator_sha256']!=hashlib.sha256((source/f'operators_{chart}.npz').read_bytes()).hexdigest():raise ValueError('wave checkpoint uses another field')
   shutil.copy2(target.with_suffix('.amplitudes.json'),target)
  run('calculate_normal_polyad_hw.py',args,target.with_suffix('.log'));return [chart,kind,ju]
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as executor:
  futures=[executor.submit(calculate,j) for j in jobs]
  for f in concurrent.futures.as_completed(futures):print('CC2013_RAW_COMPLETE',f.result(),flush=True)
 run('audit_overtone_retained_contact.py',['--directory',closed],closed/'audit.log')
 for chart in ('rectilinear','curvilinear'):
  run('normalise_polyad_hw.py',['--physical',closed/f'{chart}_physical_closed.json','--reference',closed/f'{chart}_vector_closed.json','--operators',source/f'operators_{chart}.npz','--output',closed/f'{chart}_HW_closed.json'],closed/f'{chart}_normalisation.log')
 for ju in range(1,6):
  d=ext/f'J{ju}';d.mkdir(exist_ok=True)
  for name in ('coordinate_contact.npz','coordinate_contact.json'):
   if not (d/name).exists():shutil.copy2(closed/name,d/name)
  if ju==1:
   for c in ('rectilinear','curvilinear'):
    for suffix in ('.json','.waves.npz'):
     if not (d/f'{c}_physical{suffix}').exists():shutil.copy2(closed/f'{c}_physical{suffix}',d/f'{c}_physical{suffix}')
  run('audit_overtone_retained_contact.py',['--directory',d,'--physical-only'],d/'audit.log')
  for c in ('rectilinear','curvilinear'):
   run('normalise_polyad_hw.py',['--physical',d/f'{c}_physical_closed.json','--reference',closed/f'{c}_vector_closed.json','--operators',source/f'operators_{c}.npz','--output',d/f'{c}_HW_closed.json'],d/f'{c}_normalisation.log')
  print('CC2013_QUALIFIED_J',ju,flush=True)
 run('analyse_hw_rotational_gap.py',['--campaign',root],ext/'gap_analysis.log')
 run('analyse_retained_h31_ablation.py',['--campaign',root],root/'h31_ablation.log')
 run('report_hw_rotational_gap.py',['--directory',ext,'--retained-ablation',root/'retained_h31_ablation_20261121/ablation_summary.json','--figure-only','--omit-legacy-CC-gap'],ext/'report.log')
 diag=root/'experimental_tetrad_contact_20261121'
 run('compare_hw_tetrad_contact.py',['--campaign',root,'--output',diag],root/'experimental_tetrad_contact.log')
 run('reduce_hw_tetrad_to_fit.py',['--campaign',root],root/'fit_convention_reduction.log')
 run('qualify_hw_tetrad_reduction.py',['--directory',diag],root/'fit_convention_qualification.log')
 run('reduce_hw_tetrad_to_fit.py',['--campaign',root,'--post-vibrational'],root/'fit_convention_post_vibrational.log')
 run('qualify_hw_tetrad_reduction.py',['--directory',diag],root/'fit_convention_final_qualification.log')
 run('check_hw_tetrad_contact_transport.py',['--directory',diag],root/'independent_contact_check.log')
 (root/'campaign_complete.json').write_text(json.dumps(dict(host=host,new_electronic_jobs=0,raw_cases=len(jobs),maximum_workers=a.workers,stretchings='perturbative',maximum_resonant_vibrational_parents=3,maximum_angular_dimension=33,parameter_comparison_parents=4),indent=2)+'\n')
 print('CC2013_DFT_COMPLETE',flush=True)

if __name__=='__main__':main()
