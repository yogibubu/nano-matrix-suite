"""Complete finite-data fitting and gated three-H DVR; no electronic jobs."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,subprocess,sys
ROOT=Path(os.environ['FAM_CAMPAIGN_ROOT']).resolve();BASE=ROOT/'DVR_three_H';OUT=BASE/os.environ.get('FAM_FIT_OUT','analytic_fit');PYTHON=os.environ.get('FAM_REMOTE_PYTHON','/home/enzo/.venvs/matrix/bin/python')

def state(stage,**kw):
 p=BASE/'postprocessing_status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**kw),indent=2)+'\n');t.replace(p)
def run(name):
 state('running',script=name)
 with (OUT/(name.removesuffix('.py')+'.log')).open('w') as f:return subprocess.run([PYTHON,str(ROOT/name)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode

def main():
 if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical work only')
 OUT.mkdir(exist_ok=True)
 if '--resume-fits' in sys.argv:
  from fit_three_hydrogen_surface import qualify_candidates
  qualify_candidates(json.loads((OUT/'potential_comparison.json').read_text()))
 else:
  if run('fit_three_hydrogen_surface.py'):state('failed',reason='Native source or analytic fit failed');return
 modelpath=OUT/'selected_potential.json'
 model=json.loads(modelpath.read_text())
 if not model['qualified_for_DVR']:
  if run('refine_three_hydrogen_surface.py'):state('failed',reason='Analytic residual fit failed');return
  modelpath=OUT/'selected_refined_potential.json'
  model=json.loads(modelpath.read_text())
 if not model['qualified_for_DVR']:
  state('fit_needs_attention',heldout_max_error_cm=model['heldout_energy_max_cm'],minimum_on_sampled_box_cm=model['minimum_on_sampled_box_cm'],DVR_completed=False,new_QM_jobs=0);return
 os.environ['FAM_DVR_MODEL_PATH']=str(modelpath)
 state('DVR_running',heldout_max_error_cm=model['heldout_energy_max_cm'],model=str(modelpath))
 if run('run_three_hydrogen_dvr.py'):state('failed',reason='DVR diagnostic failed');return
 state('diagnostic_complete',final_DeltaVib_ready=False,new_QM_jobs=0,reason='Assess numerical/domain convergence and include the matching bath and VPT2 subtraction')
if __name__=='__main__':main()
