"""Oracle: frequency-only versus rotated VH fields, and mode-resolved TI lines."""
from pathlib import Path
import sys,os,json,argparse
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
SATI=Path(os.environ['SATI_SOURCE']);sys.path[:0]=[str(SATI/'packages'/p/'src') for p in ('matrix-trinity','matrix-gf')]
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState,harmonic_vibronic_from_esalc
from matrix_trinity.vibronic_td import harmonic_vibronic_td
from matrix_trinity.vibronic_workflow import vibronic_json_value
p=argparse.ArgumentParser();p.add_argument('--environment',required=True);env=p.parse_args().environment
D=OUT/env;D.mkdir(exist_ok=True);prev=ROOT/'docs/reports/tda_vh_comparisons_20261022'/env
raw=np.load(ROOT/'docs/reports/tda_vh_case_audit_20261022/pyrazine'/env/'root_1.npz')
fields=np.load(prev/'force_fields.npz');meta={}
for scaling in ('raw','scaled'):
 f0=fields['F0_'+scaling];f1=fields['F1_'+scaling];e0,l0=np.linalg.eigh(f0);e1,l1=np.linalg.eigh(f1)
 ii,jj=linear_sum_assignment(-abs(l0.T@l1));order=jj[np.argsort(ii)]
 # Keep the actual final eigenvalues but align their axes to matched S0 axes.
 ff=(l0*e1[order])@l0.T
 model=harmonic_vibronic_from_esalc(ESALCHarmonicState(f0,np.eye(24),np.zeros(24),'fixed'),ESALCHarmonicState(ff,np.eye(24),np.zeros(24),'fixed',gradient_hartree=raw['gradient']),electronic_gap_cm=float(np.load(prev/(scaling+'_VH')/'model.npz')['vertical_gap_cm']),transition_dipole_au=raw['mu'],transition_gradient_esalc_au=raw['dmu'],pes_model='VH')
 np.savez_compressed(D/(scaling+'_parallel_model.npz'),wi=model.initial_frequencies_cm,wf=model.final_frequencies_cm,J=model.mode_map,shift=model.final_shift_dimensionless,origin_cm=model.origin_cm,F1_parallel=ff,matching=order)
 meta[scaling]=dict(origin_cm=model.origin_cm,matching=order.tolist(),minimum_matching_overlap=float(min(abs(l0.T@l1)[ii,jj])),curvature_symmetry=float(np.max(abs(ff-ff.T))),positive_modes=int(sum(np.linalg.eigvalsh(ff)>0)))
 for temp in (0,300):
  for step,points,tag in ((.25,4097,'base'),(.125,8193,'fine')):
   print(env,scaling,temp,tag,flush=True)
   result=harmonic_vibronic_td(model,operator='FCHT',temperature_K=temp,time_step_fs=step,time_points=points,gaussian_sigma_cm=80.,workers=8)
   arrays={k:v for k,v in result.items() if isinstance(v,np.ndarray)};other={k:v for k,v in result.items() if k not in arrays}
   for key in ('components','component_densities_au2_per_cm'):
    for k,v in other.pop(key,{}).items():arrays[key+'_'+k]=v
   name=D/f'{scaling}_parallel_{temp}K_{tag}';np.savez_compressed(str(name)+'.npz',**arrays);Path(str(name)+'.json').write_text(json.dumps(vibronic_json_value(other),indent=2)+'\n')
(D/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
