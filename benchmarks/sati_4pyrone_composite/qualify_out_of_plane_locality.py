#!/usr/bin/env python3
"""Box and grid controls for troublesome coupled OOP local quartic states."""
import argparse,hashlib,json,resource,socket,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import RESULTS
from run_wang_landau_fgr import json_safe
from matrix_trinity.vibronic_active_audit import restrict_modal_field
from matrix_trinity.vibronic_local_states import solve_local_quartic_ground_state
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--modes',type=int,nargs='+',default=[4,9,13])
parser.add_argument('--output-name',default='t1_out_of_plane_locality.json')
parser.add_argument('--wide',action='store_true')
args=parser.parse_args()
if not set(args.modes)<={1,2,4,6,8,9,12,13}:raise ValueError('out-of-plane revDSD modes required')
out=RESULTS/args.output_name
if out.exists():raise FileExistsError(out)
start=time.monotonic();report=dict(schema='matrix.sati.t1_oop_locality.v1',status='running',execution_host=socket.gethostname(),memory_limit_bytes=128*1024**3,new_electronic_calculations=False,potential_modified=False,full_molecular_rate_qualified=False,models=[])
def save():
 report['elapsed_seconds']=time.monotonic()-start
 out.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
with threadpool_limits(limits=4,user_api='blas'):
 for label,file in [('inclusive','t1_all_source_real_full_rev_field.npz'),('positive_source_only','t1_positive_source_full_rev_field.npz')]:
  path=RESULTS/file
  with np.load(path,allow_pickle=False) as d:full=SAMVPT2Field(**{k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files})
  for added in args.modes:
   active=[added,19,23];field=restrict_modal_field(full,np.array(active)-1)
   record=dict(source=label,active_modes_1based=active,field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),cases=[],qualified_for_initial_state=False)
   report['models'].append(record)
   for width,points in ([(1.5,31),(2.,31),(3.,31),(4.,31),(2.,47),(4.,47)] + ([(5.,39),(6.,47),(6.,55)] if args.wide else [])):
    begin=time.monotonic();case=dict(half_width=width,grid_points=points)
    try:
     # A permissive projection-loss limit allows diagnostics on an escaping
     # finite-box state. Such output is explicitly NOT an accepted HO state.
     state=solve_local_quartic_ground_state(field,half_width=width,grid_points=points,maximum_total_quanta=24,maximum_grid_points=2000000,maximum_ho_states=4000,maximum_projection_loss=.99,workers=4)
     case.update(status='finite box solved; diagnostic only',energy_cm=float(state.energies_cm[0]),diagnostics=state.diagnostics)
    except (ValueError,RuntimeError) as error:
     case.update(status='no usable projected state',failure=f'{type(error).__name__}: {error}')
    case['elapsed_seconds']=time.monotonic()-begin;record['cases'].append(case);save()
    print(label,active,width,points,case.get('energy_cm'),case.get('diagnostics',{}).get('outer_box_probability'),case.get('failure',''),flush=True)
   solved={c['half_width']:c for c in record['cases'] if c.get('energy_cm') is not None and c['grid_points']==31}
   record['width_energy_changes_cm']=[dict(widths=[a,b],change_cm=solved[b]['energy_cm']-solved[a]['energy_cm']) for a,b in [(1.5,2.),(2.,3.),(3.,4.)] if a in solved and b in solved]
   coarse=next((c for c in record['cases'] if c['half_width']==2. and c['grid_points']==31),None)
   fine=next(c for c in record['cases'] if c['half_width']==2. and c['grid_points']==47)
   if coarse.get('energy_cm') is not None and fine.get('energy_cm') is not None:record['grid_energy_change_at_width2_cm']=fine['energy_cm']-coarse['energy_cm']
   larger=next(c for c in record['cases'] if c['half_width']==4. and c['grid_points']==47)
   if larger.get('energy_cm') is not None and 3. in solved and 4. in solved:
    record['width3_to4_energy_change_cm']=larger['energy_cm']-solved[3.]['energy_cm']
    record['width4_grid_energy_change_cm']=larger['energy_cm']-solved[4.]['energy_cm']
    record['reduced_three_mode_controls_passed']=bool(abs(record['width3_to4_energy_change_cm'])<1e-3 and abs(record['width4_grid_energy_change_cm'])<1e-3 and larger['diagnostics']['outer_box_probability']<1e-7 and abs(larger['diagnostics']['ho_projection_retained_norm']-1)<1e-6)
   if args.wide:
    w5=next(c for c in record['cases'] if c['half_width']==5.)
    w6=[c for c in record['cases'] if c['half_width']==6.]
    if all(c.get('energy_cm') is not None for c in [w5,*w6]):
     record['width5_to6_energy_change_cm']=w6[-1]['energy_cm']-w5['energy_cm']
     record['width6_grid_energy_change_cm']=w6[-1]['energy_cm']-w6[0]['energy_cm']
     record['reduced_three_mode_controls_passed']=bool(abs(record['width5_to6_energy_change_cm'])<1e-3 and abs(record['width6_grid_energy_change_cm'])<1e-3 and w6[-1]['diagnostics']['outer_box_probability']<1e-7 and abs(w6[-1]['diagnostics']['ho_projection_retained_norm']-1)<1e-6)
   save()
 report['status']='Coupled OOP box/grid diagnostics complete; no enlarged initial state accepted';save()
