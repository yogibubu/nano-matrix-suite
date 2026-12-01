#!/usr/bin/env python3
"""Distinguish single-added-mode couplings from collective omitted terms."""
import hashlib,json,resource,socket,sys
from pathlib import Path
from itertools import combinations_with_replacement
from math import factorial
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import RESULTS
from run_wang_landau_fgr import json_safe
from matrix_trinity.vibronic_active_audit import audit_active_polynomial,restrict_modal_field,quartic_descent_witness
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
out=RESULTS/'remaining_mode_block_comparison.json'
if out.exists():raise FileExistsError(out)
source=RESULTS/'remaining_mode_inclusion.json';data=json.loads(source.read_text())
def load(path):
 with np.load(path,allow_pickle=False) as d:return SAMVPT2Field(**{k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files if k!='active_modes_1based'})
report=dict(schema='matrix.sati.one_mode_block_comparison.v1',execution_host=socket.gethostname(),
 source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),surfaces=[],
 ranking_is_rate_error_bound=False,physical_field_modified=False)
with threadpool_limits(limits=4,user_api='blas'):
 for s in data['surfaces']:
  records=[]
  positive=load(RESULTS/'t1_positive_source_full_rev_field.npz') if s['surface']=='T1' else None
  for b in s['core_plus_one_blocks']:
   f=load(RESULTS/b['field_file']);active=b['active_modes_1based'];added=b['added_mode_1based']
   core=np.array([i for i,m in enumerate(active) if m!=added]);audit=audit_active_polynomial(f,core)
   row=dict(added_mode_1based=added,core_plus_one_mixed_coefficient_score_cm=audit['omitted_mode_coupling_ranking'][0]['coefficient_l2_cm'])
   descent=b['confinement'].get('descent')
   if descent and descent['negative_quartic_ray_found']:
    u=np.array(descent['direction']);independent=0.
    for key in combinations_with_replacement(range(len(u)),4):
     divisor=np.prod([factorial(key.count(i)) for i in set(key)])
     independent+=float(f.quartic_cm[key])*np.prod(u[list(key)])/divisor
    row['negative_ray_canonical_polynomial_check_error_cm']=abs(independent-descent['leading_coefficient_cm'])
    if row['negative_ray_canonical_polynomial_check_error_cm']>1e-8:raise ArithmeticError('negative ray verification failed')
   if positive is not None and added in [1,2,4,6,8,9,12,13]:
    pos=restrict_modal_field(positive,np.array(active)-1)
    pos_audit=audit_active_polynomial(pos,core)
    row['positive_source_only']=dict(mixed_coefficient_score_cm=pos_audit['omitted_mode_coupling_ranking'][0]['coefficient_l2_cm'],
     descent=quartic_descent_witness(pos,random_starts=0,maximum_iterations=80))
   records.append(row)
  report['surfaces'].append(dict(surface=s['surface'],blocks=records,
   single_added_mode_coupling_order_1based=[r['added_mode_1based'] for r in sorted(records,key=lambda r:-r['core_plus_one_mixed_coefficient_score_cm'])]))
out.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
for s in report['surfaces']:print(s['surface'],s['single_added_mode_coupling_order_1based'],flush=True)
