#!/usr/bin/env python3
"""Variational resonance-polyad treatment of the B3LYP in-plane T1 QFF."""
from pathlib import Path
import sys, json
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2, _modalize_sonic_field
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
BASE=Path(__file__).resolve().parent
log=BASE/'results/20261022-083023-gdv32-4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2/4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log'
q=read_gaussian_reduced_normal_qff(log)
# In-plane modes are identified from the C2v Cartesian normal modes. The
# ascending QFF indices follow the harmonic ordering; see builder audit.
idx=[3,4,8,9,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26]
w=np.asarray(q.harmonic_frequencies_cm)[idx]
if np.any(w<=0): raise ValueError('selected in-plane frequencies must be positive')
n=len(w); f3q=np.zeros((n,)*3); f4q=np.zeros((n,)*4)
# Build reduced tensors using the same retained terms as the semidiagonal model.
# The canonical rotation is handled by a frequency-diagonal normal coordinate basis.
pos={source:target for target,source in enumerate(idx)}
from itertools import permutations
for key,val in q.cubic_cm.items():
 if all(k in pos for k in key):
  for perm in set(permutations(tuple(pos[k] for k in key))):f3q[perm]=val
for key,val in q.quartic_cm.items():
 if all(k in pos for k in key):
  for perm in set(permutations(tuple(pos[k] for k in key))):f4q[perm]=val
omega=w/HESSIAN_EIGENVALUE_TO_CM
# Convert dimensionless normal q to mass-weighted Cartesian coordinates.
# This gamma matches curvilinear_vpt2._modalize_sonic_field.
scale=np.sqrt(w*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
f2=np.diag(omega**2)
f3=f3q/CM_PER_HARTREE*scale[:,None,None]*scale[None,:,None]*scale[None,None,:]
f4=f4q/CM_PER_HARTREE*scale[:,None,None,None]*scale[None,:,None,None]*scale[None,None,:,None]*scale[None,None,None,:]
zeros3=np.zeros_like(f3);zeros4=np.zeros_like(f4)
field=SonicVPT2Input(f2,f3,f4,np.eye(n),zeros3,zeros4,0.,quartic_coverage='semidiagonal')
wm,_,f3m,f4m,_,_=_modalize_sonic_field(field)
roundtrip={'max_frequency_error_cm':float(np.max(abs(wm-w))),
 'max_cubic_error_cm':float(np.max(abs(f3m-f3q))),
 'max_quartic_error_cm':float(np.max(abs(f4m-f4q)))}
if max(roundtrip.values())>1e-6: raise RuntimeError(f'normal-coordinate unit conversion failed: {roundtrip}')
results={}
for maxq in (3,):
 print('solve max_quanta',maxq,flush=True)
 try:
  sol=solve_sonic_gvpt2(field,max_quanta=maxq,max_states=20000,resonance_policy='gdv',max_mode_quanta=4)
  results[str(maxq)]={'frequencies_cm':sol.frequencies_cm.tolist(),'fundamentals_cm':sol.fundamentals_cm.tolist(),'states':[list(x) for x in sol.states],
   'resonance_count':len(sol.resonances),'diagnostics':sol.diagnostics,'polyad_dimensions':[len(x['indices']) for x in sol.blocks], 'zero_point_cm':sol.zero_point_cm}
  print('ok',maxq,len(sol.states),len(sol.resonances),sol.fundamentals_cm,flush=True)
 except Exception as e:
  results[str(maxq)]={'error':repr(e)};print('failed',maxq,repr(e),flush=True)

# Targeted total-quanta-4 bases: retain all fundamentals and all states within
# a widening energy window of any fundamental, then test polyad convergence.
all_states=[]
def enumerate_states(prefix,left):
 if len(prefix)==n:
  all_states.append(tuple(prefix)); return
 for k in range(left+1): enumerate_states(prefix+[k],left-k)
enumerate_states([],4)
for window in (200.,500.,700.):
 candidates=tuple(s for s in all_states if sum(s)<=1 or any(abs(float(np.dot(w,s))-float(t))<=window for t in w))
 print('solve targeted max_quanta=4 window',window,'states',len(candidates),flush=True)
 try:
  sol=solve_sonic_gvpt2(field,max_quanta=4,max_states=2500,resonance_policy='gdv',max_mode_quanta=4,candidate_states=candidates)
  results[f'targeted4_{int(window)}']={'candidate_state_count':len(candidates),'fundamentals_cm':sol.fundamentals_cm.tolist(),
   'resonance_count':len(sol.resonances),'diagnostics':sol.diagnostics,'polyad_dimensions':[len(x['indices']) for x in sol.blocks], 'zero_point_cm':sol.zero_point_cm}
  print('ok',window,len(sol.states),sol.fundamentals_cm,flush=True)
 except Exception as e:
  results[f'targeted4_{int(window)}']={'error':repr(e)}; print('failed',window,repr(e),flush=True)
out=BASE/'results/t1_variational_gvpt2_polyads.json'
out.write_text(json.dumps({'schema':'matrix.sati.4pyrone_T1_variational_polyads.v1','method':'B3LYP/6-31+G(d) potential-only GVPT2 resonance-polyad diagonalization in 19 in-plane modes','coverage':'semidiagonal reduced QFF; omitted terms zero','unit_conversion_roundtrip':roundtrip,'results':results},indent=2,allow_nan=False)+'\n')
print('saved',out)
