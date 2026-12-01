#!/usr/bin/env python3
"""S0 revDSD-harmonic / B3LYP variational anharmonic composite."""
from pathlib import Path
import sys, json
from itertools import permutations
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2, _modalize_sonic_field
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
BASE=Path(__file__).resolve().parent
B3=BASE/'results/20261022-063034-gdv32-4pyrone_S0_B3LYP_631plusGd_opt_vpt2'
REV=BASE/'results/20261022-061632-gdv32-4pyrone_S0_rDSD_D3_def2TZVP_opt_freq'
b3=read_gaussian_fchk(B3/'4pyrone_S0_B3LYP_631plusGd.fchk')
rev=read_gaussian_fchk(REV/'4pyrone_S0_rDSD_D3_def2TZVP.fchk')
qff=read_gaussian_reduced_normal_qff(B3/'4pyrone_S0_B3LYP_631plusGd_opt_vpt2.log')
w=np.asarray(qff.harmonic_frequencies_cm,float);n=len(w)
if n!=27 or np.any(w<=0):raise ValueError('S0 requires 27 positive B3LYP modes')
f3q=np.zeros((n,)*3);f4q=np.zeros((n,)*4)
for key,val in qff.cubic_cm.items():
 for perm in set(permutations(key)):f3q[perm]=val
for key,val in qff.quartic_cm.items():
 for perm in set(permutations(key)):f4q[perm]=val
omega=w/HESSIAN_EIGENVALUE_TO_CM;gamma=np.sqrt(w*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
f2=np.diag(omega**2)
f3=f3q/CM_PER_HARTREE*gamma[:,None,None]*gamma[None,:,None]*gamma[None,None,:]
f4=f4q/CM_PER_HARTREE*gamma[:,None,None,None]*gamma[None,:,None,None]*gamma[None,None,:,None]*gamma[None,None,None,:]
z3=np.zeros_like(f3);z4=np.zeros_like(f4)
field=SonicVPT2Input(f2,f3,f4,np.eye(n),z3,z4,0.,quartic_coverage='semidiagonal')
wm,_,f3m,f4m,_,_=_modalize_sonic_field(field)
roundtrip={'max_frequency_error_cm':float(np.max(abs(wm-w))),'max_cubic_error_cm':float(np.max(abs(f3m-f3q))),'max_quartic_error_cm':float(np.max(abs(f4m-f4q)))}
if max(roundtrip.values())>1e-6:raise RuntimeError(f'unit conversion failed: {roundtrip}')
results={}
print('S0 complete max quanta 3',flush=True)
sol3=solve_sonic_gvpt2(field,max_quanta=3,max_states=5000,resonance_policy='gdv',max_mode_quanta=4)
results['complete3']={'fundamentals_cm':sol3.fundamentals_cm.tolist(),'candidate_state_count':len(sol3.states),'diagnostics':sol3.diagnostics,'zero_point_cm':sol3.zero_point_cm}
all4=[]
def gen(prefix,left):
 if len(prefix)==n:all4.append(tuple(prefix));return
 for k in range(left+1):gen(prefix+[k],left-k)
gen([],4)
for window in (200.,500.):
 candidates=tuple(s for s in all4 if sum(s)<=1 or any(abs(float(np.dot(w,s))-float(t))<=window for t in w))
 print('S0 targeted max quanta 4, window',window,'states',len(candidates),flush=True)
 sol=solve_sonic_gvpt2(field,max_quanta=4,max_states=10000,resonance_policy='gdv',max_mode_quanta=4,candidate_states=candidates)
 results[f'targeted4_{int(window)}']={'fundamentals_cm':sol.fundamentals_cm.tolist(),'candidate_state_count':len(sol.states),'diagnostics':sol.diagnostics,'zero_point_cm':sol.zero_point_cm}
 print('done window',window,flush=True)
# Atom/mode correspondence; C2v frame may rotate between optimizations.
m=b3.masses_amu;a=b3.cartesian_coordinates_bohr;b=rev.cartesian_coordinates_bohr
ac=a-np.average(a,axis=0,weights=m);bc=b-np.average(b,axis=0,weights=m)
u,_,vt=np.linalg.svd((bc*m[:,None]).T@ac);rot=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
mb=gaussian_cartesian_modes_to_mass_weighted(b3.normal_modes,m)
mr=gaussian_cartesian_modes_to_mass_weighted(rev.normal_modes,rev.masses_amu).reshape(n,-1,3)
mr=np.einsum('mac,cd->mad',mr,rot).reshape(n,-1)
overlap=mb@mr.T
rows,cols=linear_sum_assignment(-np.abs(overlap))
mapping={int(i):int(j) for i,j in zip(rows,cols)}
quality={int(i):float(abs(overlap[i,j])) for i,j in zip(rows,cols)}
chosen=np.asarray(results['targeted4_500']['fundamentals_cm'])
by_rev={}
for bi,fi in enumerate(chosen):
 rj=mapping[bi]
 by_rev[rj]=float(rev.harmonic_frequencies_cm[rj]+(fi-b3.harmonic_frequencies_cm[bi]))
final=[float(by_rev.get(i,x)) for i,x in enumerate(rev.harmonic_frequencies_cm)]
results_summary={'max_abs_fundamental_change_200_to_500_cm_window':float(np.max(abs(np.asarray(results['targeted4_500']['fundamentals_cm'])-np.asarray(results['targeted4_200']['fundamentals_cm'])))),
 'max_abs_fundamental_change_complete3_to_targeted4_500_cm_window':float(np.max(abs(chosen-np.asarray(results['complete3']['fundamentals_cm'])))),
 'min_mode_overlap':min(quality.values()),'mode_mapping_b3lyp0_to_revdsd0':mapping,
 'all_final_composite_frequencies_real':bool(np.all(np.asarray(final)>0)),
 'composite_frequencies_cm':final}
report={'schema':'matrix.sati.4pyrone_S0_composite_variational_frequencies.v1','method':'revDSD-PBEP86-D3/def2-TZVP harmonic + B3LYP/6-31+G(d) potential-only GVPT2','qff_coverage':'semidiagonal; unprinted Gaussian coefficients set to zero','unit_conversion_roundtrip':roundtrip,'summary':results_summary,'results':results}
out=BASE/'results/s0_variational_composite_frequencies.json';out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(results_summary,indent=2))
