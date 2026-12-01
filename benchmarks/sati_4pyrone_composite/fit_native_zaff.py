#!/usr/bin/env python3
"""Build local native ZAFF candidates from existing measured B3LYP derivatives.

Preserve the revDSD vibrational two-jet; only printed higher derivatives are
fit. No quartic off-reference energies and no new electronic jobs are used.
"""
from pathlib import Path
import argparse,sys,socket,resource,pickle,json,hashlib
from itertools import combinations_with_replacement
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
from matrix_gaussian.saddle_qff import read_gaussian_saddle_qff
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_architect.native_pic_field import NativePicField,save_native_pic_field
from matrix_architect.native_modal_derivatives import native_factor_modal_two_jet,fit_native_modal_derivatives,complete_native_quartic_catalog
from matrix_architect.native_refinement import native_refinement_catalog
from matrix_trinity.native_pes_variational import native_modal_displacements_angstrom
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_chem import BOHR_TO_ANGSTROM
from threadpoolctl import threadpool_limits
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,B3_S0_FCHK,B3_T1_FCHK

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--state',choices=['S0','T1'],required=True);p.add_argument('--quartic-completion',action='store_true');a=p.parse_args()
 if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
 resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
 directory=a.directory/a.state
 src,f,cfg,runtime=pickle.load((directory/'zaff2.pkl').open('rb'))
 revpath,bpath=(S0_FCHK,B3_S0_FCHK) if a.state=='S0' else (T1_FCHK,B3_T1_FCHK)
 rev,b3=map(read_gaussian_fchk,(revpath,bpath))
 logs=sorted(bpath.parent.glob('*vpt2.log'))
 if len(logs)!=1:raise ValueError('ambiguous derivative source')
 log=logs[0];qff=read_gaussian_reduced_normal_qff(log)
 observed3=qff.cubic_cm;observed4=qff.quartic_cm
 if a.state=='T1':
  saddle=read_gaussian_saddle_qff(log,omitted_terms='printed_threshold_model',quartic_coverage='semidiagonal_model',allow_physical_reconstruction=True)
  # Only actual printed nonzero observations: no zero entries from the
  # saddle parser's declared threshold closure are passed to the native fit.
  observed3={k:float(saddle.cubic_cm[k]) for k in combinations_with_replacement(range(27),3) if saddle.cubic_cm[k]!=0}
  observed4={k:float(saddle.quartic_cm[k]) for k in combinations_with_replacement(range(27),4) if saddle.quartic_cm[k]!=0}
 mass=b3.masses_amu
 bx=b3.cartesian_coordinates_bohr-np.average(b3.cartesian_coordinates_bohr,axis=0,weights=mass)
 rx=rev.cartesian_coordinates_bohr-np.average(rev.cartesian_coordinates_bohr,axis=0,weights=mass)
 u,_,vt=np.linalg.svd((bx*mass[:,None]).T@rx);rot=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
 frame=np.load(directory/'reference-frame.npz')['rotation']
 modes=gaussian_cartesian_modes_to_mass_weighted(b3.normal_modes,mass).reshape(27,-1,3)
 modes=np.einsum('mac,cd->mad',modes,rot@frame)
 dx=native_modal_displacements_angstrom(abs(b3.harmonic_frequencies_cm),modes,mass)
 flat=dx.reshape(27,-1);xyz=src.coordinates_angstrom
 baseline_path=directory/'native-baseline-modal-hessians.npz'
 if baseline_path.exists():
  with np.load(baseline_path) as d:central=d['central'];points=d['points']
 else:
  central=flat@(runtime(xyz).hessian_hartree_per_bohr2/BOHR_TO_ANGSTROM**2)@flat.T*CM_PER_HARTREE
  points=np.empty((27,2,2,27,27))
  for axis in range(27):
   for j,h in enumerate((.01,.005)):
    for k,sign in enumerate((1,-1)):
     v=runtime(xyz+sign*h*dx[axis]).hessian_hartree_per_bohr2
     points[axis,j,k]=flat@(v/BOHR_TO_ANGSTROM**2)@flat.T*CM_PER_HARTREE
   print(a.state,'native baseline derivative',axis+1,flush=True)
  np.savez_compressed(baseline_path,central=central,points=points,dx=dx)
 baseline3={};baseline4={};errors=[]
 for order,observed,destination in [(3,observed3,baseline3),(4,observed4,baseline4)]:
  for key in observed:
   if order==3:axis=key[-1];left,right=key[:2]
   else:
    axis=next(i for i in key if key.count(i)>=2)
    rest=list(key);rest.remove(axis);rest.remove(axis);left,right=rest
   estimates=[]
   for j,h in enumerate((.01,.005)):
    plus,minus=points[axis,j,:,left,right]
    estimates.append((plus-minus)/(2*h) if order==3 else (plus-2*central[left,right]+minus)/h**2)
   destination[key]=(4*estimates[1]-estimates[0])/3
   errors.append(abs(estimates[1]-estimates[0])/3)
 first,second=native_factor_modal_two_jet(src.primitives,xyz,dx)
 factors=native_refinement_catalog(src.primitives,maximum_active_primitives=3)
 completion={}
 if a.quartic_completion:factors,completion=complete_native_quartic_catalog(src.primitives,first,factors)
 print(a.state,'native fit',len(factors),'terms',len(observed3),len(observed4),'observations',flush=True)
 corrections,audit=fit_native_modal_derivatives(first,second,factors,observed3,observed4,baseline3,baseline4,maximum_matrix_bytes=16*1024**3)
 candidate=NativePicField(src.primitives,f,runtime.nonbonded_evaluator,corrections=runtime.corrections+corrections,energy_offset_hartree=runtime.energy_offset_hartree)
 point=candidate(xyz);base=runtime(xyz)
 audit.update(quartic_completion=completion,state=a.state,quadratic_source='revDSD stationary geometry and vibrational Hessian',higher_derivative_source='printed B3LYP derivatives, tangent-transported from original B3LYP geometry',source_geometry_translation_used=False,baseline_derivative_extrapolation_max_change_cm=float(max(errors)),reference_gradient_change_Eh_bohr=float(np.max(abs(point.gradient_hartree_per_bohr-base.gradient_hartree_per_bohr))),reference_hessian_change_Eh_bohr2=float(np.max(abs(point.hessian_hartree_per_bohr2-base.hessian_hartree_per_bohr2))),source_sha256={str(v.name):hashlib.sha256(v.read_bytes()).hexdigest() for v in (revpath,bpath,log)},global_physical_validation='pending independent GDV points',full_molecular_rate_qualified=False)
 passed=audit['3']['maximum_residual_cm']<.01 and audit['4']['maximum_residual_cm']<.05 and audit['reference_hessian_change_Eh_bohr2']<1e-10
 audit['local_derivative_controls_passed']=passed
 (directory/'zaff3-local-fit.json').write_text(json.dumps(audit,indent=2)+'\n')
 name='zaff3-local-candidate.pkl' if passed else 'zaff3-rejected-local-fit.pkl'
 with (directory/name).open('wb') as stream:pickle.dump(candidate,stream)
 if passed:save_native_pic_field(directory/'zaff3-local-candidate.json',candidate)
 np.savez_compressed(directory/'native-fit-modal-frame.npz',reference_angstrom=xyz,displacements_angstrom=dx,first=first,second=second)
 print(json.dumps(audit,indent=2),flush=True)
 return 0 if passed else 1

if __name__=='__main__':
 with threadpool_limits(limits=4):raise SystemExit(main())
