#!/usr/bin/env python3
"""Independent 1D basis refinement and derivative-unit controls, Oracle only."""
import hashlib,json,resource,socket,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import T1_FCHK,B3_T1_FCHK,RESULTS
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.saddle_qff import read_gaussian_saddle_qff
from matrix_trinity.vibronic_gaussian_fields import gaussian_saddle_field_in_harmonic_frame
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_variational import solve_quartic_variational
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
output=RESULTS/'negative_b3_mode_1d_refinement.json'
if output.exists():raise FileExistsError(output)
src=RESULTS/'negative_b3_mode_composite_check.json';source_bytes=src.read_bytes();base=json.loads(source_bytes);ray=base['one_dimensional_collective_ray']
snapshot=RESULTS/'negative_b3_ray_input_snapshot.json'
if snapshot.exists():raise FileExistsError(snapshot)
snapshot.write_bytes(source_bytes)
one=SAMVPT2Field(np.array([ray['harmonic_frequency_cm']]),np.full((1,1,1),ray['cubic_derivative_cm']),np.full((1,1,1,1),ray['quartic_derivative_cm']),quartic_coverage='semidiagonal_model')
runs=[]
with threadpool_limits(limits=4,user_api='blas'):
 for cutoff in (96,128,192):
  result=solve_quartic_variational(one,maximum_total_quanta=cutoff,level_count=3,maximum_states=200,maximum_dense_bytes=128*1024**2,workers=4,real_arithmetic=True)
  runs.append(dict(cutoff=cutoff,energies_cm=result.energies_cm,fundamental_cm=float(result.energies_cm[1]-result.energies_cm[0]),maximum_residual_cm=max(result.diagnostics['residual_norms_cm']),boundary_probabilities=result.diagnostics['boundary_probabilities']))
 b3,rev=map(read_gaussian_fchk,(B3_T1_FCHK,T1_FCHK));log=B3_T1_FCHK.parent/'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log'
 saddle=read_gaussian_saddle_qff(log,omitted_terms='printed_threshold_model',quartic_coverage='semidiagonal_model',allow_physical_reconstruction=True)
 field,evidence=gaussian_saddle_field_in_harmonic_frame(b3,rev,saddle,target_modes=np.arange(27));A=evidence['source_from_target_dimensionless']
 rng=np.random.default_rng(846021);controls=[]
 for _ in range(8):
  target=rng.normal(size=27)*.1;source=A@target
  old=float(np.einsum('ijk,i,j,k',saddle.cubic_cm,source,source,source,optimize=True)/6+np.einsum('ijkl,i,j,k,l',saddle.quartic_cm,source,source,source,source,optimize=True)/24)
  new=float(np.einsum('ijk,i,j,k',field.cubic_cm,target,target,target,optimize=True)/6+np.einsum('ijkl,i,j,k,l',field.quartic_cm,target,target,target,target,optimize=True)/24)
  controls.append(abs(old-new))
 if max(controls)>1e-8:raise ArithmeticError('real polynomial transport failed')
 sensitivity=[]
 for row in saddle.diagnostics['reconstructed_reduced_coefficients']:
  modes=[i-1 for i in row['indices_1based']]
  lower,upper=row['physical_column_rounding_interval_cm'];error=(upper-lower)/2
  if len(modes)==4 and len(set(modes))==2:
   repeated=next(i for i in set(modes) if modes.count(i)==3);single=next(i for i in set(modes) if modes.count(i)==1)
   a,b=A[repeated],A[single]
   derivative=(a*b*(a@a)+a*a*(a@b))/4
   sensitivity.append(dict(source_indices_1based=row['indices_1based'],maximum_vpt2_fundamental_rounding_change_cm=float(error*max(abs(derivative))),per_mode_vpt2_change_bound_cm=error*abs(derivative)))
 path=RESULTS/'t1_all_source_real_full_rev_field.npz'
 if path.exists():raise FileExistsError(path)
 np.savez_compressed(path,frequencies_cm=field.frequencies_cm,cubic_cm=field.cubic_cm,quartic_cm=field.quartic_cm,constant_shift_cm=field.constant_shift_cm,quartic_coverage=np.array(field.quartic_coverage))
 result=dict(schema='matrix.sati.negative_b3_ray_refinement.v1',execution_host=socket.gethostname(),new_electronic_calculations=False,
  harmonic_frequency_cm=ray['harmonic_frequency_cm'],quartic_derivative_cm=ray['quartic_derivative_cm'],runs=runs,
  last_basis_fundamental_change_cm=abs(runs[-1]['fundamental_cm']-runs[-2]['fundamental_cm']),
  frozen_transverse_1d_model=True,not_an_all_mode_normal_fundamental=True,
  full_field_file=path.name,full_field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
  real_polynomial_transport_maximum_error_cm=max(controls),
  reconstructed_coefficient_rounding_sensitivity=sensitivity,
  source_report_sha256=hashlib.sha256(source_bytes).hexdigest(),source_input_snapshot=snapshot.name,
  source_report_was_running=base['status']=='running',full_molecular_rate_qualified=False)
 output.write_text(json.dumps(json_safe(result),indent=2,allow_nan=False)+'\n')
 print(runs[-1]['fundamental_cm'],result['last_basis_fundamental_change_cm'],flush=True)
