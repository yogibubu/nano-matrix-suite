#!/usr/bin/env python3
"""Check the B3LYP-negative OOP motion with existing tensors and revDSD H0."""
from dataclasses import replace
import hashlib,json,resource,socket,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import T1_FCHK,B3_T1_FCHK,RESULTS
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.saddle_qff import read_gaussian_saddle_qff
from matrix_trinity.vibronic_gaussian_fields import gaussian_saddle_field_in_harmonic_frame,normal_field_as_sonic
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_variational import solve_quartic_variational
from matrix_trinity.curvilinear_vpt2 import solve_sonic_vpt2,solve_sonic_gvpt2,_modalize_sonic_field
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
output=RESULTS/'negative_b3_mode_composite_check.json'
if output.exists():raise FileExistsError(output)
started=time.monotonic();b3,rev=map(read_gaussian_fchk,(B3_T1_FCHK,T1_FCHK))
log=B3_T1_FCHK.parent/'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log'
saddle=read_gaussian_saddle_qff(log,omitted_terms='printed_threshold_model',quartic_coverage='semidiagonal_model',allow_physical_reconstruction=True)
report=dict(schema='matrix.sati.negative_b3_mode_composite_check.v1',status='running',
 new_electronic_calculations=False,execution_host=socket.gethostname(),
 source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (T1_FCHK,B3_T1_FCHK,log)},
 full_molecular_rate_qualified=False)
def save():
 report['elapsed_seconds']=time.monotonic()-started
 output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
with threadpool_limits(limits=4,user_api='blas'):
 field,transport=gaussian_saddle_field_in_harmonic_frame(b3,rev,saddle,target_modes=np.arange(27))
 report['field_transport']=transport
 modes=np.flatnonzero(saddle.signed_frequencies_cm<0)
 if len(modes)!=1:raise ValueError('exactly one imaginary source mode required')
 unstable=int(modes[0]);overlap=transport['mass_weighted_mode_overlap'][unstable]
 weight=overlap**2;dominant=np.argsort(-weight)[:3]
 report['b3lyp_mode_1based']=unstable+1
 report['b3lyp_frequency_cm']=saddle.signed_frequencies_cm[unstable]
 report['revdsd_components']=[dict(mode_1based=int(i+1),harmonic_frequency_cm=field.frequencies_cm[i],squared_overlap=weight[i]) for i in dominant]
 # A real one-dimensional displacement along the original B3LYP normal ray,
 # projected into the target vibrational tangent. Keep its induced mass metric.
 direction=overlap/np.linalg.norm(overlap)
 omega=float(np.sqrt(np.sum(direction**2*field.frequencies_cm**2)))
 v=direction*np.sqrt(field.frequencies_cm/omega)
 cubic=float(np.einsum('ijk,i,j,k',field.cubic_cm,v,v,v,optimize=True))
 quartic=float(np.einsum('ijkl,i,j,k,l',field.quartic_cm,v,v,v,v,optimize=True))
 one=SAMVPT2Field(np.array([omega]),np.array([[[cubic]]]),np.array([[[[quartic]]]]),quartic_coverage='semidiagonal_model')
 report['one_dimensional_collective_ray']=dict(harmonic_frequency_cm=omega,cubic_derivative_cm=cubic,quartic_derivative_cm=quartic,
  target_dimensionless_direction=v,note='Frozen transverse coordinates; original B3LYP-negative physical direction projected into revDSD tangent. Not an all-mode normal-mode frequency.',runs=[])
 save()
 for cutoff in (24,40,64):
  result=solve_quartic_variational(one,maximum_total_quanta=cutoff,level_count=3,maximum_states=100,maximum_dense_bytes=32*1024**2,workers=4,real_arithmetic=True)
  report['one_dimensional_collective_ray']['runs'].append(dict(cutoff=cutoff,energies_cm=result.energies_cm,fundamental_cm=float(result.energies_cm[1]-result.energies_cm[0]),diagnostics=result.diagnostics))
  save()
 print('1D harmonic',omega,'quartic',quartic,'fundamental',report['one_dimensional_collective_ray']['runs'][-1]['fundamental_cm'],flush=True)
 sonic=normal_field_as_sonic(field)
 # The full declared numerical polynomial has all tensor entries after
 # transport; the original semidiagonal source omission remains in provenance.
 sonic=replace(sonic,quartic_coverage='complete')
 w,_,c,q,_,_=_modalize_sonic_field(sonic)
 errors=dict(frequency_cm=float(np.max(abs(w-field.frequencies_cm))),cubic_cm=float(np.max(abs(c-field.cubic_cm))),quartic_cm=float(np.max(abs(q-field.quartic_cm))))
 if max(errors.values())>1e-6:raise ArithmeticError('modal unit roundtrip mismatch')
 report['unit_roundtrip']=errors
 try:
  simple=solve_sonic_vpt2(sonic)
  report['nonresonant_vpt2']=dict(status='completed',fundamentals_cm=simple.fundamentals_cm,zero_point_cm=simple.zero_point_cm)
 except ValueError as error:
  report['nonresonant_vpt2']=dict(status='requires resonance treatment',reason=str(error))
 report['gvpt2']={};save()
 for cutoff in (2,3):
  print('Full composite GVPT2 cutoff',cutoff,flush=True)
  sol=solve_sonic_gvpt2(sonic,max_quanta=cutoff,max_states=4200,resonance_policy='gdv',max_mode_quanta=4)
  report['gvpt2'][str(cutoff)]=dict(fundamentals_cm=sol.fundamentals_cm,zero_point_cm=sol.zero_point_cm,
   dominant_components=[dict(mode_1based=int(i+1),harmonic_cm=field.frequencies_cm[i],fundamental_cm=sol.fundamentals_cm[i]) for i in dominant],
   state_count=len(sol.states),resonance_count=len(sol.resonances),diagnostics=sol.diagnostics)
  save()
 report['status']='completed finite 1D and coupled GVPT2 checks; all-mode FGR convergence not established';save()
 print(output,flush=True)
