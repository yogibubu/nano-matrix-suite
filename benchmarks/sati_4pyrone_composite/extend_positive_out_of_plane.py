#!/usr/bin/env python3
"""Extend the existing printed-field protocol; no electronic recalculations."""
import hashlib,json,resource,socket,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,B3_S0_FCHK,B3_T1_FCHK,RESULTS
from run_variational_overlaps import projected_field
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_trinity.vibronic_gaussian_fields import gaussian_field_in_harmonic_frame,gaussian_normal_quartic_field,normal_field_as_sonic
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field,solve_sonic_gvpt2
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
output=RESULTS/'positive_out_of_plane_extension.json'
if output.exists():raise FileExistsError(output)
start=time.monotonic();report=dict(schema='matrix.sati.positive_out_of_plane_extension.v1',status='preparing existing-field extension',new_electronic_calculations=False,full_molecular_rate_qualified=False,surfaces=[])
def save():
 report['elapsed_seconds']=time.monotonic()-start
 output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
with threadpool_limits(limits=4,user_api='blas'):
 for label,rp,bp,logname,core in (
  ('S0',S0_FCHK,B3_S0_FCHK,'4pyrone_S0_B3LYP_631plusGd_opt_vpt2.log',[19,20,22,23]),
  ('T1',T1_FCHK,B3_T1_FCHK,'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log',[10,19,20,23])):
  rev,b3=map(read_gaussian_fchk,(rp,bp));log=bp.parent/logname;qff=read_gaussian_reduced_normal_qff(log)
  source=np.flatnonzero(np.asarray(qff.harmonic_frequencies_cm)>0)
  xyz=b3.cartesian_coordinates_bohr-np.average(b3.cartesian_coordinates_bohr,axis=0,weights=b3.masses_amu)
  normal=np.linalg.svd(xyz*np.sqrt(b3.masses_amu[:,None]))[2][-1]
  modes=gaussian_cartesian_modes_to_mass_weighted(b3.normal_modes,b3.masses_amu).reshape(27,-1,3)
  oop=np.sum((modes@normal)**2,axis=1)>1-1e-5
  existing,old_evidence=projected_field(b3,rev,log,np.array(core)-1)
  planar_source=np.asarray(old_evidence['source_inplane_modes_1based'])-1
  check,_=gaussian_field_in_harmonic_frame(b3,rev,qff,source_modes=planar_source,target_modes=np.array(core)-1)
  deviations=dict(cubic_cm=float(np.max(abs(check.cubic_cm-existing.cubic_cm))),quartic_cm=float(np.max(abs(check.quartic_cm-existing.quartic_cm))))
  if max(deviations.values())>1e-9:raise ArithmeticError('general transport changed existing planar protocol')
  full,evidence=gaussian_field_in_harmonic_frame(b3,rev,qff,source_modes=source,target_modes=np.arange(27),allow_harmonic_only_directions=label=='T1')
  path=RESULTS/f'{label.lower()}_positive_source_full_rev_field.npz'
  if path.exists():raise FileExistsError(path)
  np.savez_compressed(path,frequencies_cm=full.frequencies_cm,cubic_cm=full.cubic_cm,quartic_cm=full.quartic_cm,constant_shift_cm=full.constant_shift_cm,quartic_coverage=np.array(full.quartic_coverage))
  item=dict(surface=label,field_file=path.name,field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),transport=evidence,
   positive_source_out_of_plane_modes_1based=(np.flatnonzero(oop&(np.asarray(qff.harmonic_frequencies_cm)>0))+1).tolist(),
   excluded_negative_source_modes_1based=(np.flatnonzero(np.asarray(qff.harmonic_frequencies_cm)<0)+1).tolist(),
   original_planar_transport_control=deviations,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (rp,bp,log)})
  report['surfaces'].append(item);save();print(label,'extended field acquired',item['positive_source_out_of_plane_modes_1based'],flush=True)
 # Extend only the existing T1 frequency-proxy GVPT2 calculation. It retains
 # B3LYP denominators and adds its shifts to revDSD afterward, as before.
 qff=read_gaussian_reduced_normal_qff(B3_T1_FCHK.parent/'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log')
 positive=np.flatnonzero(np.asarray(qff.harmonic_frequencies_cm)>0)
 source=gaussian_normal_quartic_field(qff,positive);sonic=normal_field_as_sonic(source)
 w,_,c,q,_,_=_modalize_sonic_field(sonic)
 errors=dict(frequency_cm=float(np.max(abs(w-source.frequencies_cm))),cubic_cm=float(np.max(abs(c-source.cubic_cm))),quartic_cm=float(np.max(abs(q-source.quartic_cm))))
 if max(errors.values())>1e-6:raise ArithmeticError('GVPT2 source-coordinate roundtrip failed')
 report['proxy_extension']=dict(status='running',source_modes_1based=(positive+1).tolist(),harmonic_denominators='B3LYP, same frequency-correction proxy as existing calculations',unit_roundtrip=errors,runs={});save()
 for cutoff in (2,3):
  print('T1 positive-source GVPT2 cutoff',cutoff,flush=True)
  sol=solve_sonic_gvpt2(sonic,max_quanta=cutoff,max_states=4000,resonance_policy='gdv',max_mode_quanta=4)
  report['proxy_extension']['runs'][str(cutoff)]=dict(fundamentals_cm=sol.fundamentals_cm,anharmonic_shifts_cm=sol.fundamentals_cm-source.frequencies_cm,zero_point_cm=sol.zero_point_cm,diagnostics=sol.diagnostics,resonance_count=len(sol.resonances),state_count=len(sol.states))
  save()
 report['proxy_extension']['status']='complete finite polyad checks; not an all-mode FGR rate'
 report['status']='existing-field extension and finite proxy controls complete; rate-space convergence pending';save()
