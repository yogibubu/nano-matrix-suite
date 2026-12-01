#!/usr/bin/env python3
"""Acquire full available planar fields and qualify extension prerequisites."""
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
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_trinity.vibronic_active_audit import quartic_descent_witness,harmonic_basis_count_enclosure
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
output=RESULTS/'all_planar_mode_convergence_prerequisites.json'
if output.exists():raise FileExistsError(output)
started=time.monotonic();records=[]
with threadpool_limits(limits=4,user_api='blas'):
 for label,rp,bp,logname,chosen in (
  ('S0',S0_FCHK,B3_S0_FCHK,'4pyrone_S0_B3LYP_631plusGd_opt_vpt2.log',[19,20,22,23]),
  ('T1',T1_FCHK,B3_T1_FCHK,'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log',[10,19,20,23])):
  rev,b3=map(read_gaussian_fchk,(rp,bp))
  xyz=rev.cartesian_coordinates_bohr-np.average(rev.cartesian_coordinates_bohr,axis=0,weights=rev.masses_amu)
  normal=np.linalg.svd(xyz*np.sqrt(rev.masses_amu[:,None]))[2][-1]
  modes=gaussian_cartesian_modes_to_mass_weighted(rev.normal_modes,rev.masses_amu).reshape(27,-1,3)
  planar=np.flatnonzero(np.sum((modes@normal)**2,axis=1)<1e-5)
  log=bp.parent/logname
  field,transport=projected_field(b3,rev,log,planar)
  fieldpath=RESULTS/f'{label.lower()}_all_planar_portable_field.npz'
  if fieldpath.exists():raise FileExistsError(fieldpath)
  np.savez_compressed(fieldpath,frequencies_cm=field.frequencies_cm,cubic_cm=field.cubic_cm,
   quartic_cm=field.quartic_cm,constant_shift_cm=field.constant_shift_cm,
   quartic_coverage=np.array(field.quartic_coverage))
  witness=quartic_descent_witness(field,random_starts=8,maximum_iterations=120)
  counts=[harmonic_basis_count_enclosure(field.frequencies_cm,e,maximum_total_quanta=40) for e in (30000.,42000.)]
  cases=[]
  for added in sorted(set(planar+1)-set(chosen)):
   active=sorted(chosen+[int(added)])
   afield,_=projected_field(b3,rev,log,np.asarray(active)-1)
   case=dict(active_modes_1based=active,added_mode_1based=int(added),
    basis_count_42k=harmonic_basis_count_enclosure(afield.frequencies_cm,42000.,maximum_total_quanta=40),
    descent=quartic_descent_witness(afield,random_starts=0,maximum_iterations=60))
   cases.append(case)
  records.append(dict(surface=label,inplane_modes_1based=(planar+1).tolist(),
   harmonic_out_of_plane_modes_1based=(np.setdiff1d(np.arange(27),planar)+1).tolist(),
   field_file=fieldpath.name,field_sha256=hashlib.sha256(fieldpath.read_bytes()).hexdigest(),
   full_field_descent=witness,full_harmonic_basis_counts=counts,one_mode_extension_prerequisites=cases,
   transport=transport,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (rp,bp,log)}))
  report=dict(schema='matrix.sati.all_planar_prerequisites.v1',execution_host=socket.gethostname(),
   status='prerequisite audit only; rate convergence not established',surfaces=records,
   elapsed_seconds=time.monotonic()-started,full_molecular_rate_qualified=False,
   all_27_anharmonic_modes_included=False,scope='Available in-plane transported semidiagonal-source polynomial, with all printed mixed terms retained. Out-of-plane anharmonicity remains excluded pending user scope clarification.')
  output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
  print(label,'full negative ray',witness['negative_quartic_ray_found'],'basis counts',counts,flush=True)
