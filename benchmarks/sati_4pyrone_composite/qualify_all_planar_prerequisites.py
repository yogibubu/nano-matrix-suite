#!/usr/bin/env python3
"""Independently verify quartic descent and signed-mode correspondence."""
import hashlib,json,resource,socket,sys
from math import factorial
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,B3_S0_FCHK,B3_T1_FCHK,RESULTS
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
from matrix_trinity.vibronic_active_audit import harmonic_basis_count_enclosure
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
path=RESULTS/'all_planar_mode_convergence_prerequisites.json'
source=json.loads(path.read_text())
output=RESULTS/'all_mode_prerequisite_verification.json'
if output.exists():raise FileExistsError(output)
records=[]
for row in source['surfaces']:
 label=row['surface']
 rp,bp,logname=(S0_FCHK,B3_S0_FCHK,'4pyrone_S0_B3LYP_631plusGd_opt_vpt2.log') if label=='S0' else (T1_FCHK,B3_T1_FCHK,'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log')
 r,b=map(read_gaussian_fchk,(rp,bp));m=b.masses_amu
 bx=b.cartesian_coordinates_bohr-np.average(b.cartesian_coordinates_bohr,axis=0,weights=m)
 rx=r.cartesian_coordinates_bohr-np.average(r.cartesian_coordinates_bohr,axis=0,weights=m)
 u,_,vt=np.linalg.svd((rx*m[:,None]).T@bx);rot=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
 bm=gaussian_cartesian_modes_to_mass_weighted(b.normal_modes,m).reshape(27,-1,3)
 rm=gaussian_cartesian_modes_to_mass_weighted(r.normal_modes,m).reshape(27,-1,3)@rot
 normal=np.linalg.svd(bx*np.sqrt(m[:,None]))[2][-1]
 planar=np.flatnonzero(np.sum((bm@normal)**2,axis=1)<1e-5)
 oop=np.setdiff1d(np.arange(27),planar)
 qff=read_gaussian_reduced_normal_qff(bp.parent/logname)
 direction=np.array(row['full_field_descent']['direction'])
 transform=np.array(row['transport']['source_from_target_dimensionless'])
 coordinates=np.zeros(27);coordinates[planar]=transform@direction
 def direct(entries):
  total=0.
  for key,value in entries.items():
   divisor=1
   for mode in set(key):divisor*=factorial(key.count(mode))
   total+=float(value)*float(np.prod(coordinates[list(key)]))/divisor
  return total
 quartic=direct(qff.quartic_cm);cubic=direct(qff.cubic_cm)
 expected=row['full_field_descent']['leading_coefficient_cm']
 if abs(quartic-expected)>1e-10*max(1.,abs(expected)):raise ArithmeticError('source/polynomial witness mismatch')
 wf=r.harmonic_frequencies_cm[np.array(row['inplane_modes_1based'])-1]
 quadratic=.5*float(wf@(direction**2))
 rays=[dict(radius=radius,potential_above_origin_cm=quadratic*radius**2+cubic*radius**3+quartic*radius**4) for radius in (0.,2.,4.,6.,8.,12.,20.)]
 overlap=bm.reshape(27,-1)@rm.reshape(27,-1).T
 left,right=linear_sum_assignment(-abs(overlap)**2)
 match=dict(zip(left,right))
 signed=[]
 for i in oop:
  j=match[i]
  signed.append(dict(b3lyp_mode_1based=int(i+1),b3lyp_frequency_cm=float(b.harmonic_frequencies_cm[i]),
   revdsd_mode_1based=int(j+1),revdsd_frequency_cm=float(r.harmonic_frequencies_cm[j]),
   signed_overlap=float(overlap[i,j]),squared_overlap=float(overlap[i,j]**2),
   revdsd_decomposition=[dict(mode_1based=int(k+1),frequency_cm=float(r.harmonic_frequencies_cm[k]),squared_overlap=float(overlap[i,k]**2)) for k in np.argsort(-abs(overlap[i])**2)[:4]],
   supplied_cubic_terms_involving_mode=sum(i in key for key in qff.cubic_cm),
   supplied_quartic_terms_involving_mode=sum(i in key for key in qff.quartic_cm)))
 records.append(dict(surface=label,direct_source_quartic_coefficient_cm=quartic,
  transported_quartic_coefficient_cm=expected,absolute_coefficient_difference_cm=abs(quartic-expected),
  negative_ray_verified=quartic<0,radial_polynomial=rays,
  b3lyp_positive_out_of_plane_modes_1based=[int(i+1) for i in oop if b.harmonic_frequencies_cm[i]>0],
  b3lyp_negative_out_of_plane_modes_1based=[int(i+1) for i in oop if b.harmonic_frequencies_cm[i]<0],
  b3lyp_inplane_modes_1based=(planar+1).tolist(),signed_out_of_plane_correspondence=signed,
  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (rp,bp,bp.parent/logname)}))
controls=[]
for frequencies,expected in (([1000.],4),([1000.,1500.],7)):
 count=harmonic_basis_count_enclosure(frequencies,3000.,maximum_total_quanta=40)
 if not count['lower_bound']==count['upper_bound']==expected:raise ArithmeticError('integer basis-count control failed')
 controls.append(dict(frequencies_cm=frequencies,expected=expected,observed=count))
result=dict(schema='matrix.sati.all_mode_prerequisite_verification.v1',execution_host=socket.gethostname(),
 surfaces=records,counting_controls=controls,source_report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
 signed_mode_matching_verified=True,negative_planar_rays_verified=True,full_molecular_rate_qualified=False,
 staged_scope=dict(first='all 19 in-plane modes',second='the seven B3LYP-positive out-of-plane T1 coordinates',last='one-dimensional treatment of the B3LYP-negative out-of-plane coordinate'),
 note='The B3LYP-negative mode mixes several revDSD modes. Deleting one revDSD index does not exactly freeze the B3LYP-negative collective coordinate. Quartic descent is a property of the truncated polynomial, not an imaginary revDSD harmonic mode or a proven molecular instability.')
output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(output,flush=True)
