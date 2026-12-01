#!/usr/bin/env python3
"""Archive the supplied in-plane terms omitted by the present four-mode blocks."""
import hashlib,json,resource,socket,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,B3_S0_FCHK,B3_T1_FCHK,RESULTS
from run_variational_overlaps import projected_field
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_trinity.vibronic_active_audit import audit_active_polynomial
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
output=RESULTS/'current_active_polynomial_scope.json'
if output.exists():raise FileExistsError(output)
records=[]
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
 selected=[planar.tolist().index(i-1) for i in chosen]
 audit=audit_active_polynomial(field,selected)
 audit['active_modes_1based']=(planar[np.array(audit['active_modes'])]+1).tolist()
 audit['omitted_inplane_modes_1based']=(planar[np.array(audit['omitted_modes'])]+1).tolist()
 for row in audit['omitted_mode_coupling_ranking']:row['mode_1based']=int(planar[row['mode']]+1)
 records.append(dict(surface=label,audit=audit,transport=transport,
  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (rp,bp,log)}))
report=dict(schema='matrix.sati.current_active_scope.v1',host=socket.gethostname(),surfaces=records,
 full_molecular_rate_qualified=False,scope='Descriptive audit of available in-plane polynomial. Omitted out-of-plane anharmonicity and unprinted source coefficients remain outside the model; coefficient scores are not rate bounds.')
output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
print(output,flush=True)
