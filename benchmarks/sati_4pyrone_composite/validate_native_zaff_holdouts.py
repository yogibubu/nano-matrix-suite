#!/usr/bin/env python3
"""Compare independently acquired GDV anharmonic remainders with native fields."""
from pathlib import Path
import sys,json,socket,resource
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.harmonic import CM_PER_HARTREE
from threadpoolctl import threadpool_limits
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
base=ROOT/'native_zaff_4pyrone_20261023';holdouts=base/'gdv_holdouts'
manifest=json.loads((holdouts/'manifest.json').read_text());report=dict(schema='matrix.architect.zaff4_holdout_comparison.v1',quadratic_difference_removed=True,comparison='native minus its reference E/G/H versus B3LYP minus its own E/G/H at the same revDSD reference',energy_tolerance_cm=1.,gradient_tolerance_Eh_bohr=1e-4,hessian_tolerance_Eh_bohr2=1e-4,full_molecular_rate_qualified=False,physical_field_qualified=False,points=[])
with threadpool_limits(limits=4):
 for state in ('S0','T1'):
  directory=base/state;runtime=load_native_pic_field(directory/'zaff4-keymaker/zaff4-local-candidate.json')
  with np.load(directory/'reference-frame.npz') as data:rotation=data['rotation'];xref=data['original_xyz'];reference=data['oracle_xyz']
  transform=np.kron(np.eye(len(reference)),rotation.T)
  with np.load(holdouts/f'{state}_reference/result.npz') as data:
   e0=float(data['energy_hartree']);g0=transform@data['gradient_hartree_per_bohr'];h0=transform@data['hessian_hartree_per_bohr2']@transform.T
  model0=runtime(reference)
  records=[r for r in manifest['points'] if r['state']==state and r['mode_1based'] is not None]
  geometries=np.array([reference+(np.array(r['xyz_angstrom'])-xref)@rotation for r in records])
  fast=runtime.energies(geometries)
  for i,(record,geometry) in enumerate(zip(records,geometries)):
   delta=(geometry-reference).ravel()/BOHR_TO_ANGSTROM
   with np.load(holdouts/record['name']/'result.npz') as data:
    qm_e=float(data['energy_hartree'])-e0-g0@delta-.5*delta@h0@delta
    qm_g=transform@data['gradient_hartree_per_bohr']-g0-h0@delta
    qm_h=transform@data['hessian_hartree_per_bohr2']@transform.T-h0
   model=runtime(geometry)
   model_e=model.energy_hartree-model0.energy_hartree-model0.gradient_hartree_per_bohr@delta-.5*delta@model0.hessian_hartree_per_bohr2@delta
   model_g=model.gradient_hartree_per_bohr-model0.gradient_hartree_per_bohr-model0.hessian_hartree_per_bohr2@delta
   model_h=model.hessian_hartree_per_bohr2-model0.hessian_hartree_per_bohr2
   point=dict(name=record['name'],state=state,mode_1based=record['mode_1based'],q=record['dimensionless_amplitude'],qm_anharmonic_remainder_cm=qm_e*CM_PER_HARTREE,native_anharmonic_remainder_cm=model_e*CM_PER_HARTREE,energy_error_cm=float((model_e-qm_e)*CM_PER_HARTREE),gradient_error_max_Eh_bohr=float(np.max(abs(model_g-qm_g))),hessian_error_max_Eh_bohr2=float(np.max(abs(model_h-qm_h))),batch_energy_error_Eh=float(abs(fast[i]-model.energy_hartree)))
   point['passed']=abs(point['energy_error_cm'])<=report['energy_tolerance_cm'] and point['gradient_error_max_Eh_bohr']<=report['gradient_tolerance_Eh_bohr'] and point['hessian_error_max_Eh_bohr2']<=report['hessian_tolerance_Eh_bohr2']
   report['points'].append(point)
   (base/'zaff4-independent-holdouts.json').write_text(json.dumps(report,indent=2)+'\n')
   print(point['name'],'energy error',point['energy_error_cm'],'passed',point['passed'],flush=True)
report['declared_holdout_gates_passed']=all(p['passed'] for p in report['points']);report['scope']='finite rays only; no global, all-mode or rate certificate'
(base/'zaff4-independent-holdouts.json').write_text(json.dumps(report,indent=2)+'\n')
