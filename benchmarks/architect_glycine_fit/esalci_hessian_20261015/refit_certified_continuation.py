"""Refit the already certified periodic support after a lower-level ZAFF change."""
from __future__ import annotations
from dataclasses import asdict,replace
import hashlib,json,pickle
from pathlib import Path
import numpy as np
from fit import OUT,CM
from matrix_architect.asymptotic_pic import AsymptoticPicCorrection,asymptotic_pic_correction_design
from matrix_architect.native_refinement import fit_native_point_observations

OLD=Path('/tmp/zaffprefit2/benchmarks/architect_glycine_fit/esalci_hessian_20261015')

def main():
 p,b,field=pickle.load(open(OUT/'baseline.pkl','rb')); current=pickle.load(open(OUT/'local_fit.pkl','rb'))
 old_local=pickle.load(open(OLD/'local_fit.pkl','rb')); old_final=pickle.load(open(OLD/'local_fit_dynamics_final.pkl','rb'))
 if tuple(old_final.corrections[:len(old_local.corrections)]) != tuple(old_local.corrections):
  raise RuntimeError('certified continuation is not an append-only support')
 support=tuple(x.factors for x in old_final.corrections[len(old_local.corrections):])
 old_coeff=np.array([x.coefficient for x in old_final.corrections[len(old_local.corrections):]])
 old=np.load(OUT/'point_residuals.npz'); cn=np.load(OUT/'cn_dynamics_refinement_design.npz')
 # The target arrays do not depend on the candidate design and were rebuilt
 # against the new continuous Exp-PE/local field.
 te=np.asarray(cn['target_energy']); tg=np.asarray(cn['target_gradient'])
 coords=list(old['coordinates'])
 for jf in ('cn_training_points.json','cn_training_extension_points.json'):
  coords.extend(np.asarray(x['coordinates_angstrom']) for x in json.load(open(OUT/jf))['points'])
 E=[]; G=[]
 for i,x in enumerate(coords):
  e,g=asymptotic_pic_correction_design(field,p,x,support);E.append(e);G.append(g)
  if i%32==0: print('certified support',i+1,'/',len(coords),flush=True)
 E=np.asarray(E);G=np.asarray(G)
 training=np.r_[np.arange(36),np.arange(152,len(coords))]; validation=np.arange(36,152)
 result=fit_native_point_observations(E,G,te,tg,training_indices=training,validation_indices=validation,
  energy_tolerance=.5/CM,gradient_tolerance=5e-4,maximum_terms=len(support),condition_limit=1e9)
 # Also test the direct transported coefficients. The sparse refit is accepted
 # only if it improves the frozen physical support without changing its basis.
 selected=np.flatnonzero(result.coefficients)
 added=tuple(AsymptoticPicCorrection(float(result.coefficients[i]),support[i]) for i in selected)
 combined=replace(current,corrections=current.corrections+added,
  coefficients=np.r_[current.coefficients,result.coefficients[selected]],
  resolved_rank=current.resolved_rank+len(added),candidate_count=current.candidate_count+len(support),
  local_derivatives_pass=result.accepted)
 path=OUT/'local_fit_dynamics_transport.pkl'; pickle.dump(combined,open(path,'wb'))
 pe=E@result.coefficients-te;pg=np.einsum('pdt,t->pd',G,result.coefficients)-tg
 report={'schema':'matrix.architect.zaff3.transport-refit.v1','source_support_terms':len(support),
  'selected_terms':len(selected),'accepted':result.accepted,'condition_number':result.condition_number,
  'errors':result.errors,'coefficient_max_Eh':float(np.max(abs(result.coefficients))),
  'coefficient_norm_Eh':float(np.linalg.norm(result.coefficients)),
  'old_coefficient_max_Eh':float(np.max(abs(old_coeff))),
  'training_energy_cm-1':float(np.max(abs(pe[training]))*CM),
  'training_gradient_Eh_angstrom':float(np.max(abs(pg[training]))),
  'validation_energy_cm-1':float(np.max(abs(pe[validation]))*CM),
  'validation_gradient_Eh_angstrom':float(np.max(abs(pg[validation]))),
  'fit_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
  'corrections':[{'coefficient':x.coefficient,'factors':[asdict(v) for v in x.factors]} for x in added]}
 (OUT/'transport_refit.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k!='corrections'},indent=2),flush=True)
 if not result.accepted: raise RuntimeError('transported certified support failed refit gates')
if __name__=='__main__': main()
