"""Bounded parity-sector force refinement on an unchanged positive bath metric."""
from pathlib import Path
from dataclasses import replace
import hashlib,itertools,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.hermite_features import fit_gaussian_polynomial_field


def main():
 if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
  raise RuntimeError('Scientific numerical work must run remotely')
 out=ROOT/'analytic_4D';source=out/'bath_source_polynomial.npz';baseline_path=out/'hermite_bath_model_stable_log.json'
 baseline=HermiteQuadraticBath.from_dict(json.loads(baseline_path.read_text()))
 z=np.load(source);q=z['q'];scale=baseline.scale;u=q/scale;d=len(scale)
 train=~z['validation']&~z['reference'];held=z['validation'];parity=z['bath_parity']
 plan=dict(protocol_id='dvr-sparse-analytic-fit.v1',new_QM=0,
  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),baseline_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
  unchanged='Native chart, reference jets, full degree-12 force basis and reference-whitened positive matrix-log Hessian',
  lengths=[.6,.8,1.,1.2],relative_ridges=[.0003,.001,.003],derivative_weights=[.1,.2,.4],
  force_parity_sectors=[1,-1],training=int(sum(train)),reserved=int(sum(held)),
  selection='Minimize reserved native response error with energy maximum <=2 cm^-1 and training lowering RMS <=0.5 cm^-1',
  strict_response_limit=.02,user_accepted_response_limit=.0233,
  user_authorization='Try improving transverse positions; if unsuccessful accept 0.0233',
  reserved_role='Model selection only, not independent post-selection uncertainty')
 (out/'transverse_position_refinement_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 eye=np.eye(d,dtype=int);zero=np.zeros(d,int);orders=[zero,*eye]
 jets=[p for p in itertools.product(range(3),repeat=d) if sum(p)<=2]
 linear=baseline.force_linear;Q=baseline.force_quadratic
 base=u@linear.T+.5*np.einsum('ni,bij,nj->nb',u,Q,u)
 basefirst=linear+np.einsum('bij,nj->nbi',Q,u)
 observations=np.stack([z['g']-base,*[(z['dg']*scale-basefirst)[:,:,i] for i in range(d)]])
 values=baseline.evaluate(q);H=values['hessian'];actual=-np.linalg.solve(z['H'],z['g'][...,None])[...,0]
 lower=.5*np.einsum('ni,ni->n',z['g'],actual)
 Herror=float(max(np.linalg.norm((H-z['H'])[held],axis=(1,2))/np.linalg.norm(z['H'][held],axis=(1,2))))
 fits={}
 for sign in (1,-1):
  ids=np.flatnonzero(parity==sign);fits[sign]=[]
  for ell,ridge,dw in itertools.product(plan['lengths'],plan['relative_ridges'],plan['derivative_weights']):
   field,audit=fit_gaussian_polynomial_field(u[train],orders,observations[:,train][:,:,ids],lengthscales=np.full(d,ell),relative_ridge=ridge,parity=sign,zero_jet_orders=jets,derivative_weights=[1.,*([dw]*d)],degree=12,interaction_order=0)
   fits[sign].append(dict(length=ell,ridge=ridge,derivative_weight=dw,field=field,prediction=field.evaluate(u),audit=audit))
 rows=[];best=None
 for a,b in itertools.product(fits[1],fits[-1]):
  force=base.copy();force[:,parity==1]+=a['prediction'];force[:,parity==-1]+=b['prediction']
  response=-np.linalg.solve(H,force[...,None])[...,0]
  error=.5*np.einsum('ni,ni->n',force,response)-lower
  row=dict(even={k:a[k] for k in ('length','ridge','derivative_weight')},odd={k:b[k] for k in ('length','ridge','derivative_weight')},
   validation_response_max_native=float(np.max(abs((response-actual)[held]))),validation_lowering_errors_cm=error[held].tolist(),
   validation_lowering_max_cm=float(max(abs(error[held]))),training_lowering_RMS_cm=float(np.sqrt(np.mean(error[train]**2))),validation_Hessian_relative_Frobenius_max=Herror)
  row['energy_and_training_guards']=row['validation_lowering_max_cm']<=2 and row['training_lowering_RMS_cm']<=.5 and Herror<=.05
  rows.append(row)
  if row['energy_and_training_guards'] and (best is None or row['validation_response_max_native']<best[0]['validation_response_max_native']):best=(row,a,b)
 baseline_response=float(np.max(abs((values['response']-actual)[held])))
 if best is None or best[0]['validation_response_max_native']>=baseline_response:
  model=baseline;selected=dict(baseline_retained=True,validation_response_max_native=baseline_response,
   validation_lowering_errors_cm=(values['energy_lowering']-lower)[held].tolist(),training_lowering_RMS_cm=float(np.sqrt(np.mean((values['energy_lowering']-lower)[train]**2))),validation_Hessian_relative_Frobenius_max=Herror)
 else:
  selected,a,b=best;selected=dict(baseline_retained=False,**selected)
  model=replace(baseline,force_residuals={'1':a['field'],'-1':b['field']})
 selected['strict_response_gate_passed']=selected['validation_response_max_native']<=.02
 selected['user_accepted_response_gate_passed']=selected['validation_response_max_native']<=.0233
 payload=dict(schema='matrix.benchmark.transverse_position_refinement.v1',plan=plan,selection=selected,candidates=rows,
  baseline_response_error=baseline_response,qualified=selected['strict_response_gate_passed'],
  accepted_for_transverse_stage=selected['user_accepted_response_gate_passed'],new_QM=0,
  remaining='Full coupled rovibrational Hamiltonian, matched VPT2 subtraction, isotope DVR and SE fit are separate stages')
 (out/'hermite_bath_model_positions.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
 (out/'hermite_bath_comparison_positions.json').write_text(json.dumps(payload,indent=2)+'\n')
 print(json.dumps(selected,indent=2),flush=True)

if __name__=='__main__':main()
