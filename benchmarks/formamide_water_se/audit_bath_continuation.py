"""Scientific chain-rule and unchanged-source audit of explicit continuation."""
from pathlib import Path
import json,os,sys,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.field_continuation import SmoothEnvelopeMap,SmoothEnvelopeBath


def main():
 if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote scientific audit only')
 source=ROOT/'analytic_4D';base=HermiteQuadraticBath.from_dict(json.loads((source/'hermite_bath_model_positions.json').read_text()));z=np.load(source/'bath_source_polynomial.npz');rows=[]
 for margin in (.1,.2):
  model=SmoothEnvelopeBath(base,SmoothEnvelopeMap(base.scale,margin));original=base.evaluate(z['q'],second=True);same=model.evaluate(z['q'],second=True)
  unchanged=max(float(np.max(abs(original[k]-same[k]))) for k in original)
  query=np.array([[1.03,0.,0.,0.],[0.,-1.08,.2,0.],[1.5,-1.3,.8,-1.6],[2.,2.,-2.,2.]])*base.scale
  value=model.evaluate(query,second=True,allow_extrapolation=True);errors=[]
  for step in (2e-5,1e-5):
   first=0.;second=0.
   for i in range(4):
    dq=np.eye(4)[i]*step*base.scale;plus=model.evaluate(query+dq,allow_extrapolation=True);minus=model.evaluate(query-dq,allow_extrapolation=True)
    numeric=(plus['response']-minus['response'])/(2*step*base.scale[i]);first=max(first,float(np.max(abs(numeric-value['response_first'][...,i]))))
    numeric=(plus['response_first']-minus['response_first'])/(2*step*base.scale[i]);second=max(second,float(np.max(abs(numeric-value['response_second'][...,i]))))
   errors.append(dict(step_scaled=step,response_first_error=first,response_second_error=second))
  row=dict(margin_fraction=margin,source_values_and_jets_max_change=unchanged,derivative_audits=errors,minimum_sampled_H_eigenvalue=float(np.linalg.eigvalsh(value['hessian']).min()),scope='Mathematical continuation audit only; no external-domain physical accuracy inferred')
  row['qualified_implementation']=bool(unchanged==0 and row['minimum_sampled_H_eigenvalue']>0 and errors[-1]['response_first_error']<1e-5 and errors[-1]['response_second_error']<1e-3);rows.append(row)
 report=dict(schema='matrix.benchmark.bath_continuation_audit.v1',rows=rows,new_QM=0,qualified_implementation=all(r['qualified_implementation'] for r in rows),physical_continuation_qualified=False)
 (source/'bath_continuation_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
 if not report['qualified_implementation']:raise ValueError('Continuation chain-rule audit failed')

if __name__=='__main__':main()
