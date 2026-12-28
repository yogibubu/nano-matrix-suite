"""Scientific derivative and source audit for a fitted transverse bath."""
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.hermite_bath import HermiteQuadraticBath


def main():
 if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
  raise RuntimeError('Scientific numerical work must run remotely')
 out=ROOT/'analytic_4D';tag=os.environ.get('IA_HERMITE_TAG','_log')
 path=out/('hermite_bath_model'+tag+'.json');payload=json.loads(path.read_text());model=HermiteQuadraticBath.from_dict(payload)
 report=json.loads((out/('hermite_bath_comparison'+tag+'.json')).read_text())
 z=np.load(out/'bath_source_polynomial.npz');held=z['validation'];q=z['q'];scale=model.scale
 # Audited points include both reserved geometries and interior predictions.
 query=np.vstack([q[held],.37*q[1:5],np.zeros((1,4))])
 values=model.evaluate(query,second=True);rows=[]
 for step in (2e-4,1e-4):
  err={k:0. for k in ('force_first','hessian_first','response_first','force_second','hessian_second','response_second','energy_lowering_first')}
  for i in range(4):
   dq=np.eye(4)[i]*scale*step;plus=model.evaluate(query+dq);minus=model.evaluate(query-dq)
   for field in ('force','hessian','response','energy_lowering'):
    numeric=(plus[field]-minus[field])/(2*scale[i]*step)
    err[field+'_first']=max(err[field+'_first'],float(np.max(abs(numeric-values[field+'_first'][...,i]))))
    if field!='energy_lowering':
     numeric=(plus[field+'_first']-minus[field+'_first'])/(2*scale[i]*step)
     err[field+'_second']=max(err[field+'_second'],float(np.max(abs(numeric-values[field+'_second'][...,i]))))
  rows.append(dict(step_scaled=step,absolute_errors=err))
 mirror=model.evaluate(-query);parity=model.bath_parity
 replay=HermiteQuadraticBath.from_dict(model.to_dict()).evaluate(query)
 source=model.evaluate(q);actual=-np.linalg.solve(z['H'],z['g'][...,None])[...,0]
 dr=source['response']-actual
 cartesian=np.einsum('pab,pb->pa',z['tangents_A_per_q'][:,:,4:],dr)
 origin=model.evaluate(np.zeros((1,4)),second=True)
 result=dict(schema='matrix.benchmark.hermite_bath_audit.v1',model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_sha256=hashlib.sha256((out/'bath_source_polynomial.npz').read_bytes()).hexdigest(),selection=report['selection'],derivative_audits=rows,minimum_H_eigenvalue=float(np.linalg.eigvalsh(values['hessian']).min()),origin_force_max=float(np.max(abs(origin['force']))),origin_H_source_max_error=float(np.max(abs(origin['hessian'][0]-z['H'][0]))),origin_force_first_source_max_error=float(np.max(abs(origin['force_first'][0]-z['dg'][0]))),serialization_replay_max_error=max(float(np.max(abs(replay[k]-values[k]))) for k in replay),force_reflection_max_error=float(np.max(abs(mirror['force']-values['force']*parity))),response_reflection_max_error=float(np.max(abs(mirror['response']-values['response']*parity))),H_reflection_max_error=float(np.max(abs(mirror['hessian']-values['hessian']*parity[:,None]*parity[None,:]))),reserved_linearized_Cartesian_response_error_A=float(np.max(abs(cartesian[held]))),response_error_policy='Cartesian diagnostic uses source tangent, not a finite reoptimized geometry',new_QM=0,protocol_id='dvr-sparse-analytic-fit.v1',scope='Numerical consistency audit of analytic interpolation; does not override source qualification gates')
 result['origin_force_second_source_max_error']=float(np.max(abs(origin['force_second'][0]-z['source_cubic_cm'][4:,:4,:4])))
 result['origin_H_first_source_max_error']=float(np.max(abs(origin['hessian_first'][0]-z['source_cubic_cm'][4:,4:,:4])))
 convergence=all(rows[1]['absolute_errors'][k]<1e-8 or rows[0]['absolute_errors'][k]>3*rows[1]['absolute_errors'][k] for k in rows[0]['absolute_errors'])
 result['analytic_derivatives_qualified']=bool(convergence and result['minimum_H_eigenvalue']>0 and result['origin_H_source_max_error']<1e-7 and result['origin_force_first_source_max_error']<1e-7 and result['origin_force_second_source_max_error']<1e-7 and result['origin_H_first_source_max_error']<1e-7 and result['response_reflection_max_error']<1e-7 and result['serialization_replay_max_error']==0)
 (out/('hermite_bath_audit'+tag+'.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
 if not result['analytic_derivatives_qualified']:raise ValueError('Scientific derivative audit failed')

if __name__=='__main__':main()
