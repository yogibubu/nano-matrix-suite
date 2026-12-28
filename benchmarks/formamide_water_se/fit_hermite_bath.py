"""Finite-source transverse Hermite residual comparison; remote numerics only."""
from pathlib import Path
import itertools,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.hermite_field import fit_hermite_residual_field
from matrix_dvr.hermite_bath import HermiteQuadraticBath,residual_field_from_dict
from matrix_dvr.hermite_features import fit_gaussian_polynomial_field


def main():
 if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
  raise RuntimeError('Scientific numerical work must run remotely')
 out=ROOT/'analytic_4D';basis=os.environ.get('IA_HERMITE_COORDINATES','native')
 z=np.load(out/('bath_source_periodic.npz' if basis=='angular' else 'bath_source_polynomial.npz'))
 q=z['q'];g=z['g'];dg=z['dg'];H=z['H'];parity=z['bath_parity'];d=4;nb=17
 train=~z['validation']&~z['reference'];held=z['validation'];scale=np.max(abs(q[train]),axis=0)
 u=q/scale;eye=np.eye(d,dtype=int);zero=np.zeros(d,int)
 orders=[zero,*eye];jets=[p for p in itertools.product(range(3),repeat=d) if sum(p)<=2]
 linear=dg[0]*scale
 if basis=='angular':
  reference_model=json.loads((out/'bath_model_periodic_rcond0.001.json').read_text())['model']
  Q=np.asarray(reference_model['force_quadratic'])*scale[None,:,None]*scale[None,None,:]
  hfirst=np.einsum('bci,ik->bck',z['source_cubic_cm'][4:,4:,:4],np.linalg.inv(z['theta_first'][0]))
 else:
  Q=z['source_cubic_cm'][4:,:4,:4]*scale[None,:,None]*scale[None,None,:]
  hfirst=z['source_cubic_cm'][4:,4:,:4]
 base=u@linear.T+.5*np.einsum('ni,bij,nj->nb',u,Q,u)
 basefirst=linear+np.einsum('bij,nj->nbi',Q,u)
 obs=np.stack([g-base,*[(dg*scale-basefirst)[:,:,i] for i in range(d)]])
 whiten=os.environ.get('IA_HERMITE_WHITEN','0')=='1';Lref=np.linalg.cholesky(H[0])
 W=np.linalg.solve(Lref,H);W=np.linalg.solve(Lref,W.swapaxes(1,2)).swapaxes(1,2)
 hkind=os.environ.get('IA_HERMITE_HESSIAN','cholesky')
 if hkind in ('log','precision') and not whiten:raise ValueError('Matrix log/precision requires reference whitening')
 L0=np.eye(nb) if whiten else Lref;sourceH=W if whiten else H
 if hkind=='precision':sourceH=np.linalg.inv(sourceH)
 Ls=np.linalg.cholesky(sourceH);tri=list(zip(*np.tril_indices(nb)))
 if hkind=='log':
  if not whiten:raise ValueError('Log representation requires reference whitening')
  eig,vec=np.linalg.eigh(sourceH);logH=np.einsum('nij,nj,nkj->nik',vec,np.log(eig),vec)
  target=np.column_stack([logH[:,i,j] for i,j in tri])
 else:target=np.column_stack([np.log(Ls[:,i,j]/L0[i,i]) if i==j else (Ls[:,i,j]-L0[i,j])/np.sqrt(L0[i,i]*L0[j,j]) for i,j in tri])
 anchor=np.zeros((len(tri),d))
 for k in range(d):
  hp=hfirst[:,:,k]*scale[k]
  if whiten:
   hp=np.linalg.solve(Lref,hp);hp=np.linalg.solve(Lref,hp.T).T
  if hkind=='precision':hp=-hp
  a=np.linalg.solve(L0,hp);a=np.linalg.solve(L0,a.T).T;P=np.tril(a);P[np.diag_indices(nb)]*=.5;lp=L0@P
  for c,(i,j) in enumerate(tri):anchor[c,k]=hp[i,j] if hkind=='log' else lp[i,j]/L0[i,i] if i==j else lp[i,j]/np.sqrt(L0[i,i]*L0[j,j])
 hbase=u@anchor.T;hres=target-hbase;hparity=np.array([parity[i]*parity[j] for i,j in tri])
 actual=-np.linalg.solve(H,g[...,None])[...,0];lower=.5*np.einsum('ni,ni->n',g,actual)
 forcefits=[];hfits=[]
 # Fixed finite model comparison, never electronic acquisition.
 interaction_orders=[int(v) for v in os.environ.get('IA_HERMITE_INTERACTIONS','0').split(',')]
 derivative_weight=float(os.environ.get('IA_HERMITE_DERIVATIVE_WEIGHT','.2'))
 fitter=fit_gaussian_polynomial_field if os.environ.get('IA_HERMITE_FEATURES','0')=='1' else fit_hermite_residual_field
 for interaction,ell,ridge in itertools.product(interaction_orders,[.4,.8,1.,1.5,3.,5.],[1e-10,1e-6,.001]):
  pred=base.copy();models={};audits={}
  for sign in (1,-1):
   ids=np.flatnonzero(parity==sign)
   model,audit=fitter(u[train],orders,obs[:,train][:,:,ids],lengthscales=np.full(d,ell),relative_ridge=ridge,parity=sign,zero_jet_orders=jets,derivative_weights=[1.,*([derivative_weight]*d)],interaction_order=interaction)
   pred[:,ids]+=model.evaluate(u);models[str(sign)]=model.to_dict();audits[str(sign)]=audit
  forcefits.append(dict(ell=ell,ridge=ridge,interaction=interaction,pred=pred,models=models,audits=audits))
  fields=hbase.copy();hm={}
  for sign in (1,-1):
   ids=np.flatnonzero(hparity==sign)
   model,audit=fitter(u[train],[zero],hres[None,train][:,:,ids],lengthscales=np.full(d,ell),relative_ridge=ridge,parity=sign,zero_jet_orders=[zero,*eye],interaction_order=interaction)
   fields[:,ids]+=model.evaluate(u);hm[str(sign)]=model.to_dict()
  L=np.broadcast_to(L0,Ls.shape).copy()
  for k,(i,j) in enumerate(tri):
   if i==j:L[:,i,j]*=np.exp(fields[:,k])
   else:L[:,i,j]+=np.sqrt(L0[i,i]*L0[j,j])*fields[:,k]
  if hkind=='log':
   logfit=np.zeros_like(H)
   for c,(i,j) in enumerate(tri):logfit[:,i,j]=fields[:,c];logfit[:,j,i]=fields[:,c]
   eig,vec=np.linalg.eigh(logfit);core=np.einsum('nij,nj,nkj->nik',vec,np.exp(eig),vec)
  else:core=L@L.swapaxes(1,2)
  if hkind=='precision':core=np.linalg.inv(core)
  hp=Lref@core@Lref.T if whiten else core
  relative=np.linalg.norm(hp[held]-H[held],axis=(1,2))/np.linalg.norm(H[held],axis=(1,2))
  hfits.append(dict(ell=ell,ridge=ridge,interaction=interaction,pred=hp,models=hm,H_relative=float(max(relative))))
 if os.environ.get('IA_HERMITE_H_POLYNOMIAL','0')=='1':
  if hkind!='log':raise ValueError('Polynomial matrix fields are declared in the log representation')
  for degree,ridge in itertools.product([2,3,4,6],[1e-10,1e-6,.001]):
   fields=hbase.copy();hm={}
   for sign in (1,-1):
    ids=np.flatnonzero(hparity==sign)
    model,audit=fit_gaussian_polynomial_field(u[train],[zero],hres[None,train][:,:,ids],lengthscales=np.ones(d),relative_ridge=ridge,parity=sign,zero_jet_orders=[zero,*eye],degree=degree,gaussian_envelope=False,maximum_interaction_degree=2)
    fields[:,ids]+=model.evaluate(u);hm[str(sign)]=model.to_dict()
   logfit=np.zeros_like(H)
   for c,(i,j) in enumerate(tri):logfit[:,i,j]=fields[:,c];logfit[:,j,i]=fields[:,c]
   eig,vec=np.linalg.eigh(logfit);core=np.einsum('nij,nj,nkj->nik',vec,np.exp(eig),vec);hp=Lref@core@Lref.T
   relative=np.linalg.norm(hp[held]-H[held],axis=(1,2))/np.linalg.norm(H[held],axis=(1,2))
   hfits.append(dict(ell='polynomial_degree_'+str(degree)+'_mixed_max2',ridge=ridge,interaction=0,pred=hp,models=hm,H_relative=float(max(relative))))
 rows=[];best=None
 for f,h in itertools.product(forcefits,hfits):
  b=-np.linalg.solve(h['pred'],f['pred'][...,None])[...,0];en=.5*np.einsum('ni,ni->n',f['pred'],b);err=en-lower
  r=dict(force_interaction_order=f['interaction'],H_interaction_order=h['interaction'],derivative_weight=derivative_weight,force_length=f['ell'],force_ridge=f['ridge'],H_length=h['ell'],H_ridge=h['ridge'],validation_lowering_errors_cm=err[held].tolist(),validation_lowering_max_cm=float(max(abs(err[held]))),validation_response_max_native=float(np.max(abs((b-actual)[held]))),validation_Hessian_relative_Frobenius_max=h['H_relative'],training_lowering_RMS_cm=float(np.sqrt(np.mean(err[train]**2))))
  r['qualified']=bool(r['validation_lowering_max_cm']<=2 and r['validation_response_max_native']<=.02 and h['H_relative']<=.05)
  score=max(r['validation_lowering_max_cm']/2,r['validation_response_max_native']/.02,h['H_relative']/.05)
  rows.append(r)
  if best is None or score<best[0]:best=(score,r,f,h)
 score,r,f,h=best
 payload=dict(schema='matrix.benchmark.hermite_bath_fit.v1',coordinates=basis,hessian_representation=hkind,qualified=r['qualified'],selection=r,candidates=rows,force_residuals=f['models'],cholesky_residuals=h['models'],scale=scale.tolist(),force_linear_scaled=linear.tolist(),force_quadratic_scaled=Q.tolist(),reference_cholesky=L0.tolist(),left_factor=(Lref if whiten else np.eye(nb)).tolist(),cholesky_linear_scaled=anchor.tolist(),bath_parity=parity.tolist(),new_QM=0,source_points=12,training=10,held_out=2,coordinate_policy='Unchanged native chart, finite sampled domain; Gaussian residual over anchored baseline; no global asymptote asserted')
 bf=-np.linalg.solve(H,f['pred'][...,None])[...,0];ef=.5*np.einsum('ni,ni->n',f['pred'],bf)-lower
 bh=-np.linalg.solve(h['pred'],g[...,None])[...,0];eh=.5*np.einsum('ni,ni->n',g,bh)-lower
 payload['error_decomposition']=dict(force_only_lowering_error_cm=ef[held].tolist(),Hessian_only_lowering_error_cm=eh[held].tolist(),force_only_response_error=float(np.max(abs((bf-actual)[held]))),Hessian_only_response_error=float(np.max(abs((bh-actual)[held]))))
 tag=os.environ.get('IA_HERMITE_TAG','')
 model=HermiteQuadraticBath(scale,linear,Q,L0,Lref if whiten else np.eye(nb),anchor,parity,
     {k:residual_field_from_dict(v) for k,v in f['models'].items()},
     {k:residual_field_from_dict(v) for k,v in h['models'].items()},hkind)
 replay=model.evaluate(q)
 discrepancy=max(float(np.max(abs(replay['force']-f['pred']))),float(np.max(abs(replay['hessian']-h['pred']))))
 if discrepancy>1e-7:raise ValueError('General bath replay disagrees with fitting owner: '+str(discrepancy))
 payload['general_model_replay_max_error']=discrepancy
 (out/('hermite_bath_model'+tag+'.json')).write_text(json.dumps(model.to_dict(),indent=2)+'\n')
 (out/('hermite_bath_comparison'+tag+'.json')).write_text(json.dumps(payload,indent=2)+'\n')
 print('SELECTED',json.dumps(r),flush=True)
 print('ERROR_DECOMPOSITION',json.dumps(payload['error_decomposition']),flush=True)
 for row in sorted(rows,key=lambda r:r['validation_lowering_max_cm'])[:5]:print('LOWERING',json.dumps(row),flush=True)

if __name__=='__main__':main()
