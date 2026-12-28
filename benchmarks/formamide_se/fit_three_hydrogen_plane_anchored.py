"""Hierarchical analytic 3D fit retaining the qualified 2D plane and its jets.

V(x,y,z)=V2D(x,y)+g_z(x,y)z+H_zz(x,y)z²/2+z³ R(x,y,z).
The third coordinate is the independent HCO-dominated odd normal amplitude.
Every coefficient is fitted to the same approved electronic data, never MW.
"""
import json,os,traceback
import numpy as np
from scipy.optimize import least_squares
from fit_three_hydrogen_surface import ROOT,BASE,OUT,CM,save,all_powers,orders_up_to_two,design,basis
from fit_exponential_surface import ExponentialPotential
from hermite_kernel import HermiteKernelResidual
from refine_three_hydrogen_surface import status

class PlaneAnchoredPotential:
 def __init__(self,model):
  self.model=model;self.plane=ExponentialPotential(model['plane_model']);self.residual=HermiteKernelResidual.from_dict(model['plane_residual'])
 def field(self,name,q,a,b):
  f=self.model[name];return design(q,f['powers'],np.array(f['scale']),(a,b))@f['coefficients']
 def evaluate(self,q,order=(0,0,0)):
  q=np.asarray(q);a,b,c=order;z=q[:,2];xy=q[:,:2];g=self.field('g_z_model',xy,a,b);h=self.field('H_zz_model',xy,a,b)
  if c==0:v=self.plane.ev(q[:,0],q[:,1],dx=a,dy=b)+self.residual.evaluate(xy,(a,b))+g*z+.5*h*z*z
  elif c==1:v=g+h*z
  elif c==2:v=h
  else:raise ValueError('At most two derivatives required')
  orders=orders_up_to_two(3);k=orders.index(tuple(order));v+=basis(q,self.model['powers'],np.array(self.model['scale']),self.model['exponential_parameters'])[k]@self.model['coefficients_cm'];return v

def fit_plane_field(x,y,derivatives,anchor,parity,weight):
 orders=[(0,0),(1,0),(0,1)] if derivatives is not None else [(0,0)];target=np.array([y] if derivatives is None else [y,*derivatives.T]);base=np.array([design(x,anchor['powers'],np.ones(2),o)@anchor['coefficients'] for o in orders]);scale=np.max(abs(x),axis=0);candidates=[];groups={}
 for i,p in enumerate(x):groups.setdefault(min(tuple(p),tuple(-p)),[]).append(i)
 for degree in ((3,5,7,9) if parity else (2,4,6,8)):
  powers=all_powers(2,degree,parity=parity,minimum=3 if parity else 2);mat=np.array([design(x,powers,scale,o) for o in orders]);factor=np.array([.2**sum(o) for o in orders]);A=(mat*factor[:,None,None]*weight[None,:,None]).reshape(-1,len(powers));Y=((target-base)*factor[:,None]*weight[None,:]).reshape(-1);coef,_,rank,_=np.linalg.lstsq(A,Y,rcond=1e-12);cv=np.zeros(len(x));valid=rank==len(powers)
  for ids in groups.values():
   keep=np.ones(len(x),bool);keep[ids]=False;AA=(mat[:,keep]*factor[:,None,None]*weight[None,keep,None]).reshape(-1,len(powers));yy=((target-base)[:,keep]*factor[:,None]*weight[None,keep]).reshape(-1);cc,_,r,_=np.linalg.lstsq(AA,yy,rcond=1e-12);valid=valid and r==len(powers);cv[ids]=base[0,ids]+mat[0,ids]@cc-y[ids]
  # Incorporate physical origin/linear anchor into the serialized polynomial.
  terms=[*anchor['powers'],*powers];coeff=[*(np.array(anchor['coefficients'])*np.prod(scale**np.array(anchor['powers']),axis=1)),*coef]
  candidates.append(dict(powers=terms,coefficients=[float(v) for v in coeff],scale=scale.tolist(),degree=degree,full_rank=bool(valid),weighted_group_CV_RMS=float(np.sqrt(np.average(cv**2,weights=weight**2)))))
 valid=[v for v in candidates if v['full_rank']]
 if not valid:raise RuntimeError('Plane jet field is not identified')
 return min(valid,key=lambda x:x['weighted_group_CV_RMS'])

def main():
 if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical campaign only')
 z=np.load(BASE/'native_modal_source_3D.npz');q=z['q'];a=z['active_modes'];zero=np.argmin(np.linalg.norm(q,axis=1));E=(z['energy_hartree']-z['energy_hartree'][zero])*CM;g=z['gradient_hartree_per_q'][:,a]*CM;h=z['hessian_hartree_per_q2'][:,a][:,:,a]*CM;Y=np.array([E,*g.T,*[h[:,i,j] for i in range(3) for j in range(i,3)]]);train=~z['validation'];scale=np.max(abs(q),axis=0);weight=1/np.sqrt(1+(E/3000)**2);H=h[zero];plane=json.loads((ROOT/'DVR_NH2/analytic_fit/selected_model.json').read_text());res=json.loads((ROOT/'analytic_BO_refinement/selected_residual.json').read_text())['selected_model'];xy=q[:63,:2]
 gz=fit_plane_field(xy,g[:63,2],h[:63,2,:2],dict(powers=[(1,0),(0,1)],coefficients=H[2,:2]),1,weight[:63]);hh=fit_plane_field(xy,h[:63,2,2],None,dict(powers=[(0,0)],coefficients=[H[2,2]]),0,weight[:63]);template=dict(schema='matrix.dvr.plane_anchored_potential.v1',plane_model=plane,plane_residual=res,g_z_model=gz,H_zz_model=hh,powers=[(0,0,4)],scale=scale.tolist(),coefficients_cm=[0.],exponential_parameters=[0.]*6,DVR_box_q=[[-1.,1.],[-2.,2.],[-2.,2.]],sample_extent_q=scale.tolist());fun=PlaneAnchoredPotential(template);orders=orders_up_to_two(3);baseline=np.array([fun.evaluate(q,o) for o in orders]);factors=np.array([.2**sum(o) for o in orders]);target=(Y-baseline)*factors[:,None]*weight[None,:];candidates=[]
 for degree in (6,8,10):
  powers=[p for p in all_powers(3,degree,minimum=4) if p[2]>=3]
  def solve(alpha,keep=train):
   mats=basis(q,powers,scale,alpha);A=(mats*factors[:,None,None]*weight[None,:,None])[:,keep].reshape(-1,len(powers));yy=target[:,keep].reshape(-1);coef,_,rank,_=np.linalg.lstsq(A,yy,rcond=1e-12);return A@coef-yy,coef,mats,int(rank)
  status('plane_anchored_fit',degree=degree)
  opt=least_squares(lambda x:solve(x)[0],np.zeros(6),bounds=(-5,5),max_nfev=150,ftol=1e-9,xtol=1e-9,gtol=1e-7);_,coef,mats,rank=solve(opt.x);error=baseline+np.einsum('knc,c->kn',mats,coef)-Y;groups={}
  for i,v in enumerate(q):
   if train[i] and v[2]!=0:groups.setdefault(tuple(v),[]).append(i)
  cv=[]
  for ids in groups.values():
   keep=train.copy();keep[ids]=False;oo=least_squares(lambda x:solve(x,keep)[0],opt.x,bounds=(-5,5),max_nfev=40,ftol=1e-7,xtol=1e-7,gtol=1e-6);_,cc,ms,_=solve(oo.x,keep);cv.extend((baseline[0,ids]+ms[0,ids]@cc-Y[0,ids]).tolist())
  model=dict(template,degree=degree,powers=powers,coefficients_cm=coef.tolist(),exponential_parameters=opt.x.tolist(),rank=rank,required_rank=len(powers),offplane_training_CV_RMS_cm=float(np.sqrt(np.mean(np.array(cv)**2))),heldout_energy_errors_cm=error[0,~train].tolist(),heldout_energy_max_cm=float(max(abs(error[0,~train]))),training_energy_RMS_cm=float(np.sqrt(np.mean(error[0,train]**2))),policy_id='dvr-sparse-analytic-fit.v1',new_QM_jobs=0,exact_entire_plane_remainder_E_G_H_zero=True)
  save(OUT/f'plane_anchored_degree{degree}.json',model);candidates.append(model);status('plane_candidate_complete',degree=degree,CV=model['offplane_training_CV_RMS_cm'],heldout=model['heldout_energy_max_cm'],rank=rank)
 valid=[v for v in candidates if v['rank']==v['required_rank']];best=min(valid,key=lambda v:v['offplane_training_CV_RMS_cm']);fun=PlaneAnchoredPotential(best);axes=[np.linspace(-v,v,21) for v in (1.,2.,2.)];mesh=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3);values=fun.evaluate(mesh);origin=np.array([fun.evaluate(np.zeros((1,3)),o)[0] for o in orders]);best.update(qualified_for_DVR=bool(best['heldout_energy_max_cm']<=2 and values.min()>=-1e-3),minimum_on_sampled_box_cm=float(values.min()),reference_jet=origin.tolist());save(OUT/'selected_plane_anchored_potential.json',best);status('plane_anchored_complete',heldout=best['heldout_energy_max_cm'],qualified_for_DVR=best['qualified_for_DVR'],minimum=float(values.min()))
if __name__=='__main__':
 try:main()
 except Exception as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
