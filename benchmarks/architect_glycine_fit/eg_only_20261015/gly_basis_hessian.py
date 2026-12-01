import numpy as np
from types import SimpleNamespace
from matrix_chem.primitive_coordinates import eval_primitives,primitive_b_matrix
from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative
class Basis:
 def __init__(self,p,f,fac):
  self.p=p;self.f=f;self.fac=fac;self.q0=np.array(f.equilibrium_values);bond={frozenset(t.atoms):i for i,t in enumerate(p) if t.kind=='bond'};fun={x.primitive_type_id:x for x in f.functional_parameters};self.alpha={i:dict(fun[f.primitive_type_ids[i]].parameters)['ALPHA'] for i in bond.values()};self.supports=[]
  for t in p:
   a=t.atoms;edges=[a] if t.kind=='bond' else list(zip(a[:-1],a[1:])) if t.kind=='dihedral' else [(a[0],a[1]),(a[1],a[2])] if t.kind=='angle' else [(a[0],z) for z in a[1:]]
   self.supports.append({bond[frozenset(e)] for e in edges})
 def value(self,x):
  q=eval_primitives(self.p,x);B=primitive_b_matrix(self.p,x);dim=len(q);nf=len(self.fac);BP=np.zeros((dim,x.size,x.size))
  for i,t in enumerate(self.p):
   obj=SimpleNamespace(function={'bond':'R','angle':'A','dihedral':'D','out_of_plane':'U'}[t.kind],atoms=tuple(k+1 for k in t.atoms))
   for a,b,z in analytic_basic_primitive_second_derivative(obj,x).entries:BP[i,a,b]=z
  ev=np.zeros(nf);eg=np.zeros((nf,dim));eh=np.zeros((nf,dim,dim))
  for k,fac in enumerate(self.fac):
   v=[];d=[];h=[];indices=[]
   for i,form,power,n in fac:
    z=q[i]-self.q0[i]
    if form=='native':
     if self.p[i].kind=='bond':a=self.alpha[i];e=np.exp(-a*z);v0=-np.expm1(-a*z)/a;d0=e;h0=-a*e
     elif self.p[i].kind=='angle':sn=np.sin(self.q0[i]);v0=(np.cos(self.q0[i])-np.cos(q[i]))/sn;d0=np.sin(q[i])/sn;h0=np.cos(q[i])/sn
     else:v0=np.sin(z);d0=np.cos(z);h0=-np.sin(z)
    elif form=='inverse_distance':a=self.q0[i]**2;v0=a*(1/self.q0[i]-1/q[i]);d0=a/q[i]**2;h0=-2*a/q[i]**3
    elif form=='sin':v0=np.sin(n*z);d0=n*np.cos(n*z);h0=-n*n*v0
    elif form=='one_minus_cos':v0=1-np.cos(n*z);d0=n*np.sin(n*z);h0=n*n*np.cos(n*z)
    elif form=='jet_cos':v0=np.cos(n*z)-1+n*n*(1-np.cos(z));d0=-n*np.sin(n*z)+n*n*np.sin(z);h0=-n*n*np.cos(n*z)+n*n*np.cos(z)
    elif form=='jet_sin':v0=np.sin(n*z)-n*np.sin(z);d0=n*(np.cos(n*z)-np.cos(z));h0=-n*n*np.sin(n*z)+n*np.sin(z)
    else:raise ValueError(form)
    v.append(v0**power);d.append(power*v0**(power-1)*d0);h.append(power*v0**(power-1)*h0+(power*(power-1)*v0**(power-2)*d0*d0 if power>1 else 0));indices.append(i)
   val=np.prod(v);gq=np.zeros(dim);hq=np.zeros((dim,dim))
   for j,i in enumerate(indices):
    rest=np.prod([vv for l,vv in enumerate(v) if l!=j]);gq[i]+=d[j]*rest;hq[i,i]+=h[j]*rest
    for l,m in enumerate(indices):
     if j!=l:hq[i,m]+=d[j]*d[l]*np.prod([vv for z,vv in enumerate(v) if z!=j and z!=l])
   sup=set().union(*(self.supports[i] for i in indices));log=0.;lg=np.zeros(dim);lh=np.zeros(dim)
   for i in sup:a=self.alpha[i];z=q[i]-self.q0[i];log-=(a*z)**4;lg[i]=-4*a**4*z**3;lh[i]=-12*a**4*z*z
   sw=np.exp(log);ev[k]=sw*val;eg[k]=sw*(gq+val*lg);eh[k]=sw*(hq+np.outer(lg,gq)+np.outer(gq,lg)+val*(np.outer(lg,lg)+np.diag(lh)))
  gc=eg@B;hc=np.einsum('ia,kij,jb->kab',B,eh,B,optimize=True)+np.einsum('ki,iab->kab',eg,BP,optimize=True)
  return ev,gc.T,hc.transpose(1,2,0)
