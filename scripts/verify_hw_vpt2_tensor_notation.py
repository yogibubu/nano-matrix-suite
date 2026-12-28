"""Check SI VPT2 tensor polynomials against the existing ordered-q,p owner.

Bounded algebra check only, n=1,2,3; no molecular field or solver changes.
"""
from pathlib import Path
from itertools import product,permutations
import argparse,json,hashlib,inspect
import numpy as np
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.normal_rovib import curvilinear_normal_operators
from matrix_trinity.reduced_transition_polynomials import _hamiltonian_coefficients,_property_coefficients,_put


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();host=require_compute_host();rng=np.random.default_rng(20261122);checks=[]
 def sym(t):
  orders=list(permutations(range(t.ndim)))
  return sum(t.transpose(x) for x in orders)/len(orders)
 for n in (1,2,3):
  w=np.arange(n)*173.+800.;f3=sym(rng.normal(size=(n,)*3));f4=sym(rng.normal(size=(n,)*4));g0=np.diag(np.r_[w,[1.4,.9,.7]])
  g1=rng.normal(size=(n+3,n+3,n));g1=(g1+g1.swapaxes(0,1))/2
  g2=rng.normal(size=(n+3,n+3,n,n));g2=(g2+g2.swapaxes(0,1))/2;g2=(g2+g2.swapaxes(2,3))/2
  dd=[rng.normal(size=3),rng.normal(size=(3,n)),np.array([sym(rng.normal(size=(n,n))) for _ in range(3)]),np.array([sym(rng.normal(size=(n,)*3)) for _ in range(3)])]
  scalar=.037;op=curvilinear_normal_operators(w,f3,f4,(g0,g1,g2),dd,podolsky_cm=scalar,coordinate_id='SI-tensor-check',provenance='independent SI tensor-notation algebra fixture')
  def compare(name,poly,ref):
   values={(tuple(x),tuple(y)):complex(v) for (x,y),v in poly.items()};keys=set(values)|set(ref.terms)
   error=max([abs(values.get(k,0)-ref.terms.get(k,0)) for k in keys]+[0]);checks.append(dict(modes=n,quantity=name,maximum_coefficient_error=float(error)))
   if error>3e-12:raise ValueError((n,name,error))
  c,h=_hamiltonian_coefficients(f3,f4,g1[:n,:n],g2[:n,:n]);zero=(bytes(n),bytes(n));h[zero]=sum(f4[i,i,j,j]/32 for i,j in product(range(n),repeat=2))+sum(g2[i,j,i,j]/16+g2[i,j,j,i]/16+g2[i,i,j,j]/16 for i,j in product(range(n),repeat=2))+scalar
  compare('sigma-rho cubic',c,op.h30);compare('eta-b/quartic and ordered kinetic',h,op.h40)
  eta=f4+g2[:n,:n]+g2[:n,:n].transpose(2,3,0,1);b=f4+2*g2[:n,:n]+4*g2[:n,:n].transpose(0,2,1,3)
  error=float(np.max(abs((3*sym(eta)-sym(b))/2-f4)));checks.append(dict(modes=n,quantity='quartic recovered from eta,b',maximum_coefficient_error=error));assert error<3e-12
  for axis in range(3):
   cc={};bb={}
   for i,j in product(range(n),repeat=2):_put(cc,n,.5j*g1[i,n+axis,j],(('R',i),('Q',j)))
   for i,j,k in product(range(n),repeat=3):
    value=1j*g2[i,n+axis,j,k]/(4*np.sqrt(2));_put(bb,n,value,(('R',i),('Q',j),('Q',k)))
    if j==k:_put(bb,n,value,(('R',i),))
   compare(f'C21 axis {axis}',cc,op.c21[axis]);compare(f'direct H31 axis {axis}',bb,op.c31_bare[axis])
  for order in (1,2):
   for aa,bb in product(range(3),repeat=2):
    rr={}
    for ids in product(range(n),repeat=order):
     value=(g1[(n+aa,n+bb)+ids]/(2*np.sqrt(2)) if order==1 else g2[(n+aa,n+bb)+ids]/8)
     _put(rr,n,value,tuple(('Q',i) for i in ids))
     if order==2 and ids[0]==ids[1]:_put(rr,n,value,())
    compare(f'rotational derivative {order}, {aa}{bb}',rr,op.rotational_orders[order][3*aa+bb])
  dp=_property_coefficients(*dd[1:],momentum=False)
  for grade in range(3):
   for axis in range(3):
    poly={k:v[axis] for k,v in dp[grade].items()}
    if grade==0:poly[zero]=dd[0][axis]
    compare(f'property grade {grade}, axis {axis}',poly,op.dipole_orders[grade][axis])
 report=dict(host=host,scope='tensor notation and explicit polynomial inputs only; no molecular recomputation',passed=True,new_electronic_jobs=0,new_molecular_contractions=0,checks=checks,maximum_error=max(x['maximum_coefficient_error'] for x in checks),source_sha256={str(Path(x)):hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in (inspect.getfile(curvilinear_normal_operators),inspect.getfile(_hamiltonian_coefficients),__file__)})
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),maximum_error=report['maximum_error'])))
if __name__=='__main__':main()
