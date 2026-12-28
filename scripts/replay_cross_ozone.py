"""Unmodified Cross notebook functions on the same stationary PES1 reference."""
import argparse,ast,ctypes,hashlib,itertools,json,time,math
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.constants import h,c,hbar,u,k
from full_metric_benchmark_common import require_compute_host

p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();host=require_compute_host()
source=a.source.resolve(); eq=np.load(a.output/'reference_derivatives.npz')['equilibrium']
context=dict(np=np,la=la,itertools=itertools,product=itertools.product,m=math,h=h,c=c,hbar=hbar,u=u,k=k)
exec((source/'cross/Conversions_Epimetheus.py').read_text(),context)
wanted={'Key_and_Pos','Hess_CART','Hess_MWC','eigval_eigvec','UMW','displace_vec_and_val','cubic_CART','quartic_CART','sigma_ij','deltaETOSH_ij','coord_triatomic'}
tree=ast.parse((source/'cross/EpiPan_Functions.py').read_text());tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
exec(compile(tree,'Cross_unmodified_notebook_functions','exec'),context)
lib=ctypes.CDLL(str(source/'published.so'));D=ctypes.c_double;lib.value_c.argtypes=[ctypes.POINTER(D),D,D,D]
calls=[];stage=['harmonic'];cache={}
def pes(key,pos,molecule):
 q=np.array([key[1],key[2],key[4]],dtype=np.float64);record=tuple(q)
 calls.append((stage[0],record))
 if record not in cache:
  v=D();lib.value_c(ctypes.byref(v),*q);cache[record]=v.value/219474.624
 return cache[record]
f=context;xyz=f['coord_triatomic'](float(np.rad2deg(eq[2])),float(eq[0]),float(eq[1]));key,pos=f['Key_and_Pos'](xyz)
masses=np.repeat(15.99491461957*u*context['kg_to_me'],3)
t=time.perf_counter();hess=f['Hess_CART'](key,pos,pes,['O']*3);weighted=f['Hess_MWC'](hess,key,masses);e,vec,*_=f['eigval_eigvec'](weighted);unweighted=f['UMW'](vec,masses,key);vectors,values=f['displace_vec_and_val'](e,unweighted)
stage[0]='cubic';cub=f['cubic_CART'](key,pos,vectors,values,pes,['O']*3)
stage[0]='quartic';qua=f['quartic_CART'](key,pos,vectors,values,pes,['O']*3)
sigma=f['sigma_ij'](values,cub);fund=f['deltaETOSH_ij'](values,cub,qua,sigma)
report=dict(host=host,geometry=eq.tolist(),mass_amu=15.99491461957,harmonic_cm=(np.sqrt(values)*context['hartree_to_wn']).tolist(),
 fundamentals_cm=np.asarray(fund).tolist(),seconds=time.perf_counter()-t,energy_invocations=len(calls),unique_energy_points=len(cache),
 stage_invocations={s:sum(x[0]==s for x in calls) for s in ['harmonic','cubic','quartic']},
 source='unmodified public Cross notebook functions; native energy adapter only; same PES1 and stationary geometry',
 source_sha256=hashlib.sha256((source/'cross/EpiPan_Functions.py').read_bytes()).hexdigest())
(a.output/'cross_replay.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
