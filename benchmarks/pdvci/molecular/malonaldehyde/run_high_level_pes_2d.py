import argparse,ctypes,json,numpy as np
from pathlib import Path
from scipy.linalg import null_space
from scipy.optimize import minimize
ROOT=Path('/example/local-workspace/Documents/git/software/nano-MATRIX/benchmarks/pdvci/molecular/malonaldehyde');D=ROOT/'results/high_level_reference';BOHR=.529177210903;C=5140.487143715055
ORDER=[3,7,0,5,1,8,6,4,2];P=np.array([3*q+c for q in ORDER for c in range(3)]);M=np.array([12,1.007825,12,1.007825,12,1.007825,1.007825,15.9949,15.9949]);SM=np.sqrt(np.repeat(M,3))
parser=argparse.ArgumentParser(description='Acquire a relaxed two-mode surface on the published malonaldehyde PES')
parser.add_argument('--library',type=Path,required=True)
parser.add_argument('--active-mode',type=int,choices=(5,7),default=5)
parser.add_argument('--q-step',type=float,default=.05)
parser.add_argument('--u-step',type=float,default=.1)
parser.add_argument('--u-max',type=float,default=.8)
parser.add_argument('--output',type=Path)
args=parser.parse_args()
lib=ctypes.CDLL(str(args.library));fn=lib.pes_eval_c;fn.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,flags='F_CONTIGUOUS'),ctypes.c_int,ctypes.POINTER(ctypes.c_double),np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]
def eval(x,hessian=False):
 z=np.asfortranarray(x[np.argsort(ORDER)].T/BOHR);e=ctypes.c_double();g=np.zeros(27);h=np.zeros(378);fn(z,0,ctypes.byref(e),g,h);E=e.value;fn(z,2 if hessian else 1,ctypes.byref(e),g,h)
 grad=g.reshape(9,3)[ORDER].ravel()/BOHR
 if not hessian:return E,grad
 H=np.zeros((27,27));k=0
 for i in range(27):
  for j in range(i+1):H[i,j]=H[j,i]=h[k];k+=1
 return E,grad,H[np.ix_(P,P)]
def xyz(n):return np.array([[float(t) for t in ln.split()[1:]] for ln in (D/(n+'.xyz')).read_text().splitlines()[2:]])
b=xyz('transfer_ts');a=xyz('minimum');e,g,H=eval(b,True)
t=[]
for v in np.eye(3):t.extend([np.tile(v,(9,1)).reshape(-1)*SM,np.cross(np.tile(v,(9,1)),b).reshape(-1)*SM])
Q=null_space(np.stack(t,axis=1).T);w,U=np.linalg.eigh(Q.T@(H/SM[:,None]/SM[None,:])@Q);V=Q@U
if V[:,0]@((a-b).ravel()*SM)<0:V[:,0]*=-1
active=args.active_mode-1;inplane=[i for i in range(1,21) if i!=active and np.linalg.norm(V.reshape(9,3,21)[:,2,i])<1e-7]
inactive=[i for i in range(1,21) if i!=active]
print('inplane inactive',inplane,'out of plane',set(inactive)-set(inplane))
path=json.loads((D/'relaxed_qim_1d.json').read_text())['records'];path={round(x['q'],5):x for x in path}
qs=np.round(np.arange(0,1.2+args.q_step/2,args.q_step),5);us=np.round(np.arange(-args.u_max,args.u_max+args.u_step/2,args.u_step),5)
rows=[]
for q in qs:
 z0=np.array(path[round(float(q),5)]['bath_coordinates']);center=z0[active-1];row=[]
 for u in us:
  z=z0.copy();z[active-1]=center+u
  def obj(v):
   z[np.array(inplane)-1]=v;x=b+((V[:,0]*q+V[:,1:]@z)/SM).reshape(9,3);E,g=eval(x);return E,V[:,inplane].T@(g/SM)
  res=minimize(obj,z[np.array(inplane)-1],jac=True,method='BFGS',options={'gtol':1e-7,'maxiter':200});z[np.array(inplane)-1]=res.x
  x=b+((V[:,0]*q+V[:,1:]@z)/SM).reshape(9,3);E,g,H=eval(x,True);h=V[:,inactive].T@H@V[:,inactive]/SM[:,None] if False else V[:,inactive].T@(H/SM[:,None]/SM[None,:])@V[:,inactive]
  ev=np.linalg.eigvalsh(h);unstable=int(np.sum(ev < -1e-6));zpe=.5*C*np.sum(np.sqrt(np.maximum(ev,0))) if not unstable else None
  row.append({'q':float(q),'u':float(u),'energy_hartree':float(E),'inactive_zpe_cm':None if zpe is None else float(zpe),'inactive_negative_modes':unstable,'inactive_lowest_frequency_cm':float(np.sign(ev[0])*C*np.sqrt(abs(ev[0]))),'bath_coordinates':z.tolist(),'max_bath_gradient':float(np.max(abs(res.jac))),'optimized':bool(res.success)})
 rows+=row
 print(f'q={q:.1f} center={center:.3f} unstable={sum(x["inactive_negative_modes"]>0 for x in row)} maxgrad={max(x["max_bath_gradient"] for x in row):.1e} energy range={[round(x["energy_hartree"],4) for x in (row[0],row[-1])]}',flush=True)
(args.output or D/f'transverse_mode{args.active_mode}_probe.json').write_text(json.dumps({'q':qs.tolist(),'u':us.tolist(),'active_ts_mode':args.active_mode,'records':rows},indent=2)+'\n')
