import argparse,ctypes,json,numpy as np,sys
from pathlib import Path
from scipy.linalg import null_space
from scipy.optimize import minimize
ROOT=Path('/example/local-workspace/Documents/git/software/nano-MATRIX/benchmarks/pdvci/molecular/malonaldehyde')
D=ROOT/'results'/'high_level_reference'
J=json.loads((D/'metadata.json').read_text())
ATOMS=[3,7,0,5,1,8,6,4,2]
BOHR=0.529177210903
M=np.array([12,1.007825,12,1.007825,12,1.007825,1.007825,15.9949,15.9949]);SM=np.sqrt(np.repeat(M,3));P=np.array([3*q+c for q in ATOMS for c in range(3)])
parser=argparse.ArgumentParser(description='Relax the published malonaldehyde PES along its TS imaginary mode')
parser.add_argument('--library',type=Path,required=True,help='Compiled library exporting pes_eval_c from the published PES')
args=parser.parse_args()
lib=ctypes.CDLL(str(args.library));fn=lib.pes_eval_c;fn.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,flags='F_CONTIGUOUS'),ctypes.c_int,ctypes.POINTER(ctypes.c_double),np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]
def eval(x,hessian=False):
 z=np.asfortranarray(x[np.argsort(ATOMS)].T/BOHR);e=ctypes.c_double();g=np.zeros(27);h=np.zeros(378);fn(z,0,ctypes.byref(e),g,h);E=e.value;fn(z,2 if hessian else 1,ctypes.byref(e),g,h)
 if hessian:
  H=np.zeros((27,27));k=0
  for i in range(27):
   for j in range(i+1):H[i,j]=H[j,i]=h[k];k+=1
  return E,g.reshape(9,3)[ATOMS].ravel()/BOHR,H[np.ix_(P,P)]
 return E,g.reshape(9,3)[ATOMS].ravel()/BOHR
b=np.array([[float(t) for t in ln.split()[1:]] for ln in (D/'transfer_ts.xyz').read_text().splitlines()[2:]])
a=np.array([[float(t) for t in ln.split()[1:]] for ln in (D/'minimum.xyz').read_text().splitlines()[2:]])
E0,g,H=eval(b,True);t=[]
for v in np.eye(3):t.extend([np.tile(v,(9,1)).reshape(-1)*SM,np.cross(np.tile(v,(9,1)),b).reshape(-1)*SM])
Q=null_space(np.stack(t,axis=1).T);w,U=np.linalg.eigh(Q.T@(H/SM[:,None]/SM[None,:])@Q);V=Q@U
if (V[:,0]@((a-b).ravel()*SM))<0:V[:,0]*=-1
print('TS freq',np.sign(w[0])*5140.487*np.sqrt(abs(w[0])),'min Qim',V[:,0]@((a-b).ravel()*SM))
qgrid=np.round(np.arange(0,1.201,0.05),8);z=np.zeros(20);records=[]
for q in qgrid:
 def obj(z):
  x=b+((V[:,0]*q+V[:,1:]@z)/SM).reshape(9,3);e,g=eval(x);return e,V[:,1:].T@(g/SM)
 res=minimize(obj,z,jac=True,method='BFGS',options={'gtol':1e-7,'maxiter':200});z=res.x
 x=b+((V[:,0]*q+V[:,1:]@z)/SM).reshape(9,3);e,g=eval(x)
 print(f'{q:.2f} {e:.9f} maxgrad {max(abs(res.jac)):.1e} niter {res.nit} success {res.success}',flush=True)
 records.append({'q':float(q),'energy_hartree':float(e),'bath_coordinates':z.tolist(),'bath_gradient_max':float(max(abs(res.jac))),'xyz_angstrom':x.tolist()})
out={'source':J['source'],'method':'CCSD(T)(F12*) fitted PES, 20-mode relaxed TS imaginary coordinate, electronic 1D diagnostic','records':records}
(D/'relaxed_qim_1d.json').write_text(json.dumps(out,indent=2)+'\n')
sys.path.insert(0,str(ROOT));from symmetric_qim_dvr import solve,HARTREE_TO_CM
q=np.array([x['q'] for x in records]);v=np.array([x['energy_hartree'] for x in records]);p=(v-v.min())*HARTREE_TO_CM
rows=[]
for qmax in (0.8,1.0,1.2):
 for n in (600,1200):
  try: rr=solve(q,p,qmax,n);rows.append(rr);print('DVR',qmax,n,rr['splitting_cm'])
  except ValueError as ex:print('skip',qmax,ex)
(D/'relaxed_qim_1d_dvr.json').write_text(json.dumps({'status':'1D electronic diagnostic, omits transverse ZPE and couplings','q':q.tolist(),'potential_cm':p.tolist(),'calculations':rows},indent=2)+'\n')
