"""Mac Studio: independent TDA-B3LYP/6-31G* stationary-state benchmark."""
from pathlib import Path
import json,platform
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import null_space
from pyscf import gto,dft,tdscf,lib
import pyscf,pyscf.grad.tdrks,pyscf.hessian.rks
lib.num_threads(1)
O=Path(__file__).parent;INPUT=np.load(O/'native_input.npz');atoms=['C']*4+['N']*2+['H']*4;mass=np.array([12.]*4+[14.00307400443]*2+[1.00782503223]*4);M=np.repeat(mass,3);factor=5140.487143715828;BOHR=1.8897261254578281
# Unit-curvature preconditioning of the five fully symmetric coordinates.
yseed=INPUT['coordinates_bohr'];Qseed=INPUT['Q'];e,L=np.linalg.eigh(INPUT['F0']);ag=[]
for k in range(24):
 v=(Qseed@L[:,k]).reshape(10,3);ch=[]
 for s in ([-1,1,-1],[1,-1,-1],[-1,-1,-1]):
  s=np.array(s);perm=np.argmin(np.linalg.norm(yseed[:,None]-yseed[None]*s,axis=2),axis=1);ch.append(np.sum(mass[:,None]*v*v[perm]*s))
 if np.allclose(ch,[1,1,1],atol=1e-8):ag.append(k)
assert len(ag)==5;B=Qseed@L[:,ag]/np.sqrt(e[ag])[None,:]
trajectory=json.loads((O/'trajectory.json').read_text()) if (O/'S0.npz').exists() and (O/'trajectory.json').exists() else [];cached={};anchor={}
def scf(y):
 mol=gto.M(atom=list(zip(atoms,y)),unit='Bohr',basis='6-31g*',symmetry=True,spin=0,charge=0,verbose=0)
 mf=dft.RKS(mol);mf.xc='b3lyp';mf.grids.level=4;mf.conv_tol=1e-12;mf.conv_tol_grad=1e-9;mf.max_cycle=150;mf.max_memory=12000
 mf.kernel();assert mf.converged
 return mf
def tda(mf):
 td=tdscf.TDA(mf);td.nstates=8;td.conv_tol=1e-10;td.max_cycle=150;td.kernel();assert np.all(td.converged)
 return td
def tracking(mf,td):
 if not anchor:return 0,np.ones(len(td.e))
 C=anchor['mf'].mo_coeff.T@gto.intor_cross('int1e_ovlp',anchor['mf'].mol,mf.mol)@mf.mo_coeff;n=anchor['nocc'];ref=anchor['X']
 scores=np.array([abs(2*np.sum(ref*(C[:n,:n]@xy[0]@C[n:,n:].T))) for xy in td.xy]);root=int(np.argmax(scores));assert scores[root]>.85,(td.e,scores)
 return root,scores
def excited(y):
 mf=scf(y);td=tda(mf);root,scores=tracking(mf,td);grad=td.nuc_grad_method().kernel(state=root+1);energy=float(mf.e_tot+td.e[root]);return energy,grad,mf,td,root,scores
for state in ('S0','S1'):
 base=yseed if state=='S0' else np.load(O/'S0.npz')['coordinates_bohr']
 def objective(x):
  y=base+(B@x).reshape(10,3)
  if state=='S0':
   mf=scf(y);energy=float(mf.e_tot);grad=mf.nuc_grad_method().kernel();diag={}
  else:
   energy,grad,mf,td,root,scores=excited(y);diag=dict(root=root+1,gap_ev=float(td.e[root]*27.211386245988),overlap=float(scores[root]),margin=float(scores[root]-np.max(np.delete(scores,root))))
  row=dict(stage=state,evaluation=len(trajectory)+1,total_energy_hartree=energy,gradient_max=float(np.max(abs(grad))),**diag);trajectory.append(row);print('OPT',json.dumps(row),flush=True);(O/'trajectory.json').write_text(json.dumps(trajectory,indent=2)+'\n');cached.update(y=y,mf=mf,energy=energy,gradient=grad)
  if state=='S1':cached.update(td=td,root=root,scores=scores)
  return energy,B.T@grad.ravel()
 if state=='S1':
  mf=scf(base);td=tda(mf);anchor.update(mf=mf,nocc=int(np.count_nonzero(mf.mo_occ)),X=td.xy[0][0]);S=mf.get_ovlp();sv,U=np.linalg.eigh(S);lowdin=(U*np.sqrt(sv))@U.T@mf.mo_coeff;odd=np.array([(lab[2].endswith('p') and lab[3]=='z') or (lab[2].endswith('d') and lab[3] in ('xz','yz')) for lab in mf.mol.ao_labels(fmt=False)]);pi=np.sum(lowdin[odd]**2,axis=0);n=anchor['nocc'];character=[]
  for k,(X,Y) in enumerate(td.xy):
   wt=2*X**2;character.append(dict(root=k+1,gap_ev=float(td.e[k]*27.211386245988),hole_pi_weight=float(np.sum(wt*pi[:n,None])),particle_pi_weight=float(np.sum(wt*pi[None,n:])),dipole_squared=float(np.sum(td.transition_dipole()[k]**2))))
  (O/'reference_states.json').write_text(json.dumps(character,indent=2)+'\n');assert character[0]['hole_pi_weight']<.2 and character[0]['particle_pi_weight']>.8,character
 if (O/(state+'.npz')).exists():
  stored=np.load(O/(state+'.npz'));x=stored['optimization_coordinates'];objective(x);nit=0;message='reused stationary checkpoint'
 else:
  opt=minimize(objective,np.zeros(5),jac=True,method='BFGS',options=dict(gtol=2e-7,maxiter=80));x=opt.x;objective(x);nit=opt.nit;message=str(opt.message)
 assert np.max(abs(cached['gradient']))<1e-6,(state,cached['gradient'],message)
 np.savez_compressed(O/(state+'.npz'),coordinates_bohr=cached['y'],gradient=cached['gradient'],energy_hartree=cached['energy'],optimization_coordinates=x,mo_coeff=cached['mf'].mo_coeff,mo_occ=cached['mf'].mo_occ)
 (O/(state+'.xyz')).write_text('10\n'+state+' B3LYP/6-31G*'+(' TDA' if state=='S1' else '')+' stationary geometry\n'+''.join(f'{a} {r[0]/BOHR:.12f} {r[1]/BOHR:.12f} {r[2]/BOHR:.12f}\n' for a,r in zip(atoms,cached['y'])))
 print('STATIONARY',state,nit,message,flush=True)
y=cached['y'];mf=cached['mf'];td=cached['td'];root=cached['root'];Ecenter=cached['energy'];gcenter=cached['gradient'];center=np.average(y,axis=0,weights=mass);rigid=[]
for a in np.eye(3):rigid.extend([np.tile(a,10)*np.sqrt(M),np.cross(np.tile(a,(10,1)),y-center).ravel()*np.sqrt(M)])
Q=null_space(np.array(rigid))/np.sqrt(M)[:,None]
# Rank-one B1g projector in the full vibrational space (X=normal, Z=N-N).
P=np.zeros((30,30));ops=[]
for sx in (-1,1):
 for sy in (-1,1):
  for sz in (-1,1):
   s=np.array([sx,sy,sz]);perm=np.argmin(np.linalg.norm(y[:,None]-y[None]*s,axis=2),axis=1);op=np.zeros((30,30))
   for a,b in enumerate(perm):op[3*a:3*a+3,3*b:3*b+3]=np.diag(s)
   P+=sx*sz*op/8;ops.append((s,perm,op))
qm=np.sqrt(M)[:,None]*Q;vals,V=np.linalg.eigh(qm.T@P@qm);assert np.sum(vals>.5)==1
v=Q@V[:,-1];v/=np.linalg.norm(v);direction_mass=float(v@(M*v));checks=[]
for step in (.008,.004,.002):
 vals=[]
 for sign in (1,-1):
  energy,grad,_,other,k,scores=excited(y+sign*step*v.reshape(10,3));vals.append((energy,grad.ravel(),float(scores[k])))
 kg=float(v@(vals[0][1]-vals[1][1])/(2*step));ke=float((vals[0][0]+vals[1][0]-2*Ecenter)/step**2)
 checks.append(dict(step_bohr=step,gradient_curvature=kg,energy_curvature=ke,frequency_from_gradient_cm=float(np.sign(kg)*np.sqrt(abs(kg)/direction_mass)*factor),minimum_state_overlap=min(q[2] for q in vals)));print('NU10A',json.dumps(checks[-1]),flush=True);(O/'nu10a.json').write_text(json.dumps(checks,indent=2)+'\n')
# Complete Cartesian Hessian from representative atom columns, expanded by D2h covariance.
fields=[]
for step in (.004,.002):
 H=np.zeros((30,30));covered=np.zeros(30,bool)
 for atom in (0,4,6):
  for component in range(3):
   col=3*atom+component;direction=np.zeros(30);direction[col]=1;pair=[]
   for sign in (1,-1):
    energy,grad,_,other,k,scores=excited(y+sign*step*direction.reshape(10,3));pair.append(grad.ravel())
   column=(pair[0]-pair[1])/(2*step)
   for signs,perm,op in ops:
    target=3*perm[atom]+component;H[:,target]=signs[component]*(op@column);covered[target]=True
   print('HESSIAN',step,atom,component,flush=True);np.savez_compressed(O/'hessian_progress.npz',raw=H,covered=covered,step=step)
 assert np.all(covered);F=Q.T@((H+H.T)/2)@Q;ev,Lf=np.linalg.eigh(F);freq=np.sign(ev)*np.sqrt(abs(ev))*factor
 fields.append(dict(step_bohr=step,positive_modes=int(sum(ev>0)),raw_reciprocity=float(np.max(abs(H-H.T))),frequencies_cm=freq.tolist()))
 np.savez_compressed(O/('hessian_'+str(step)+'.npz'),H=H,F=F,Q=Q,eigenvectors=Lf,frequencies_cm=freq)
 print('HESSIAN_COMPLETE',json.dumps(fields[-1]),flush=True)
report=dict(method='singlet TDA-B3LYP/6-31G*',xc_backend='PySCF libxc B3LYP',grid_level=4,pyscf=pyscf.__version__,host=platform.node(),threads=lib.num_threads(),excited_hessian_route='central differences of analytic TDA total-energy gradients, D2h representative columns, two steps',S1_gradient_max=float(np.max(abs(gcenter))),root=root+1,state_overlap=float(cached['scores'][root]),nu10a=checks,hessian=fields,scope='Independent ab-initio comparison, no posterior correction, excited Hessian numerical, native model unchanged')
(O/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',json.dumps(report),flush=True)
