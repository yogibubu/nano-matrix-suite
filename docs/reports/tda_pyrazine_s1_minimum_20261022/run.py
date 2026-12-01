"""Tracked native S1 relaxation and full analytic Hessian at its endpoint."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import null_space
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.stda import grimme_xtb_stda
from matrix_gfn2.tda_two_photon import _cartesian_basis_functions
from matrix_gfn2.basis import contracted_overlap
from matrix_apoc.state import ExcitedState,transition_density_overlap
O=Path(__file__).parent;REF=ROOT/'docs/reports/tda_vh_case_audit_20261022/pyrazine/vacuum';f=np.load(REF/'root_1.npz');y0=f['coordinates_bohr'];atoms=['C']*4+['N']*2+['H']*4;mass=np.array([12.]*4+[14.00307400443]*2+[1.00782503223]*4);M=np.repeat(mass,3);BOHR=1.8897261254578281
calc=GFN2Calculator(atoms,scf_energy_tolerance_hartree=1e-12,scf_wavefunction_tolerance_electron=1e-10,scf_mixer_tolerance=1e-10,maximum_scf_iterations=800)
def tdms(st,ex):
 return [ExcitedState(k+1,np.einsum('pi,i,qi->pq',st.coefficients[:,ex.occupied_orbitals],u,st.coefficients[:,ex.virtual_orbitals])) for k,u in enumerate(ex.amplitudes)]
g0=calc.evaluate(y0/BOHR,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False);s0=g0.orbital_state;x0=grimme_xtb_stda(s0,roots=20,spectral_range_ev=30.);d0=tdms(s0,x0)[0];orb0=_cartesian_basis_functions(s0)
def score(st,ex):
 orb=_cartesian_basis_functions(st);cross=s0.basis.spherical_to_cartesian.T@np.array([[contracted_overlap(i,j) for j in orb] for i in orb0])@st.basis.spherical_to_cartesian
 return np.array([transition_density_overlap(d0,d,cross,overlap_reference=s0.overlap,overlap_candidate=st.overlap)[0] for d in tdms(st,ex)])
e,L=np.linalg.eigh(f['F1']);ag=[]
for k in range(24):
 v=(f['Q']@L[:,k]).reshape(10,3);characters=[]
 for signs in ([-1,1,-1],[1,-1,-1],[-1,-1,-1]):
  signs=np.array(signs);perm=np.argmin(np.linalg.norm(y0[:,None]-y0[None]*signs,axis=2),axis=1);characters.append(float(np.sum(mass[:,None]*v*v[perm]*signs)))
 if np.allclose(characters,[1,1,1],atol=1e-8):ag.append(k)
assert len(ag)==5
B=f['Q']@L[:,ag]/np.sqrt(e[ag])[None,:];trajectory=json.loads((O/'trajectory.json').read_text()) if (O/'minimum.npz').exists() and (O/'trajectory.json').exists() else [];cache={}
def evaluate(y,derivatives=True):
 ground=calc.evaluate(y/BOHR,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False);st=ground.orbital_state;ex=grimme_xtb_stda(st,roots=20,spectral_range_ev=30.);scores=score(st,ex);root=int(np.argmax(scores));overlap=float(scores[root]);margin=float(scores[root]-np.max(np.delete(scores,root)));assert overlap>.9 and margin>.5,(scores,root)
 assert np.array_equal(ex.occupied_orbitals,x0.occupied_orbitals) and np.array_equal(ex.virtual_orbitals,x0.virtual_orbitals) and ex.primary_count==x0.primary_count
 energy=float(ground.energy_hartree+ex.excitation_energies_hartree[root])
 if not derivatives:return energy,overlap
 h=calc.closed_shell_stda_hessian(st,excited=ex,root=root,spectral_range_ev=30.);grad=ground.gradient_hartree_per_bohr+h.excitation_gradient_hartree_per_bohr
 return energy,grad,h,dict(root=root+1,overlap=overlap,margin=margin,gap_ev=float(ex.excitation_energies_hartree[root]*27.211386245988),gradient_max=float(np.max(abs(grad))))
def objective(x):
 y=y0+(B@x).reshape(10,3);energy,grad,h,diag=evaluate(y);trajectory.append(dict(evaluation=len(trajectory)+1,energy_hartree=energy,**diag));print('OPT',json.dumps(trajectory[-1]),flush=True);(O/'trajectory.json').write_text(json.dumps(trajectory,indent=2)+'\n');cache.update(x=x.copy(),y=y,energy=energy,grad=grad,h=h,diag=diag)
 return energy,B.T@grad.ravel()
if (O/'minimum.npz').exists():x=np.load(O/'minimum.npz')['optimization_coordinates'];objective(x);success=True;message='resumed endpoint';nit=0
else:
 opt=minimize(objective,np.zeros(5),jac=True,method='BFGS',options=dict(gtol=1e-8,maxiter=80));x=opt.x;objective(x);success=bool(opt.success);message=str(opt.message);nit=opt.nit
assert cache['diag']['gradient_max']<2e-7,cache['diag']
y=cache['y'];np.savez_compressed(O/'minimum.npz',coordinates_bohr=y,gradient=cache['grad'],optimization_coordinates=x)
(O/'minimum.xyz').write_text('10\nNative S1 stationary geometry; vacuum\n'+''.join(f'{a} {r[0]/BOHR:.12f} {r[1]/BOHR:.12f} {r[2]/BOHR:.12f}\n' for a,r in zip(atoms,y)))
center=np.average(y,axis=0,weights=mass);rigid=[]
for axis in np.eye(3):
 rigid.extend([np.tile(axis,10)*np.sqrt(M),np.cross(np.tile(axis,(10,1)),y-center).ravel()*np.sqrt(M)])
Q=null_space(np.array(rigid))/np.sqrt(M)[:,None];h=cache['h'];cols=[]
for k in range(24):
 cols.append(Q.T@h.matvec(Q[:,k]));print('HESSIAN',k+1,flush=True)
raw=np.column_stack(cols);F=(raw+raw.T)/2;e,V=np.linalg.eigh(F);factor=float(np.mean(np.load(ROOT/'docs/reports/tda_vh_comparisons_20261022/vacuum/raw_VH/model.npz')['wf']/np.sqrt(np.linalg.eigvalsh(f['F1']))));w=np.sign(e)*np.sqrt(abs(e))*factor
modes=[];b1g=None
for k in range(24):
 v=(Q@V[:,k]).reshape(10,3);ch=[]
 for signs in ([-1,1,-1],[1,-1,-1],[-1,-1,-1]):
  signs=np.array(signs);perm=np.argmin(np.linalg.norm(y[:,None]-y[None]*signs,axis=2),axis=1);assert np.max(np.linalg.norm(y-y[perm]*signs,axis=1))<1e-6;ch.append(float(np.sum(mass[:,None]*v*v[perm]*signs)))
 sym={(1,1):'A',(1,-1):'B1',(-1,1):'B2',(-1,-1):'B3'}[tuple(1 if c>0 else -1 for c in ch[:2])]+('g' if ch[2]>0 else 'u');modes.append(dict(mode=k+1,frequency_cm=float(w[k]),symmetry=sym,characters=ch))
 if sym=='B1g':b1g=k
np.savez_compressed(O/'analytic_hessian.npz',Q=Q,F1=F,raw_F1=raw,frequencies_cm=w,eigenvectors=V,coordinates_bohr=y)
assert b1g is not None
v=Q@V[:,b1g];v/=np.linalg.norm(v);expected=float(v@h.matvec(v));checks=[]
for step in (.006,.003,.0015):
 plus,op=evaluate(y+step*v.reshape(10,3),False);minus,om=evaluate(y-step*v.reshape(10,3),False);fd=(plus+minus-2*cache['energy'])/step**2;checks.append(dict(step_bohr=step,analytic=expected,energy_fd=fd,absolute_error=abs(fd-expected),minimum_overlap=min(op,om)));print('FD',checks[-1],flush=True)
report=dict(scope='Unshifted native S1 vacuum; relaxation restricted to five Ag coordinates and full 24-mode analytic curvature classifies stationary point',optimizer=dict(success=success,message=message,iterations=nit),stationary=cache['diag'],total_energy_hartree=cache['energy'],lowering_from_S0_geometry_ev=(cache['energy']-trajectory[0]['energy_hartree'])*27.211386245988,positive_modes=int(sum(e>0)),raw_reciprocity=float(np.max(abs(raw-raw.T))),modes=modes,b1g_mode=b1g+1,b1g_frequency_cm=float(w[b1g]),energy_difference_checks=checks)
(O/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',json.dumps(report),flush=True)
