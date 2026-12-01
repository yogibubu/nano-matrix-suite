"""Native analytic TDA Hessian at the unoptimized, fixed B3LYP S1 geometry."""
from pathlib import Path
import os,sys,json
import numpy as np
from scipy.linalg import null_space
ROOT=Path(os.environ['NANOMATRIX_SOURCE']);sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.stda import grimme_xtb_stda
from matrix_gfn2.tda_two_photon import _cartesian_basis_functions
from matrix_gfn2.basis import contracted_overlap
from matrix_apoc.state import ExcitedState,transition_density_overlap
O=Path(__file__).parent;inp=np.load(O/'input.npz');y=inp['coordinates_bohr'];yref=inp['reference_coordinates_bohr'];mass=inp['masses_amu'];M=np.repeat(mass,3);atoms=['C']*4+['N']*2+['H']*4;BOHR=1.8897261254578281;factor=5140.487143715828
# User request: calculator defaults; no tighter SCF or geometry convergence settings.
calc=GFN2Calculator(atoms)
def make(y):
 g=calc.evaluate(y/BOHR,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False);ex=grimme_xtb_stda(g.orbital_state,roots=20,spectral_range_ev=30.);assert ex.converged;return g,ex
gref,eref=make(yref);ref=gref.orbital_state;u=eref.amplitudes[0];dref=ExcitedState(1,np.einsum('pi,i,qi->pq',ref.coefficients[:,eref.occupied_orbitals],u,ref.coefficients[:,eref.virtual_orbitals]));orbref=_cartesian_basis_functions(ref)
g,ex=make(y);st=g.orbital_state;orb=_cartesian_basis_functions(st);cross=ref.basis.spherical_to_cartesian.T@np.array([[contracted_overlap(i,j) for j in orb] for i in orbref])@st.basis.spherical_to_cartesian;scores=[]
for k,u in enumerate(ex.amplitudes):
 d=ExcitedState(k+1,np.einsum('pi,i,qi->pq',st.coefficients[:,ex.occupied_orbitals],u,st.coefficients[:,ex.virtual_orbitals]));scores.append(transition_density_overlap(dref,d,cross,overlap_reference=ref.overlap,overlap_candidate=st.overlap)[0])
root=int(np.argmax(scores));assert scores[root]>.8,(root,scores);h=calc.closed_shell_stda_hessian(st,excited=ex,root=root,spectral_range_ev=30.);grad=g.gradient_hartree_per_bohr+h.excitation_gradient_hartree_per_bohr
v=inp['dft_nu10a_cartesian'].ravel();rayleigh=float(v@h.matvec(v));direct=float(np.sign(rayleigh)*np.sqrt(abs(rayleigh))*factor);print('DIRECT',direct,'gradient',np.max(abs(grad)),'root',root+1,'overlap',scores[root],flush=True)
center=np.average(y,axis=0,weights=mass);rigid=[]
for axis in np.eye(3):rigid.extend([np.tile(axis,10)*np.sqrt(M),np.cross(np.tile(axis,(10,1)),y-center).ravel()*np.sqrt(M)])
Q=null_space(np.array(rigid))/np.sqrt(M)[:,None];cols=[]
for k in range(24):
 cols.append(Q.T@h.matvec(Q[:,k]));print('HESSIAN',k+1,flush=True)
raw=np.column_stack(cols);F=(raw+raw.T)/2;ev,L=np.linalg.eigh(F);w=np.sign(ev)*np.sqrt(abs(ev))*factor;overlap=abs((np.sqrt(M)*v)@(np.sqrt(M)[:,None]*(Q@L)));order=np.argsort(overlap)[::-1];candidate=[dict(mode=int(k+1),curvature_frequency_cm=float(w[k]),overlap=float(overlap[k]),squared_overlap=float(overlap[k]**2)) for k in order[:5]]
np.savez_compressed(O/'hessian.npz',coordinates_bohr=y,Q=Q,F=F,raw_F=raw,frequencies_cm=w,eigenvectors=L,gradient=grad,dft_direction=v)
r=dict(scope='Fixed B3LYP minimum geometry, no native reoptimization; frequencies are curvature diagnostics at a nonstationary point of the native model',calculator_settings='GFN2Calculator defaults; no tighter convergence requested',derivative_route=h.derivative_route,root=root+1,state_overlap=float(scores[root]),state_score_margin=float(scores[root]-max(np.delete(scores,root))),native_gradient_max=float(np.max(abs(grad))),dft_frequency_cm=376.286944,native_same_direction_curvature_cm=direct,native_eigenmode_candidates=candidate,positive_modes=int(sum(ev>0)),raw_reciprocity=float(np.max(abs(raw-raw.T))),configuration_space_equal_to_native_reference=bool(np.array_equal(ex.occupied_orbitals,eref.occupied_orbitals) and np.array_equal(ex.virtual_orbitals,eref.virtual_orbitals) and ex.primary_count==eref.primary_count),all_curvature_frequencies_cm=w.tolist())
(O/'summary.json').write_text(json.dumps(r,indent=2)+'\n');print('COMPLETE',json.dumps(r),flush=True)
