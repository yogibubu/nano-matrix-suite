"""Standard-setting native curvature cuts, no geometry optimization or tighter SCF."""
from pathlib import Path
import sys,os,json,numpy as np
ROOT=Path(os.environ['NANOMATRIX_SOURCE']);sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.stda import grimme_xtb_stda
from matrix_gfn2.tda_two_photon import _cartesian_basis_functions
from matrix_gfn2.basis import contracted_overlap
from matrix_apoc.state import ExcitedState,transition_density_overlap
O=Path(__file__).parent;f=np.load(O/'input.npz');atoms=['C']*4+['N']*2+['H']*4;M=np.repeat(f['masses_amu'],3);v=f['dft_nu10a_cartesian'].ravel();v/=np.linalg.norm(v);mass_direction=float(v@(M*v));factor=5140.487143715828
reference={}
def evaluate(y):
 calc=GFN2Calculator(atoms)
 ground=calc.evaluate(y/1.8897261254578281,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False);st=ground.orbital_state;ex=grimme_xtb_stda(st,roots=20,spectral_range_ev=30.);assert ex.converged
 tdms=[ExcitedState(k+1,np.einsum('pi,i,qi->pq',st.coefficients[:,ex.occupied_orbitals],u,st.coefficients[:,ex.virtual_orbitals])) for k,u in enumerate(ex.amplitudes)]
 if not reference:
  reference.update(state=st,d=tdms[0],orb=_cartesian_basis_functions(st));scores=np.eye(1,len(tdms))[0]
 else:
  ref=reference['state'];orb=_cartesian_basis_functions(st);cross=ref.basis.spherical_to_cartesian.T@np.array([[contracted_overlap(i,j) for j in orb] for i in reference['orb']])@st.basis.spherical_to_cartesian;scores=np.array([transition_density_overlap(reference['d'],d,cross,overlap_reference=ref.overlap,overlap_candidate=st.overlap)[0] for d in tdms])
 root=int(np.argmax(scores));assert scores[root]>.8,(root,scores)
 # Only the first response is evaluated. No mixed derivative/analytic Hessian is requested.
 h=calc.closed_shell_stda_hessian(st,excited=ex,root=root,spectral_range_ev=30.)
 gradient=ground.gradient_hartree_per_bohr+h.excitation_gradient_hartree_per_bohr
 return float(ground.energy_hartree+ex.excitation_energies_hartree[root]),gradient.ravel(),dict(root=root+1,overlap=float(scores[root]),gradient_max=float(np.max(abs(gradient))))
result=dict(scope='Fixed-coordinate directional curvature comparison, calculator defaults; numerical central differences of analytic gradients, not full analytic Hessians or physical harmonic frequencies at nonstationary points',settings='GFN2Calculator defaults; fresh calculator per point; no optimization',mass_direction_amu=mass_direction,geometries={})
for label,key in [('native_minimum','reference_coordinates_bohr'),('b3lyp_minimum','coordinates_bohr')]:
 y=f[key];e0,g0,diag=evaluate(y);checks=[]
 for step in (.02,.01,.005):
  ep,gp,dp=evaluate(y+step*v.reshape(10,3));em,gm,dm=evaluate(y-step*v.reshape(10,3));kg=float(v@(gp-gm)/(2*step));ke=float((ep+em-2*e0)/step**2)
  row=dict(step_bohr=step,gradient_curvature_hartree_per_bohr2=kg,energy_curvature_hartree_per_bohr2=ke,curvature_wavenumber_gradient_cm=float(np.sign(kg)*np.sqrt(abs(kg)/mass_direction)*factor),curvature_wavenumber_energy_cm=float(np.sign(ke)*np.sqrt(abs(ke)/mass_direction)*factor),minimum_root_overlap=min(dp['overlap'],dm['overlap']));checks.append(row);print(label,json.dumps(row),flush=True)
 result['geometries'][label]=dict(center=diag,checks=checks);(O/'directional_summary.json').write_text(json.dumps(result,indent=2)+'\n')
print('COMPLETE',flush=True)
