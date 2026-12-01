"""Independent cold-SCF energy and analytic-gradient differences for AH nu10a."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.stda import grimme_xtb_stda
O=Path(__file__).parent;f=np.load(O/'analytic_hessian.npz');s=json.loads((O/'summary.json').read_text());y=f['coordinates_bohr'];k=s['b1g_mode']-1;v=f['Q']@f['eigenvectors'][:,k];norm=np.linalg.norm(v);v/=norm;expected=float(np.linalg.eigvalsh(f['F1'])[k]/norm**2)
def evaluate(y):
 calc=GFN2Calculator(['C']*4+['N']*2+['H']*4,scf_energy_tolerance_hartree=1e-14,scf_wavefunction_tolerance_electron=1e-12,scf_mixer_tolerance=1e-12,maximum_scf_iterations=1200)
 g=calc.evaluate(y/1.8897261254578281,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False);x=grimme_xtb_stda(g.orbital_state,roots=20,spectral_range_ev=30.);h=calc.closed_shell_stda_hessian(g.orbital_state,excited=x,root=0,spectral_range_ev=30.);grad=g.gradient_hartree_per_bohr+h.excitation_gradient_hartree_per_bohr
 return float(g.energy_hartree+x.excitation_energies_hartree[0]),grad.ravel()
e0,gr=evaluate(y);records=[]
for step in (.012,.006,.003,.0015):
 ep,gp=evaluate(y+step*v.reshape(10,3));em,gm=evaluate(y-step*v.reshape(10,3));energyfd=(ep+em-2*e0)/step**2;gradientfd=float(v@(gp-gm)/(2*step));row=dict(step_bohr=step,analytic=expected,energy_fd=energyfd,gradient_fd=gradientfd,energy_error=abs(energyfd-expected),gradient_error=abs(gradientfd-expected));records.append(row);print(json.dumps(row),flush=True)
report=dict(scope='Independent fresh calculator at every point; tighter SCF tolerances, raw native S1 root 1, fixed B1g Cartesian direction',center_energy_hartree=e0,center_gradient_max=float(np.max(abs(gr))),previous_center_energy_difference=e0-s['total_energy_hartree'],checks=records,passed=records[-1]['gradient_error']<2e-5 and min(a['energy_error'] for a in records)<2e-5)
(O/'independent_curvature.json').write_text(json.dumps(report,indent=2)+'\n');assert report['passed'],report
