"""Execute molecular analytic-Hessian qualification on Oracle."""
from pathlib import Path
import sys,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.stda import grimme_xtb_stda,closed_shell_stda_matrix_derivative

OUT=Path(__file__).parent
atoms=['C','O','H','H']
x=np.array([[0.,0.,0.],[1.21,.02,.01],[-.59,.94,.03],[-.59,-.94,-.01]])
calc=GFN2Calculator(atoms,scf_energy_tolerance_hartree=1e-12,
    scf_wavefunction_tolerance_electron=1e-10,scf_mixer_tolerance=1e-10,maximum_scf_iterations=500)
ground=calc.evaluate(x,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False)
state=ground.orbital_state
exc=grimme_xtb_stda(state,roots=20,spectral_range_ev=30.)
print('Native energies',exc.excitation_energies_hartree[:5]*27.211386245988,flush=True)
started=time.perf_counter()
operator=calc.closed_shell_stda_hessian(state,excited=exc,root=0,spectral_range_ev=30.)
v=np.random.default_rng(2811).normal(size=x.shape);v/=np.linalg.norm(v)
action=operator.matvec(v)
print('Analytic action',time.perf_counter()-started,operator.diagnostics,flush=True)
def evaluate_gradient(coords):
    r=calc.evaluate(coords,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False)
    s=r.orbital_state;e=grimme_xtb_stda(s,roots=20,spectral_range_ev=30.)
    ds,_=calc.ground_state_derivative_matrices(s).validated(s)
    response=calc.ground_state_coupled_response(s)
    matrix=closed_shell_stda_matrix_derivative(s,e,ds,response.coefficient_derivative,
        response.orbital_energy_derivative,spectral_range_ev=30.)
    eigen,vec=np.linalg.eigh(matrix.matrix_hartree)
    return r.energy_hartree+eigen[0],r.gradient_hartree_per_bohr+np.einsum('i,abij,j->ab',vec[:,0],matrix.derivative_hartree_per_bohr,vec[:,0])
records=[]
for step in (2e-3,1e-3,5e-4):
    ep,gp=evaluate_gradient(x+step/1.8897261254578281*v)
    em,gm=evaluate_gradient(x-step/1.8897261254578281*v)
    finite=(gp-gm).ravel()/(2*step)
    item=dict(step_bohr=step,maximum_action_error=float(max(abs(finite-action))),
        directional_action=float(v.ravel()@action),directional_finite=float(v.ravel()@finite))
    records.append(item);print(item,flush=True)
result=dict(schema='matrix.tda.molecular_analytic_hessian.v1',molecule='formaldehyde distorted',
    scope='derivative consistency of native Hamiltonian, not positive excitation-energy or spectral accuracy',
    route=operator.derivative_route,diagnostics=operator.diagnostics,finite_difference=records)
(OUT/'derivative.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(OUT/'derivative.npz',coordinates_angstrom=x,direction=v,analytic_action=action)
