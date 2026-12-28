"""Replay the archived selected models with their unchanged algebraic owners."""
from pathlib import Path
import json,sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
from matrix_pdvci.vp2td_input import load_reference
from matrix_pdvci.algebraic import PDVCI
from scipy.optimize import linear_sum_assignment
report=json.loads((root/'formamide_comparison.json').read_text())
cases=[('harmonic_coupling',root/'complete_reference.npz',root/'coupled_baseline_solution.npz',report['selected_history'])]
if 'mixed_refinement' in report:
 cases.append(('essential_mixed_coupling',root/'mixed_refinement/complete_reference.npz',root/'mixed_refinement/mixed_refinement_solution.npz',report['mixed_refinement']['history']))
if '--convergence-controls' in sys.argv:
 for n in range(3,8):
  record=json.loads((root/f'mixed_refinement/mixed_refinement_Q{n}.json').read_text())
  cases.append((f'mixed_quanta_{n}',root/'mixed_refinement/complete_reference.npz',root/f'mixed_refinement/control_Q{n}.npz',record['history']))
checks={}
for label,reference_path,solution_path,history in cases:
 reference,provenance=load_reference(reference_path,use_native=False)
 z=np.load(solution_path)
 solver=PDVCI(reference,tuple(map(tuple,z['states'])),max_states=len(z['states']))
 result=solver.solve(roots=len(z['states']),matrix_free=False)
 # Equivalent root orderings and arbitrary eigenvector phases do not change observables.
 tracked=z['tracked_vectors']if 'tracked_vectors'in z else z['vectors'][:,z['tracked_roots']]
 _,roots=linear_sum_assignment(-abs(tracked.conj().T@result.vectors)**2)
 gaps=result.energies_cm[roots]-result.energies_cm[roots[0]]
 mu=np.stack([result.transition_moments(f'mu{k}')for k in range(3)])
 strength=16.194107547*gaps*np.sum(abs(mu[:,roots[0],roots])**2,axis=0)
 saved=history[-1]
 check=dict(maximum_frequency_difference_cm=float(max(abs(gaps-np.array(saved['origins_cm'])))),
  maximum_intensity_difference_km_mol=float(max(abs(strength-np.array(saved['intensities_km_mol'])))),
  external_state_sums=result.diagnostics['external_state_sums'],protected_diagonal_modes=list(reference.protected_stretch_modes))
 assert check['maximum_frequency_difference_cm']<1e-7
 assert check['maximum_intensity_difference_km_mol']<1e-7
 assert check['external_state_sums']==0
 checks[label]=check
 print(label,json.dumps(check),flush=True)
 del reference,solver,result,z
(root/'replay_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
