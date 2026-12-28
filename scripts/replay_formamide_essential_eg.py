"""Replay the acquired subset, its costs and target blocks from bundled data."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import linear_sum_assignment
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r/'src'));d=r/'essential_eg'
from matrix_architect.reduced_internal_protocol import run_essential_gradient_protocol
from matrix_pdvci import load_mode_archive
from matrix_pdvci.vp2td_input import load_reference
from matrix_pdvci.product_algebraic import product_coordinate_terms,update_product_reference,_product_resonance_split
from matrix_pdvci.algebraic import PDVCI
request=json.loads((d/'keymaker_request.json').read_text());field=run_essential_gradient_protocol(request)
expected=json.loads((d/'selected_couplings.json').read_text());got={tuple(tuple(x)for x in t['factors']):t['coefficient']for t in field['potential']['terms']}
coefficient_error=max(abs(got[tuple(tuple(x)for x in t['word'])]-t['coefficient_hartree'])for t in expected['coefficients'])
assert coefficient_error<1e-11
cost=json.loads((d/'cost_comparison.json').read_text());old_cost=json.loads((r/'acquisition_cost_audit.json').read_text())
cpu=sum(x['cpu_seconds']for x in cost['new_jobs']['rows'])+old_cost['shared_harmonic_hessian']['cpu_seconds']+old_cost['harmonic_anharmonic_baseline_acquisition']['cpu_seconds']
assert abs(cpu-cost['mechanical_acquisition_cpu_seconds']['essential'])<1e-8
base,_=load_reference(r/'complete_reference.npz',use_native=False)
modes=tuple(load_mode_archive(r/p)for p in('LAM1_domain_N192.npz','LAM2_N384.npz','LAM3_N512.npz'))
raw=json.loads((d/'acquired_operator_terms.json').read_text());w=base.frequencies_cm
first=product_coordinate_terms(w,modes,raw['first']);second=product_coordinate_terms(w,modes,raw['second'])
diagonal=product_coordinate_terms(w,modes,raw['diagonal_first']);_,d1=_product_resonance_split(diagonal,w,base.local_energies_cm,base.resonance_window_cm)
ref=update_product_reference(base,first,second+first.commutator(d1),defer_properties=True)
checks={}
for k in range(1,13):
 p=d/f'targets/target_{k:02d}';z=np.load(p/'states.npz');record=json.loads((p/'result.json').read_text());last=record['history'][-1]
 solver=PDVCI(ref,tuple(map(tuple,z['states'])),max_states=len(z['states']));res=solver.solve(roots=len(z['states']),matrix_free=False)
 _,roots=linear_sum_assignment(-abs(z['tracked_vectors'].conj().T@res.vectors)**2)
 nu=res.energies_cm[roots]-res.energies_cm[roots[0]]
 mu=np.stack([res.transition_moments(f'mu{i}')for i in range(3)])
 intensity=16.194107547*nu*np.sum(abs(mu[:,roots[0],roots])**2,axis=0)
 a=float(max(abs(nu-last['origins_cm'])));b=float(max(abs(intensity-last['intensities_km_mol'])))
 assert a<1e-7 and b<1e-7 and res.diagnostics['external_state_sums']==0
 checks[str(k)]=dict(frequency_difference_cm=a,intensity_difference_km_mol=b,selected_space_stable=record['selected_converged'])
 print('REPLAY_TARGET',k,a,b,flush=True)
report=dict(coefficient_difference_hartree=coefficient_error,mechanical_cpu_seconds=cpu,targets=checks)
if (d/'controls').exists():
    # Each control uses the same acquired diagonal field, original response
    # surface and saved X. The potential-only increment isolates the 247
    # selected potential coefficients while keeping the baseline kinetics.
    potential_terms=lambda terms:[t for t in terms
        if not any('p' in word for _,word in (*t[1],*t[2]))]
    a=product_coordinate_terms(w,modes,potential_terms(raw['first']))
    b=product_coordinate_terms(w,modes,potential_terms(raw['second']))
    potential_reference=update_product_reference(base,a,b+a.commutator(d1),defer_properties=True)
    controls={}
    for name,reference in (('quadratic',base),('potential',potential_reference),('full_mixed',ref)):
        controls[name]={}
        for k in range(1,13):
            p=d/'controls'/name/f'target_{k:02d}'
            z=np.load(p/'states.npz');record=json.loads((p/'result.json').read_text());last=record['history'][-1]
            solver=PDVCI(reference,tuple(map(tuple,z['states'])),max_states=len(z['states']))
            res=solver.solve(roots=len(z['states']),matrix_free=False)
            _,roots=linear_sum_assignment(-abs(z['tracked_vectors'].conj().T@res.vectors)**2)
            nu=res.energies_cm[roots]-res.energies_cm[roots[0]]
            mu=np.stack([res.transition_moments(f'mu{i}')for i in range(3)])
            intensity=16.194107547*nu*np.sum(abs(mu[:,roots[0],roots])**2,axis=0)
            aerr=float(max(abs(nu-last['origins_cm'])))
            berr=float(max(abs(intensity-last['intensities_km_mol'])))
            assert aerr<1e-7 and berr<1e-7 and res.diagnostics['external_state_sums']==0
            assert record['selected_converged']
            controls[name][str(k)]=dict(frequency_difference_cm=aerr,
                intensity_difference_km_mol=berr,origin_cm=float(nu[-1]),
                intensity_km_mol=float(intensity[-1]),external_state_sums=0)
            print('REPLAY_CONTROL',name,k,aerr,berr,flush=True)
    report['controlled_field_comparisons']=controls
(d/'replay_checks.json').write_text(json.dumps(report,indent=2)+'\n')
