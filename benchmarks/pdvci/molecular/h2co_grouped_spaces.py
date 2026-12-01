"""Same-field H2CO test of symmetry, energy-window and single-target spaces."""
import bootstrap  # noqa: F401
import json
from dataclasses import replace
from time import perf_counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from compare_h2co import model, HERE
from h2co_symmetry import symmetry
from matrix_pdvci import (DressedSelectionSettings, GroupedSelectionSettings,
    solve_grouped_selected_vci, grouped_transition_matrix, product_states)
from matrix_pdvci.symmetry import block_eigh
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR


def run():
    h, props, _ = model(8)
    states = product_states(h.modes,use_virtual_space=True,maximum_quanta_per_mode=8,
                            maximum_total_quanta=8,energy_interval_cm=(0.,float('inf')))
    sym,_,provenance=symmetry(np.load(HERE/'h2co_common_field.npz'),8)
    labels=sym.labels(states)
    hs,_=sym.project(h.sparse_matrix(states),labels)
    ps=[sym.project(p.sparse_matrix(states),labels,char,property_component=True)[0]
        for p,char in zip(props,sym.property_characters)]
    e,u,_=block_eigh(hs,labels);e=e[:12];u=u[:,:12]
    gap=e[None,:]-e[:,None]
    strength=sum(abs(u.conj().T@(p@u))**2 for p in ps)
    ir=IR_TRANSITION_FACTOR*np.maximum(gap,0)*strength
    upper=np.triu(np.ones((12,12),bool),1);strong=upper&(ir>=1);weak=upper&~strong
    settings=DressedSelectionSettings(roots=12,maximum_iterations=120,promotion_batch=32,
        energy_score_threshold_cm=.003,wavefunction_weight_threshold=1e-6,
        property_strength_threshold=3e-8,workers=1)
    policies=(GroupedSelectionSettings(),
        GroupedSelectionSettings(grouping='energy',energy_windows_cm=((-100,2000),(2000,5000))),
        GroupedSelectionSettings(grouping='state'))
    rows=[]
    for policy in policies:
        t=perf_counter()
        current=replace(settings,property_strength_threshold=1e-9) if policy.grouping=="state" else settings
        r=solve_grouped_selected_vci(h,states,states[:24],settings=current,
            grouping=policy,selection_properties=props,symmetry=sym)
        wave=r.approximate_wavefunctions
        _,order=linear_sum_assignment(-abs(u.conj().T@wave)**2)
        energy=r.energies_cm[order];gaps=energy[None,:]-energy[:,None]
        moments=[grouped_transition_matrix(p,r,character=c)[np.ix_(order,order)]
                 for p,c in zip(props,sym.property_characters)]
        predicted=IR_TRANSITION_FACTOR*np.maximum(gaps,0)*sum(abs(m)**2 for m in moments)
        error=abs(predicted-ir)
        band=float(np.max(abs(gaps-gap)[upper]))
        relative=float(np.max(error[strong]/ir[strong],initial=0))
        absolute=float(np.max(error[weak],initial=0))
        row=dict(grouping=policy.grouping,property_strength_threshold=current.property_strength_threshold,
            seconds=perf_counter()-t,converged=r.converged,
            windows_cm=policy.energy_windows_cm,merges=r.merges,
            spaces=[dict(targets=s.target_ids,symmetry=s.symmetry_character,
                         selected=len(s.result.variational_indices),iterations=len(s.result.iterations)) for s in r.spaces],
            selected_sum=sum(len(s.result.variational_indices) for s in r.spaces),
            selected_union=len(set(i for s in r.spaces for i in s.result.variational_indices)),
            max_band_error_cm=band,max_significant_ir_relative_error=relative,
            max_weak_ir_absolute_error_km_mol=absolute,
            minimum_squared_root_overlap=float(np.min(abs(u.conj().T@wave[:,order]).diagonal()**2)),
            initial_guard_roots=len(r.target_energies_cm)-len(r.energies_cm),reported_roots=12,
            passes=bool(r.converged and band<=.1 and relative<=.001 and absolute<=.01))
        rows.append(row);print(json.dumps(row),flush=True)
        (HERE/'h2co_grouped_spaces.json').write_text(json.dumps(dict(
            candidate_states=len(states),maximum_quanta_per_mode=8,maximum_total_quanta=8,
            coordinate_system='ESALC-C, complete saved Eckart metric through G double prime',
            symmetry_provenance=provenance,settings=vars(settings),results=rows),indent=2)+'\n')
    assert all(row['passes'] for row in rows)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
