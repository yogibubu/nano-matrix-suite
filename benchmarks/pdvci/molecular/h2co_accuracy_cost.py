"""Measured cost at specified band/intensity accuracy on one fixed H2CO field."""
import bootstrap  # noqa: F401
import json
from time import perf_counter
import numpy as np
from compare_h2co import model,HERE
from h2co_symmetry import symmetry
from matrix_pdvci import DressedSelectionSettings,solve_dressed_selected_vci,second_order_effective_property
from matrix_pdvci.symmetry import block_eigh
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR


def run():
    h,props,states=model(8)
    sym,irreps,provenance=symmetry(np.load(HERE/'h2co_common_field.npz'),8)
    labels=sym.labels(states);roots=12
    t=perf_counter()
    hs,_=sym.project(h.sparse_matrix(states),labels)
    ps=[sym.project(p.sparse_matrix(states),labels,c,property_component=True)[0]
        for p,c in zip(props,sym.property_characters)]
    assembly=perf_counter()-t
    t=perf_counter(); e,u,_=block_eigh(hs,labels);e=e[:roots];u=u[:,:roots]
    sf=sum(abs(u.conj().T@(p@u))**2 for p in ps)
    full_seconds=perf_counter()-t
    gap=e[None,:]-e[:,None]
    ir=IR_TRANSITION_FACTOR*np.maximum(gap,0)*sf
    upper=np.triu(np.ones((roots,roots),bool),1)
    significant=upper&(ir>=1.)
    weak=upper&~significant
    results=[]
    tight_hot_lines=[]
    for name,energy,wave,strength in [('loose',.03,1e-4,1e-6),('medium',.01,1e-5,1e-7),('tight',.003,1e-6,3e-8)]:
        settings=DressedSelectionSettings(roots=roots,maximum_iterations=120,promotion_batch=32,
            energy_score_threshold_cm=energy,wavefunction_weight_threshold=wave,
            property_strength_threshold=strength,workers=4)
        t=perf_counter(); r=solve_dressed_selected_vci(h,states,states[:24],settings=settings,
            selection_properties=props,symmetry=sym);elapsed=perf_counter()-t
        c=r.variational_eigenvectors
        s=sum(abs(c.conj().T@second_order_effective_property(p,r.wave_operator)@c)**2 for p in ps)
        gaps=r.energies_cm[None,:]-r.energies_cm[:,None]
        predicted=IR_TRANSITION_FACTOR*np.maximum(gaps,0)*s
        error=abs(predicted-ir)
        band=float(np.max(abs(gaps-gap)[upper]))
        relative=float(np.max(error[significant]/ir[significant],initial=0))
        absolute=float(np.max(error[weak],initial=0))
        row=dict(name=name,selected=len(r.variational_indices),seconds=elapsed,converged=r.converged,
            energy_score_cm=energy,wave_weight=wave,strength_score_au=strength,
            resonance_promotions=sum(len(it.resonance_promoted_states) for it in r.iterations),
            max_band_error_cm=band,max_significant_ir_relative_error=relative,
            max_weak_ir_absolute_error_km_mol=absolute,
            passes=bool(r.converged and band<=.1 and relative<=.001 and absolute<=.01))
        if name=='tight':
            hot=sorted(((i,j) for i in range(1,roots) for j in range(i+1,roots)),
                       key=lambda pair:ir[pair],reverse=True)[:5]
            tight_hot_lines=[dict(lower_root=i,upper_root=j,
                full_band_cm=float(gap[i,j]),pdvci_band_cm=float(gaps[i,j]),
                full_ir_km_mol=float(ir[i,j]),pdvci_ir_km_mol=float(predicted[i,j]))
                for i,j in hot]
        results.append(row);print(json.dumps(row),flush=True)
    report=dict(scope='12 lowest roots and all upward transitions, including hot lines; identical finite 3003-state field',
        candidate_states=len(states),symmetry_provenance=provenance,assembly_seconds=assembly,
        full_vci_diagonalization_and_properties_seconds=full_seconds,
        criteria=dict(band_error_cm=.1,significant_ir_minimum_km_mol=1.,significant_ir_relative_error=.001,
        weak_ir_absolute_error_km_mol=.01),results=results,
        strongest_hot_lines=tight_hot_lines)
    passed=[row for row in results if row['passes']]
    report['least_expensive_passing']=min(passed,key=lambda row:row['seconds'])['name'] if passed else None
    (HERE/'h2co_accuracy_cost.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':run()
