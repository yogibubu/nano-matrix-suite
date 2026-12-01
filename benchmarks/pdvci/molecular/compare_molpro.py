"""Native half of the common-surface Molpro control (diagonal kinetic energy).

The main molecular comparison retains Eckart G derivatives. This separate
control fixes VAM=0 and harmonic oscillator modals on both implementations.
"""
import bootstrap  # noqa: F401
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from matrix_pdvci.operators import ProductOperator, ProductTerm
from matrix_pdvci.selection import DressedSelectionSettings, solve_dressed_selected_vci, dressed_transition_matrix
from matrix_pdvci.symmetry import block_eigh
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
from compare_h2co import model
from prepare_molpro import surfaces
from h2co_symmetry import symmetry

HERE=Path(__file__).resolve().parent


def run(cap, selected=False):
    source, _, states=model(cap)
    data, irreps, energy, dipoles=surfaces()
    h=ProductOperator(source.modes,tuple([ProductTerm(1.,((i,'h1d_cm'),)) for i in range(6)]+energy))
    props=tuple(ProductOperator(h.modes,tuple(p)) for p in dipoles)
    sym,_,_=symmetry(data,cap)
    labels=sym.labels(states)
    t=perf_counter()
    hs=h.sparse_matrix(states);ps=[p.sparse_matrix(states) for p in props]
    e,u,sectors=block_eigh(hs,labels)
    e=e[:12];u=u[:,:12]
    strength=sum(abs(u.conj().T@(p@u))**2 for p in ps)
    full_seconds=perf_counter()-t
    pd=None
    if selected:
        t=perf_counter()
        result=solve_dressed_selected_vci(h,states,states[:24],
            settings=DressedSelectionSettings(roots=12,maximum_iterations=120,promotion_batch=16,
                energy_score_threshold_cm=.003,wavefunction_weight_threshold=1e-6,
                property_strength_threshold=3e-8,workers=4),selection_properties=props,symmetry=sym)
        st=sum(abs(dressed_transition_matrix(p,result,character=c))**2 for p,c in zip(props,sym.property_characters))
        pd=dict(selected=len(result.variational_indices),converged=result.converged,
                seconds=perf_counter()-t,energies_cm=result.energies_cm.tolist(),strengths=st.tolist())
    rows=[]
    for i in range(6):
        index=states.index(tuple(int(j==i) for j in range(6)))
        root=int(np.argmax(abs(u[index])**2))
        gap=e[root]-e[0]
        row=dict(mode=i+1,irrep=irreps[i],root=root,full_vci_cm=float(gap),
                 full_ir_km_mol=float(IR_TRANSITION_FACTOR*gap*strength[0,root]))
        if pd:
            pg=result.energies_cm[root]-result.energies_cm[0]
            row.update(pdvci_cm=float(pg),pdvci_ir_km_mol=float(IR_TRANSITION_FACTOR*pg*st[0,root]))
        rows.append(row)
    return dict(cap=cap,dimension=len(states),full_seconds=full_seconds,full_zpe_cm=float(e[0]),
                fundamentals=rows,pdvci=pd)


if __name__=='__main__':
    report=dict(scope='Shared quartic PES and cubic dipole, VAM=0, symmetry-projected tensors, projected HO basis',
                results=[])
    for cap in (6,8):
        report['results'].append(run(cap,selected=cap==8))
        (HERE/'molpro_native_reference.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report['results'][-1]['fundamentals']),flush=True)
