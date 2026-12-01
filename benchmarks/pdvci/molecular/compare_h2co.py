"""Same finite H2CO Hamiltonian and dipole: selected PDVCI versus full VCI.

Exact projected HO integrals are formed in a padded primitive basis. The saved
Eckart metric expansion is included through G'', with ordered p q p terms.
This is a solver comparison on the acquired field, not an external validation.
"""
import bootstrap  # noqa: F401 -- source-tree package paths
import argparse
import json
from collections import Counter, defaultdict
from itertools import product
from math import factorial
from pathlib import Path
from time import perf_counter
import numpy as np
from matrix_pdvci.basis import harmonic_mode, ContractedModeBasis
from matrix_pdvci.operators import ProductOperator, ProductTerm
from matrix_pdvci.curvilinear import CurvilinearMetricExpansion, curvilinear_metric_terms
from matrix_pdvci.selection import DressedSelectionSettings, solve_dressed_selected_vci
from matrix_pdvci.effective import second_order_effective_property
from matrix_pdvci.symmetry import block_eigh
from h2co_symmetry import symmetry

HERE = Path(__file__).resolve().parent


def polynomial(tensor):
    grouped = defaultdict(float)
    degree = tensor.ndim
    for indices in np.ndindex(tensor.shape):
        factors = tuple((i, 'q'+str(power)) for i, power in sorted(Counter(indices).items()))
        grouped[factors] += float(tensor[indices])/factorial(degree)
    return [ProductTerm(c, factors) for factors, c in grouped.items() if c != 0]


def model(cap):
    data = np.load(HERE/'h2co_common_field.npz')
    modes = []
    for i, frequency in enumerate(data['frequencies_cm']):
        primitive = harmonic_mode(frequency, label=f'q{i+1}', active_size=cap+5,
                                  virtual_size=cap+5)
        modes.append(ContractedModeBasis(label=primitive.label, basis_kind='projected-HO',
            energies_cm=primitive.energies_cm[:cap+1], active_size=cap+1, virtual_size=cap+1,
            primitive_dimension=cap+5,
            operators={k:v[:cap+1,:cap+1] for k,v in primitive.operators.items()},
            metadata={'frequency_cm':float(frequency), 'padding':4}))
    modes = tuple(modes)
    terms = [ProductTerm(1., ((i,'h1d_cm'),)) for i in range(6)]
    terms += polynomial(data['f3_cm']) + polynomial(data['f4_cm'])
    metric = CurvilinearMetricExpansion(np.zeros((6,6)), data['g1_cm'], data['g2_cm'])
    terms += list(curvilinear_metric_terms(modes,metric,residual_only=False))
    terms += [ProductTerm(float(data['pseudopotential_cm']), ())]
    merged = defaultdict(complex)
    for term in terms:
        merged[term.factors] += term.coefficient
    h = ProductOperator(modes, tuple(ProductTerm(c,f) for f,c in merged.items() if c != 0))
    props = tuple(ProductOperator(modes, tuple(polynomial(data['dipole_first'][a])+
        polynomial(data['dipole_second'][a])+polynomial(data['dipole_third'][a]))) for a in range(3))
    states = tuple(sorted((s for s in product(range(cap+1),repeat=6) if sum(s)<=cap),
        key=lambda s:(sum(m.energies_cm[n] for m,n in zip(modes,s)),s)))
    return h,props,states


def run(cap, *, energy_score=1e-3, wave_score=1e-7, strength_score=1e-8, batch=16):
    h,props,states=model(cap)
    sym,characters,symmetry_provenance=symmetry(np.load(HERE/'h2co_common_field.npz'),cap)
    labels=sym.labels(states)
    t=perf_counter()
    hs,hres=sym.project(h.sparse_matrix(states),labels)
    projected=[sym.project(p.sparse_matrix(states),labels,char,property_component=True) for p,char in zip(props,sym.property_characters)]
    ps=[p for p,_ in projected]
    assembly=perf_counter()-t
    roots=12
    t=perf_counter(); energies,vectors,sectors=block_eigh(hs,labels); energies=energies[:roots]; vectors=vectors[:,:roots]; sectors=sectors[:roots]; full_time=perf_counter()-t
    reference=sum(abs(vectors.conj().T@(p@vectors))**2 for p in ps)
    t=perf_counter()
    result=solve_dressed_selected_vci(h,states,states[:24],
        settings=DressedSelectionSettings(roots=roots,maximum_iterations=120,promotion_batch=batch,
            energy_score_threshold_cm=energy_score,wavefunction_weight_threshold=wave_score,
            property_strength_threshold=strength_score,workers=4),selection_properties=props,symmetry=sym)
    elapsed=perf_counter()-t
    c=result.variational_eigenvectors
    strength=sum(abs(c.conj().T@second_order_effective_property(p,result.wave_operator)@c)**2 for p in ps)
    rows=[]
    for mode in range(6):
        state=tuple(int(i==mode) for i in range(6)); index=states.index(state)
        root=int(np.argmax(abs(vectors[index,:])**2))
        rows.append(dict(mode=mode+1,root=root,harmonic_cm=float(h.modes[mode].metadata['frequency_cm']),
            full_vci_cm=float(energies[root]-energies[0]),
            pdvci_cm=float(result.energies_cm[root]-result.energies_cm[0]),
            full_strength_au=float(reference[0,root]),pdvci_strength_au=float(strength[0,root]),
            assignment_weight=float(abs(vectors[index,root])**2)))
    report=dict(cap=cap,dimension=len(states),selected=len(result.variational_indices),
        converged=result.converged,
        selection_thresholds=dict(energy_score_cm=energy_score,wave_weight=wave_score,strength_au=strength_score),
        resonance_promotions=sum(len(i.resonance_promoted_states) for i in result.iterations),
        iterations=len(result.iterations),promotion_batch=batch,
        mode_irreps=characters,symmetry_provenance=symmetry_provenance,
        block_sizes={str(label):labels.count(label) for label in sorted(set(labels))},
        selected_block_sizes={str(label):sum(labels[i]==label for i in result.variational_indices) for label in sorted(set(labels))},
        symmetry_residuals=result.symmetry_residuals,root_symmetries=result.root_symmetries,assembly_seconds=assembly,full_diagonalization_seconds=full_time,
        pdvci_total_seconds=elapsed,hamiltonian_terms=len(h.terms),
        max_energy_error_cm=float(max(abs(result.energies_cm-energies))),
        max_strength_error_au=float(np.max(abs(reference-strength))),fundamentals=rows,
        reference_energies_cm=energies.tolist(),reference_strengths_au=reference.tolist(),
        pdvci_strengths_au=strength.tolist(),
        scope='Same finite quartic PES, Eckart G through second derivative and cubic dipole; single-mode acquisition coverage')
    (HERE/f'h2co_symmetry_q{cap}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list)},indent=2),flush=True)
    print(json.dumps(rows,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cap',type=int,default=4)
    parser.add_argument('--batch',type=int,default=16)
    args=parser.parse_args(); run(args.cap,batch=args.batch)
