"""Finite-basis PDVCI/full VCI/MPS-DMRG benchmark; optional quimb required.

Run with single-thread BLAS and PYTHONPATH=packages/matrix-pdvci/src.
No electronic-structure calculation is performed. Dense MPO conversion and
excited-state projectors restrict this diagnostic to small contracted spaces.
"""
from itertools import product
from time import perf_counter
import json
from pathlib import Path
import numpy as np
import quimb.tensor as qtn
from matrix_pdvci.basis import harmonic_mode, contracted_dvr_mode
from matrix_pdvci.archive import save_mode_archive
from matrix_pdvci.operators import ProductOperator, ProductTerm
from matrix_pdvci.selection import solve_dressed_selected_vci, DressedSelectionSettings
from matrix_pdvci.effective import second_order_effective_property


def model(mixed):
    modes = [harmonic_mode(w, label=f'q{i}', active_size=4, virtual_size=4)
             for i, w in enumerate((713., 1031., 1427.))]
    if mixed:
        x = np.linspace(-5., 5., 61)
        dx = x[1]-x[0]
        kinetic = 713./(2*dx*dx)*(2*np.eye(len(x))-np.eye(len(x), k=1)-np.eye(len(x), k=-1))
        modes[0] = contracted_dvr_mode(x, kinetic, 356.5*x*x+8*x**4,
                    label='dvr', active_size=4, virtual_size=4)
    modes = tuple(modes)
    terms = [ProductTerm(1., ((i, 'h1d_cm'),)) for i in range(3)]
    terms += [ProductTerm(9., ((i, 'q3'),)) for i in range(3)]
    terms += [ProductTerm(4., ((i, 'q4'),)) for i in range(3)]
    terms += [ProductTerm(22., ((0, 'q2'), (1, 'q1'))), ProductTerm(16., ((1, 'q1'), (2, 'q1')))]
    if mixed:
        # Ordered metric contributions, with momenta on a non-DVR mode.
        terms += [ProductTerm(2., ((0, 'q1'), (1, 'p_p'))),
                  ProductTerm(1., ((0, 'q2'), (1, 'p_p')))]
    h = ProductOperator(modes, tuple(terms))
    props = tuple(ProductOperator(modes, (ProductTerm(1., ((i, 'q1'),)),
                ProductTerm(.07, ((i, 'q2'),)), ProductTerm(.02, ((i, 'q1'), ((i+1)%3, 'q1'))))) for i in range(3))
    states = tuple(product(range(4), repeat=3))
    return h, props, states


def export_model(h, props, states, mixed):
    folder = Path(__file__).parent / 'inputs' / ('dvr_metric' if mixed else 'rectilinear')
    folder.mkdir(parents=True, exist_ok=True)
    for i, mode in enumerate(h.modes):
        save_mode_archive(folder / f'mode_{i}.npz', mode)
    def terms(op):
        return [dict(coefficient=[float(complex(t.coefficient).real),
                                  float(complex(t.coefficient).imag)], factors=t.factors)
                for t in op.terms]
    (folder/'operators.json').write_text(json.dumps(dict(
        states=states, hamiltonian=terms(h), properties=[terms(p) for p in props]), indent=2)+'\n')
    np.savez_compressed(folder/'matrices.npz', hamiltonian=h.matrix(states),
                        properties=np.stack([p.matrix(states) for p in props]), states=states)


def strengths(vectors, matrices):
    return sum(abs(vectors.conj().T @ p @ vectors)**2 for p in matrices)


def run(mixed):
    h, props, states = model(mixed)
    export_model(h, props, states, mixed)
    a = h.matrix(states); ps = [p.matrix(states) for p in props]
    t = perf_counter(); e, c = np.linalg.eigh(a); full_time = perf_counter()-t
    e, c = e[:3], c[:, :3]; ref = strengths(c, ps)
    initial = tuple(sorted(states, key=lambda s: sum(m.energies_cm[n] for m,n in zip(h.modes,s)))[:5])
    t = perf_counter()
    result = solve_dressed_selected_vci(h, states, initial,
        settings=DressedSelectionSettings(roots=3, maximum_iterations=30,
            promotion_batch=4, energy_score_threshold_cm=1e-5,
            wavefunction_weight_threshold=1e-8, property_strength_threshold=1e-7),
        selection_properties=props)
    pt_time = perf_counter()-t
    pc = result.variational_eigenvectors
    st = sum(abs(pc.conj().T @ second_order_effective_property(p,result.wave_operator) @ pc)**2 for p in ps)
    mpo = qtn.MatrixProductOperator.from_dense(a, dims=[4]*3, cutoff=1e-13)
    assert np.max(abs(mpo.to_dense()-a)) < 1e-8
    penalty = 2*np.linalg.norm(a, ord=np.inf)
    records = []
    for bond in (2, 4):
        vectors = []; energies = []; op = mpo.copy(); t = perf_counter()
        for root in range(3):
            p0 = qtn.MPS_rand_state(3, bond_dim=bond, phys_dim=4, seed=81+root)
            dmrg = qtn.DMRG2(op, bond_dims=[bond], cutoffs=1e-12, p0=p0)
            dmrg.solve(tol=1e-9, max_sweeps=20, verbosity=0)
            v = np.asarray(dmrg.state.to_dense()).ravel(); v /= np.linalg.norm(v)
            vectors.append(v); energies.append(float(np.vdot(v,a@v).real))
            proj = qtn.MatrixProductOperator.from_dense(penalty*np.outer(v,v.conj()),dims=[4]*3,cutoff=1e-13)
            op = op+proj
        elapsed = perf_counter()-t
        vc = np.stack(vectors,axis=1); en=np.asarray(energies)
        records.append(dict(bond=bond, seconds=elapsed,
            max_energy_error_cm=float(max(abs(en-e))),
            max_strength_error=float(np.max(abs(strengths(vc,ps)-ref))),
            max_residual_cm=float(max(np.linalg.norm(a@vc[:,i]-en[i]*vc[:,i]) for i in range(3))),
            overlap_error=float(np.max(abs(vc.conj().T@vc-np.eye(3))))))
    return dict(model='DVR plus Gprime/Gsecond' if mixed else 'rectilinear',dimension=len(states),
        full_vci_seconds=full_time,full_energies_cm=e.tolist(),full_strengths=ref.tolist(),
        pdvci=dict(seconds=pt_time, selected=len(result.variational_indices),converged=result.converged,
            max_energy_error_cm=float(max(abs(result.energies_cm-e))),
            max_strength_error=float(np.max(abs(st-ref)))),dmrg=records)

if __name__ == '__main__':
    report = dict(scope='finite contracted Hamiltonians; no molecular accuracy or scaling claim',
                  results=[run(False),run(True)])
    path=Path(__file__).with_name('comparison_results.json')
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
