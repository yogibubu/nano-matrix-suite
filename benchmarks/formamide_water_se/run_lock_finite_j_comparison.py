"""Replay a frozen coupled DVR with the preceding LOCK J=0,1 extraction.

No electronic acquisition or modification of existing nuclear checkpoints.
The existing matched VPT2/fast correction is a fixed quadratic rotational
coefficient; all explicit-space matrix elements of J and sym(JJ) are retained.
"""
from pathlib import Path
import argparse, json, os, sys
import numpy as np

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'runtime_lock'))
import matrix_rovib
matrix_rovib.__path__.insert(0, str(ROOT/'runtime_lock/matrix_rovib'))
from frozen_angular_basis import replay_case_basis
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from matrix_trinity.coupled_bath_galerkin import contract_active_quadratic_bath, _TensorSumOperator
from matrix_rovib.contracted_rotation import solve_contracted_rotation


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=lambda a: a.tolist())+'\n')
    tmp.replace(path)


def main():
    if os.uname().nodename not in ('oracle.sns.it', 'Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote nuclear calculation only')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--states', type=int, default=80)
    parser.add_argument('--full-space', action='store_true')
    args = parser.parse_args()
    folder = args.folder
    out = folder/'LOCK_finite_J'
    out.mkdir(exist_ok=True)
    def status(stage, **kw):
        row = dict(stage=stage, host=os.uname().nodename, new_QM=0, **kw)
        save(out/'status.json', row)
        print(json.dumps(row), flush=True)
    request = json.loads((folder/'request.json').read_text())
    cutoff = max(request['total_quanta_cutoffs'])
    f = np.load(folder/'fields.npz')
    s = np.load(folder/f'Q{cutoff}_states.npz')
    basis = replay_case_basis(ROOT, request)
    center = np.argmin(np.linalg.norm(f['q'], axis=1))
    weighted = orthonormalize_physical_measure(basis['values'], basis['momenta'],
        np.exp(f['volume']-f['volume'][center]))
    C = s['active_expansion']
    u = weighted['values']@C
    pm = weighted['momenta']
    p = (pm.reshape(-1, pm.shape[-1])@C).reshape(len(pm), pm.shape[1], C.shape[1])
    status('replaying_existing_Hamiltonian')
    coupled = contract_active_quadratic_bath(u, p, f['G'],
        f['BO']+f['ZPE15']-f['ZPE15'][center], f['H2'],
        f['G'][center, 4:6, 4:6], f['H2'][center],
        maximum_total_quanta=cutoff, measure='weak', assembly='tensor',
        maximum_bytes=32*1024**3, basis_overlap=C.T.conj()@weighted['overlap']@C,
        active_rotation_bath_gradient_cm=f['ar'],
        bath_rotation_bath_gradient_cm=f['br'], rotation_bath_gradient_cm=f['rr'],
        complete_rotational_metric=True)
    replay_error = float(np.linalg.norm(coupled.hamiltonian_cm@s['vectors'][:, 0]
                                        -s['energies_cm'][0]*s['vectors'][:, 0]))
    if replay_error > 1e-5:
        raise ValueError('Replayed Hamiltonian differs from the saved eigenstate')
    checkpoint = out/f'J0_basis_{args.states}.npz'
    if checkpoint.exists():
        z = np.load(checkpoint)
        e, U = z['energies_cm'], z['vectors']
    elif args.states <= len(s['energies_cm']):
        e = s['energies_cm'][:args.states]
        U = s['vectors'][:, :args.states]
        np.savez_compressed(checkpoint, energies_cm=e, vectors=U)
    else:
        status('extending_J0_contraction', retained=args.states,
               preserved_checkpoint=str(folder/f'Q{cutoff}_states.npz'))
        states = coupled.solve(args.states)
        np.savez_compressed(checkpoint, **states)
        e, U = states['energies_cm'], states['vectors']
    coefficients = out/f'coefficients_{args.states}.npz'
    if coefficients.exists():
        z = np.load(coefficients)
        linear, quadratic = z['linear'], z['quadratic']
    else:
        linear = np.empty((3, len(e), len(e)), complex)
        quadratic = np.empty((3, 3, len(e), len(e)), complex)
        for a in range(3):
            status('contracting_complete_rotational_operators', axis=a)
            def contract(terms):
                op = _TensorSumOperator(terms, coupled.active_dimension, coupled.bath_dimension)
                return U.conj().T@(op@U)
            linear[a] = contract(coupled.linear_terms[a])
            for b in range(3):
                quadratic[a, b] = contract(coupled.quadratic_terms[a][b])
        np.savez_compressed(coefficients, linear=linear, quadratic=quadratic)
    original = json.loads((folder/'hybrid_full_observables.json').read_text())
    intrinsic = np.asarray(original['intrinsic_rotational_tensor_MHz'])
    hybrid = np.asarray(original['hybrid_rotational_tensor_MHz'])
    fixed_fast = (hybrid-intrinsic)/29979.2458
    rows = []
    for count in sorted(set((min(40, len(e)), len(e)))):
        for name, extra in (('explicit_space', np.zeros((3, 3))),
                            ('matched_hybrid', fixed_fast)):
            Q = quadratic[:, :, :count, :count].copy()
            Q += extra[:, :, None, None]*np.eye(count)
            result = solve_contracted_rotation(e[:count]-e[0],
                linear[:, :count, :count], Q, J=1)
            gaps = result['energies'][:3]*29979.2458
            lo, mid, hi = gaps
            abc = np.array([mid+hi-lo, lo+hi-mid, lo+mid-hi])/2
            rows.append(dict(retained_states=count, model=name,
                effective_ABC_MHz=abc, J1_gaps_MHz=gaps,
                parent_weights=result['vibrational_parent_weights'][0, :3],
                eigen_residual_cm=result['eigen_residual_norm'][:3],
                assembly_backend=result['assembly_backend'],
                difference_from_isolated_tensor_MHz=abc-np.linalg.eigvalsh(
                    intrinsic if name=='explicit_space' else hybrid)[::-1]))
    save(out/'comparison.json', dict(rows=rows, replay_residual_cm=replay_error,
        scope='Same LOCK coupled assembly and J0/J1 extraction as the preceding Ia model; fixed matched fast-space quadratic correction',
        zero_J_energies_cm=e, new_QM=0))
    if args.full_space:
        from scipy.sparse.linalg import LinearOperator, lobpcg
        from matrix_rovib.native_rotor import angular_momentum_operators
        from matrix_trinity.rotational_product import product_rotation_operator
        Q = quadratic.copy()+fixed_fast[:, :, None, None]*np.eye(len(e))
        small = solve_contracted_rotation(e-e[0], linear, Q, J=1)
        operator = product_rotation_operator(coupled, angular_momentum_operators(1),
                                             fixed_quadratic=fixed_fast)
        checkpoint = out/'full_J1_checkpoint.npz'
        if checkpoint.exists():
            z = np.load(checkpoint)
            X = z['vectors']
        else:
            X = np.einsum('vn,nrk->vrk', U,
                small['vectors'][:, :3].reshape(len(e), 3, 3)).reshape(-1, 3)
        diagonal = np.maximum(np.real(operator.diagonal_values)-e[0], 1.)
        def precondition(x):
            return x/diagonal[:, None] if x.ndim == 2 else x/diagonal
        pre = LinearOperator(operator.shape, matvec=precondition,
                             matmat=precondition, dtype=complex)
        residual = np.inf
        for batch in range(20):
            status('full_product_J1', batch=batch, dimension=len(X))
            energies, X = lobpcg(operator, X, M=pre, largest=False,
                                 tol=1e-9, maxiter=100)
            order = np.argsort(energies)
            energies, X = energies[order], X[:, order]
            residuals = np.linalg.norm(operator@X-X*energies, axis=0)
            residual = float(residuals.max())
            np.savez_compressed(checkpoint, vectors=X, energies_cm=energies,
                                residuals_cm=residuals)
            status('full_product_checkpoint', batch=batch,
                   maximum_residual_cm=residual)
            if residual < 1e-8:
                break
        gaps = (energies-e[0])*29979.2458
        lo, mid, hi = gaps
        abc = np.array([mid+hi-lo, lo+hi-mid, lo+mid-hi])/2
        save(out/'full_J1_comparison.json', dict(effective_ABC_MHz=abc,
            J1_gaps_MHz=gaps, residuals_cm=residuals,
            difference_from_isolated_tensor_MHz=abc-np.linalg.eigvalsh(hybrid)[::-1],
            difference_from_contracted_states_MHz=abc-np.asarray(rows[-1]['effective_ABC_MHz']),
            contracted_state_count=len(e),
            original_vibrational_dimension=coupled.hamiltonian_cm.shape[0],
            full_J1_dimension=operator.shape[0], converged=residual < 1e-8,
            new_QM=0))
        if residual >= 1e-8:
            raise RuntimeError('Full J1 not yet converged; restart from preserved checkpoint')
    status('complete', result=str(out/'comparison.json'))


if __name__ == '__main__':
    main()
