"""Replay saved LAM jets with one complete transverse harmonic block.

No electronic field is modified. The same BO grid is retained deliberately,
so this control isolates the transverse partition and its induced metric.
Run only on an authorized remote compute host.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--active-total-degree', type=int)
    parser.add_argument('--iterative-rotation', action='store_true')
    parser.add_argument('--tensor-projection', action='store_true')
    args = parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it', 'Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote compute host required')
    root = Path(os.environ['IA_CAMPAIGN_ROOT'])
    sys.path.insert(0, str(root))
    import matrix_rovib
    overlay = Path(__file__).resolve().parent/'runtime'/'matrix_rovib'
    if overlay.exists():
        matrix_rovib.__path__.insert(0, str(overlay))
    import matrix_trinity
    trinity_overlay = Path(__file__).resolve().parent/'runtime'/'matrix_trinity'
    if trinity_overlay.exists():
        matrix_trinity.__path__.insert(0, str(trinity_overlay))
    from frozen_angular_basis import replay_case_basis
    from matrix_dvr.vibrational_adiabatic import transverse_zero_point_energy_grid
    from matrix_dvr.physical_measure import orthonormalize_physical_measure
    from matrix_trinity.active_metric_galerkin import contract_active_metric
    from matrix_trinity.adiabatic_rotation_partition import adiabatic_rotation_partition, retained_alpha_tensor
    from matrix_rovib.contracted_rotation import solve_contracted_rotation

    source, out = args.source, args.output
    out.mkdir(parents=True, exist_ok=True)
    request = json.loads((source/'request.json').read_text())
    mass = np.array(request['masses_amu'])
    fields = np.load(source/'fields.npz')
    q = fields['q']
    checkpoint = out/'unsplit_fields.npz'
    if not checkpoint.exists():
        G = fields['G']
        zpe, frequencies, offset = [], [], 0
        for path in sorted((source/'geometry_chunks').glob('*.npz')):
            data = np.load(path)
            count = len(data['geometry_A'])
            if not np.allclose(q[offset:offset+count], data['q'], atol=1e-13, rtol=0):
                raise ValueError('Geometry chunk order differs from frozen quadrature')
            tangents = np.concatenate([data['active_first'][..., 4:6].reshape(count, -1, 2),
                                       data['fast_first']], axis=-1)
            H = np.zeros((count, 17, 17))
            H[:, :2, :2], H[:, 2:, 2:] = data['H2'], data['fast_hessian']
            result = transverse_zero_point_energy_grid(data['geometry_A'], mass, tangents, H/219474.6313632)
            zpe.extend(result.zero_point_cm)
            frequencies.extend(result.frequencies_cm)
            offset += count
            print(json.dumps(dict(stage='complete_transverse_ZPE', completed=offset, total=len(q))), flush=True)
        if offset != len(q):
            raise ValueError('Incomplete geometry source; resume transfer before calculating')
        keep, drop = [0, 1, 2, 3, 6, 7, 8], [4, 5]
        cross = G[:, keep][:, :, drop]
        reduced = G[:, keep][:, :, keep]-cross@np.linalg.solve(G[:, drop][:, :, drop], cross.swapaxes(-1, -2))
        sign, logdet = np.linalg.slogdet(reduced)
        if np.any(sign <= 0):
            raise ValueError('Nonpositive induced LAM metric')
        np.savez_compressed(checkpoint, q=q, G=reduced, log_volume=-.5*logdet,
                            ZPE_cm=zpe, frequencies_cm=frequencies)
    corrected = np.load(checkpoint)
    if not np.array_equal(corrected['q'], q):
        raise ValueError('Checkpoint quadrature differs')
    center = int(np.argmin(np.linalg.norm(q, axis=1)))
    basis_request = dict(request)
    if args.active_total_degree is not None:
        basis_request['active_total_degree'] = args.active_total_degree
    if args.tensor_projection:
        from tensor_case_basis import contract_tensor_case
        operator,physical_transform,tensor_basis,amplitude=contract_tensor_case(root,basis_request,
            corrected,fields['BO'],out,lambda row:print(json.dumps(row),flush=True))
    else:
        basis = replay_case_basis(root, basis_request)
        if not np.allclose(basis['points'], q, atol=1e-13, rtol=0):
            raise ValueError('Trial basis quadrature differs')
        weighted = orthonormalize_physical_measure(basis['values'], basis['momenta'],
            np.exp(corrected['log_volume']-corrected['log_volume'][center]))
        physical_transform=weighted['coefficient_transform']
        V = fields['BO']+corrected['ZPE_cm']-corrected['ZPE_cm'][center]
        print(json.dumps(dict(stage='complete_active_contraction', dimension=basis['values'].shape[1])), flush=True)
        operator = contract_active_metric(weighted['values'], weighted['momenta'], corrected['G'], V)
    if args.iterative_rotation:
        from matrix_trinity.lowest_states import lowest_hermitian_states
        zero=lowest_hermitian_states(operator.hamiltonian_cm,state_count=8)
        energies,vectors=zero['energies'],zero['vectors']
    else:
        energies, vectors = eigh(operator.hamiltonian_cm)
    if args.tensor_projection:
        from matrix_trinity.native_tensor_projection import evaluate_pruned_product
        wave=evaluate_pruned_product(tensor_basis['labels'],tensor_basis['values_axes'],
            physical_transform@vectors[:,0])*amplitude
    else:
        wave=weighted['values']@vectors[:,0]
    probability = abs(wave)**2
    probability /= probability.sum()
    np.savez_compressed(out/'states.npz', energies_cm=energies, vectors=vectors,
                        ground_probability=probability, physical_basis_transform=physical_transform)
    partition = np.load(source/'partition.npz')
    reference = np.load(root/'physical_mean_bath/full_minimum_reference_eckart.npz')
    # The saved partition contains complete physical-tree reference jets,
    # including the mean-response second derivatives used by its owner.
    H17 = np.zeros((17, 17))
    H17[:2, :2] = fields['H2'][center]
    H17[2:, 2:] = partition['bath_force']
    model = adiabatic_rotation_partition(partition['reference_geometry_A'], mass,
        partition['reference_D'], partition['reference_DD'], reference['reference_H'],
        np.zeros((4, 4, 4)), H17)
    reduced = model['reduced']
    retained = retained_alpha_tensor(reduced, tuple(np.flatnonzero(reduced['frequencies_cm'] < 0)))
    remainder = partition['full_retained_tensor_MHz']-retained
    linear = np.array([vectors.conj().T@operator.linear_terms[a][0][0]@vectors for a in range(3)])
    quadratic = np.array([[vectors.conj().T@operator.quadratic_terms[a][b][0][0]@vectors
                           for b in range(3)] for a in range(3)])
    rows = []
    for name, correction in [('LAM_only', np.zeros((3, 3))), ('matched_VPT2_plus_DVR', remainder)]:
        if args.iterative_rotation:
            from scipy.sparse.linalg import LinearOperator, lobpcg
            from matrix_rovib.native_rotor import angular_momentum_operators
            from matrix_trinity.rotational_product import product_rotation_operator
            full = product_rotation_operator(operator, angular_momentum_operators(1),
                fixed_quadratic=correction/29979.2458)
            checkpoint = out/f'{name}_J1_checkpoint.npz'
            if checkpoint.exists():
                X = np.load(checkpoint)['vectors']
            else:
                X = np.einsum('v,rk->vrk', vectors[:, 0], np.eye(3)).reshape(-1, 3)
            diagonal = np.maximum(np.real(full.diagonal_values)-energies[0], 1.)
            def precondition(x):
                return x/diagonal[:, None] if x.ndim == 2 else x/diagonal
            pre = LinearOperator(full.shape, matvec=precondition, matmat=precondition, dtype=complex)
            for batch in range(20):
                levels, X = lobpcg(full, X, M=pre, largest=False, tol=1e-9, maxiter=100)
                order = np.argsort(levels); levels, X = levels[order], X[:, order]
                residual = np.linalg.norm(full@X-X*levels, axis=0)
                np.savez_compressed(checkpoint, vectors=X, energies_cm=levels, residuals_cm=residual)
                print(json.dumps(dict(stage='iterative_native_LOCK_J1', variant=name,
                    batch=batch, dimension=full.shape[0], maximum_residual_cm=float(residual.max()))), flush=True)
                if residual.max() < 1e-8:
                    break
            if residual.max() >= 1e-8:
                raise RuntimeError('Full J1 not converged; resume the saved checkpoint')
            rotation = dict(energies=levels, eigen_residual_norm=residual)
        else:
            coeff = quadratic+correction[:, :, None, None]/29979.2458*np.eye(len(energies))[None, None]
            print(json.dumps(dict(stage='native_LOCK_J1', variant=name, dimension=3*len(energies))), flush=True)
            rotation = solve_contracted_rotation(energies, linear, coeff)
        gaps = (rotation['energies'][:3]-energies[0])*29979.2458
        lo, mid, hi = gaps
        abc = np.array([mid+hi-lo, lo+hi-mid, lo+mid-hi])/2
        rows.append(dict(variant=name, ABC_MHz=abc.tolist(), gaps_MHz=gaps.tolist(),
                         max_residual_cm=float(rotation['eigen_residual_norm'].max())))
    result = dict(schema='matrix.benchmark.unsplit_transverse_control.v1', new_QM=0,
        source_request_sha256=hashlib.sha256((source/'request.json').read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        BO_grid_unchanged=True, active_dimensions=4, transverse_dimensions=17,
        active_total_degree=basis_request.get('active_total_degree', 4),
        iterative_rotation=args.iterative_rotation,
        tensor_projection=args.tensor_projection,
        ground_energy_cm=float(energies[0]), gaps_cm=(energies[:8]-energies[0]).tolist(),
        q_RMS_degrees=np.degrees(np.sqrt(probability@q**2)).tolist(),
        reduced_frequencies_cm=reduced['frequencies_cm'].tolist(),
        matched_remainder_tensor_MHz=remainder.tolist(), rotation=rows,
        final_DeltaVib_ready=False, numerical_convergence_not_yet_claimed=True)
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
