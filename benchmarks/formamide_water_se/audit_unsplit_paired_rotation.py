"""Matched fixed-bath LAM/fast rotational audit on a saved tensor space.

This computes a paired replacement, never a virtual correction alone.
The finite electronic field and all saved nuclear basis functions are retained.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'result', 'partition', 'active-reference', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--rotation', action='store_true')
    args = p.parse_args()
    if os.uname().nodename not in ('oracle.sns.it', 'Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Authorized remote compute host required')
    root = Path(os.environ['IA_CAMPAIGN_ROOT'])
    sys.path.insert(0, str(root))
    import run_normal_parent_active as base
    import matrix_trinity
    matrix_trinity.__path__.insert(0, str(Path(__file__).parent/'runtime/matrix_trinity'))
    from matrix_trinity.native_tensor_projection import evaluate_pruned_product, adjoint_pruned_product
    from matrix_trinity.projected_bath_rotation import dress_projected_fixed_bath_rotation
    from matrix_trinity.adiabatic_rotation_partition import adiabatic_rotation_partition, retained_alpha_tensor
    from run_mean_adiabatic_parent import polynomial_grid_gradient
    from tensor_case_basis import tensor_case_basis
    request = json.loads((args.source/'request.json').read_text())
    result = json.loads((args.result/'result.json').read_text())
    request['active_total_degree'] = result['active_total_degree']
    basis = tensor_case_basis(root, request)
    f = np.load(args.source/'fields.npz')
    g = np.load(args.source/'unsplit_fields.npz')
    part = np.load(args.partition)
    reference = np.load(args.active_reference)
    states = np.load(args.result/'states.npz')
    q = basis['points']
    if not np.array_equal(q, g['q']):
        raise ValueError('Frozen quadrature differs')
    center = int(np.argmin(np.linalg.norm(q, axis=1)))
    amplitude = np.exp(.5*(g['log_volume']-g['log_volume'][center])+basis['log_envelope_ratio'])
    R = states['physical_basis_transform']
    psi = states['vectors'][:, 0]
    coeff = R@psi
    wave = amplitude*evaluate_pruned_product(basis['labels'], basis['values_axes'], coeff)
    axes = [np.unique(q[:, i]) for i in range(q.shape[1])]
    gradient = polynomial_grid_gradient(g['log_volume'], axes)

    def project(values):
        return R.conj().T@adjoint_pruned_product(basis['labels'], basis['values_axes'],
                                                amplitude[:, None]*values)

    momenta = []
    for i in range(q.shape[1]):
        tables = list(basis['values_axes']); tables[i] = basis['momenta_axes'][i]
        action = amplitude*evaluate_pruned_product(basis['labels'], tables, coeff)
        action -= 1j*(basis['log_envelope_gradient'][:, i]+.5*gradient[:, i])*wave
        momenta.append(action)
    pa = project(np.stack(momenta, axis=1))
    coordinates = np.sin(q)
    qa = project(coordinates*wave[:, None])
    q2 = np.einsum('g,gs,gt->st', abs(wave)**2, coordinates, coordinates)
    H17 = np.zeros((17, 17))
    H17[:2, :2] = f['H2'][center]
    H17[2:, 2:] = part['bath_force']
    model = adiabatic_rotation_partition(part['reference_geometry_A'], request['masses_amu'],
        part['reference_D'], part['reference_DD'], reference['reference_H'],
        np.zeros((4, 4, 4)), H17)
    pair = dress_projected_fixed_bath_rotation(np.load(args.result/'tensor_operators/H.npy'),
        float(states['energies_cm'][0]), psi, pa, qa, q2, model['active_kinetic'],
        model['bath_kinetic'], model['bath_force'], model['coupling_a'],
        model['coupling_c_derivative'], relative_tolerance=1e-11)
    counter = retained_alpha_tensor(model['paired'], tuple(np.flatnonzero(model['paired']['frequencies_cm'] < 0)))
    correction = pair['paired_tensor_cm']*29979.2458-counter
    report = dict(new_QM=0, final_DeltaVib_ready=False,
        model=pair['model'], limitations=pair['limitations'],
        paired_DVR_tensor_MHz=pair['paired_tensor_cm']*29979.2458,
        matched_paired_VPT2_tensor_MHz=counter, replacement_tensor_MHz=correction,
        maximum_response_relative_residual=float(pair['response_relative_residuals'].max()),
        wave_norm=float(np.vdot(wave, wave).real),
        projection_closure_error=float(np.max(abs(project(wave[:, None])[:, 0]-psi))))
    if args.rotation:
        from scipy.sparse import eye
        from scipy.sparse.linalg import LinearOperator, lobpcg
        from matrix_trinity.coupled_bath_galerkin import CoupledBathGalerkin
        from matrix_trinity.rotational_product import product_rotation_operator
        from matrix_rovib.native_rotor import angular_momentum_operators
        cache = args.result/'tensor_operators'; I = eye(1, format='csr')
        linear = tuple(((np.load(cache/f'L{a}.npy'), I),) for a in range(3))
        quadratic = tuple(tuple(((np.load(cache/f'Q{min(a,b)}{max(a,b)}.npy'), I),)
            for b in range(3)) for a in range(3))
        H = np.load(cache/'H.npy')
        op = CoupledBathGalerkin(H, linear, quadratic, len(H), 1, ((0,),), 0., 'saved exact tensor space')
        fixed = correction+np.asarray(result['matched_remainder_tensor_MHz'])
        full = product_rotation_operator(op, angular_momentum_operators(1), fixed_quadratic=fixed/29979.2458)
        checkpoint = args.output.with_suffix('.J1.npz')
        X = (np.load(checkpoint)['vectors'] if checkpoint.exists() else
             np.einsum('v,rk->vrk', psi, np.eye(3)).reshape(-1, 3))
        diagonal = np.maximum(np.real(full.diagonal_values)-states['energies_cm'][0], 1.)
        pre = LinearOperator(full.shape, matvec=lambda x:x/diagonal,
            matmat=lambda x:x/diagonal[:, None], dtype=complex)
        for batch in range(20):
            levels, X = lobpcg(full, X, M=pre, largest=False, tol=1e-9, maxiter=100)
            order = np.argsort(levels); levels, X = levels[order], X[:, order]
            residual = np.linalg.norm(full@X-X*levels, axis=0)
            np.savez_compressed(checkpoint, vectors=X, energies_cm=levels, residuals_cm=residual)
            if residual.max() < 1e-8:
                break
        if residual.max() >= 1e-8:
            raise RuntimeError('Resume saved native J1 checkpoint')
        lo, mid, hi = (levels-states['energies_cm'][0])*29979.2458
        abc = np.array([mid+hi-lo, lo+hi-mid, lo+mid-hi])/2
        be = np.linalg.eigvalsh(part['equilibrium_tensor_MHz'])[::-1]
        report.update(ABC_MHz=abc, DeltaVib_MHz=abc-be,
                      max_J1_residual_cm=float(residual.max()))
    base.save(args.output, report)
    print(json.dumps(report, default=lambda x:x.tolist()), flush=True)


if __name__ == '__main__':
    main()
