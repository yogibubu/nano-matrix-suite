"""Operator, frame and harmonic-pair closure controls on a frozen Ia field.

Negative reference curvature is stabilized only in an explicitly labelled
analytic control. It is never substituted into the physical potential or fit.
"""
from pathlib import Path
import json, os, sys
import numpy as np

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0, str(ROOT))
import run_normal_parent_active as base
import matrix_rovib
matrix_rovib.__path__.insert(0, str(ROOT/'runtime_lock/matrix_rovib'))
from matrix_rovib.contracted_rotation import solve_contracted_rotation
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_trinity.coupled_bath_galerkin import (
    CoupledBathGalerkin, _TensorSumOperator, harmonic_bath_matrices,
)
from matrix_trinity.rotational_product import product_rotation_operator
from matrix_trinity.adiabatic_rotation_partition import (
    adiabatic_rotation_partition, retained_alpha_tensor,
)
from matrix_trinity.projected_bath_rotation import dress_projected_fixed_bath_rotation
from matrix_dvr.schur_bath import conditional_quadratic_bath
from matrix_dvr.periodic_hermite import periodic_surface_from_dict
from scipy.sparse import eye


def main():
    if os.uname().nodename not in ('oracle.sns.it', 'Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote numerical audit only')
    cfg = json.loads((ROOT/'pilot_config.json').read_text())
    folder = ROOT/'eckart_physical_mean_bath/parent'/cfg['case']
    out = ROOT/'LOCK_hybrid_controls'
    out.mkdir(exist_ok=True)
    report = dict(host=os.uname().nodename, new_QM=0)
    z = np.load(folder/'LOCK_finite_J/coefficients_80.npz')
    state = np.load(folder/'LOCK_finite_J/J0_basis_80.npz')
    e = state['energies_cm'][:8]-state['energies_cm'][0]
    linear, quadratic = z['linear'][:, :8, :8], z['quadratic'][:, :, :8, :8]
    h = _TensorSumOperator([(np.diag(e), eye(1, format='csr'))], 8, 1)
    terms = lambda a: ((a, eye(1, format='csr')),)
    coupled = CoupledBathGalerkin(h, tuple(terms(a) for a in linear),
        tuple(tuple(terms(a) for a in row) for row in quadratic), 8, 1, ((),), 0., 'exact')
    block = product_rotation_operator(coupled, angular_momentum_operators(1))
    native = solve_contracted_rotation(e, linear, quadratic)
    dense = block@np.eye(24)
    report['complete_operator_hermiticity_cm'] = float(abs(dense-dense.conj().T).max())
    report['complete_operator_LOCK_spectral_difference_cm'] = float(abs(
        np.linalg.eigvalsh(dense)-native['energies']).max())
    j0 = product_rotation_operator(coupled, angular_momentum_operators(0))
    report['J0_rotation_decoupling_error_cm'] = float(abs(j0@np.eye(8)-np.diag(e)).max())
    R, _ = np.linalg.qr(np.array([[1., 2., 3.], [4., 1., 2.], [2., 3., 1.]]))
    R[:, 0] *= np.linalg.det(R)
    lr = np.einsum('ab,bij->aij', R, linear)
    qr = np.einsum('ac,bd,cdij->abij', R, R, quadratic)
    rotated = solve_contracted_rotation(e, lr, qr)
    report['frame_covariance_spectral_error_cm'] = float(abs(
        rotated['energies']-native['energies']).max())
    rigid = solve_contracted_rotation([0.], np.zeros((3, 1, 1)),
        np.diag([1.2, .5, .3])[:, :, None, None])
    report['rigid_rotor_J1_gap_error_cm'] = float(abs(rigid['energies']-[.8, 1.5, 1.7]).max())
    p = np.load(ROOT/'eckart_physical_mean_bath/partitions/parent/partition.npz')
    report['reference_counterterm_tensor_closure_MHz'] = float(abs(
        p['full_retained_tensor_MHz']-p['reduced_retained_tensor_MHz']
        -p['paired_retained_tensor_MHz']-p['remainder_tensor_MHz']).max())
    request = json.loads((folder/'request.json').read_text())
    model = base.PeriodicQuadraticBath.from_dict(json.loads((ROOT/request['model_file']).read_text()))
    minimum = periodic_surface_from_dict(json.loads((ROOT/request['minimum_surface_file']).read_text()))
    v = model.evaluate(np.zeros((1, 4)), second=True)
    probes = np.radians([[7., -5., 3., 40.], [10., 7., -4., 100.]])
    positive = model.evaluate(probes, second=True)
    negative = model.evaluate(-probes, second=True)
    parity = np.r_[np.ones(15), -np.ones(2)]
    report['response_reflection_error'] = float(abs(
        positive['response']-negative['response']*parity).max())
    report['Hessian_reflection_relative_error'] = float(abs(
        positive['hessian']-negative['hessian']*parity[:, None]*parity[None, :]).max()
        /max(1., abs(positive['hessian']).max()))
    report['potential_reflection_error_cm'] = float(abs(
        minimum.evaluate(probes, allow_extrapolation=True)
        -minimum.evaluate(-probes, allow_extrapolation=True)).max())
    periodic = probes.copy(); periodic[:, 3] += 2*np.pi
    report['water_potential_periodicity_error_cm'] = float(abs(
        minimum.evaluate(probes, allow_extrapolation=True)
        -minimum.evaluate(periodic, allow_extrapolation=True)).max())
    report['water_response_periodicity_error'] = float(abs(
        model.evaluate(periodic)['response']-positive['response']).max())
    derivative_rows = []
    for step in (2e-5, 1e-5):
        first, second, force, hessian = [], [], [], []
        for axis in range(4):
            offset = np.eye(4)[axis]*step
            plus, minus = model.evaluate(probes+offset), model.evaluate(probes-offset)
            first.append((plus['response']-minus['response'])/(2*step))
            second.append((plus['response_first']-minus['response_first'])/(2*step))
            force.append((plus['force']-minus['force'])/(2*step))
            hessian.append((plus['hessian']-minus['hessian'])/(2*step))
        row = dict(step=step)
        for key, actual in (('response_first', first), ('response_second', second),
                            ('force_first', force), ('hessian_first', hessian)):
            error = float(abs(np.stack(actual, axis=-1)-positive[key]).max())
            row[key+'_relative_error'] = error/max(1., abs(positive[key]).max())
        derivative_rows.append(row)
    report['analytic_response_derivative_controls'] = derivative_rows
    conditional = conditional_quadratic_bath(v['hessian'], v['hessian_first'], [15, 16])
    H = np.zeros((6, 6))
    H[:4, :4] = minimum.baseline.reference_hessian
    H[4:, 4:] = conditional['explicit_hessian'][0]
    G = p['active_kinetic']
    L = np.linalg.cholesky(G)
    eigen, U = np.linalg.eigh(L.T@H@L)
    inverse = np.linalg.inv(L)
    rows = []
    for factor in (.5, 1., 2.):
        regulated = eigen.copy()
        regulated[regulated < 0] = abs(regulated[regulated < 0])*factor**2
        Hr = inverse.T@(U@np.diag(regulated)@U.T)@inverse
        partition = adiabatic_rotation_partition(p['reference_geometry_A'],
            np.array(request['masses_amu']), p['reference_D'], p['reference_DD'],
            Hr, np.zeros((6, 6, 6)), p['bath_force'])
        basis = harmonic_bath_matrices(G, Hr, 2)
        w = basis['frequencies_cm']
        energies = (np.asarray(basis['occupations'])+.5)@w
        psi = np.zeros(len(energies)); psi[0] = 1.
        q = np.column_stack([a@psi for a in basis['coordinate']])
        mom = np.column_stack([a@psi for a in basis['momentum']])
        q2 = np.array([[np.vdot(psi, basis['coordinate_second'][i, j]@psi).real
                        for j in range(6)] for i in range(6)])
        result = dress_projected_fixed_bath_rotation(np.diag(energies), energies[0], psi,
            mom, q, q2, G, p['bath_kinetic'], p['bath_force'],
            p['coupling_a'], p['coupling_c_derivative'])
        analytic = retained_alpha_tensor(partition['paired'], ())
        actual = result['paired_tensor_cm']*29979.2458
        rows.append(dict(negative_curvature_frequency_factor=factor,
            scope='Regulated harmonic analytic control only',
            maximum_paired_tensor_difference_MHz=float(abs(actual-analytic).max()),
            projected_tensor_MHz=actual.tolist(), analytic_tensor_MHz=analytic.tolist(),
            shifted_solver_max_relative_residual=float(result['response_relative_residuals'].max())))
    report['harmonic_pair_controls'] = rows
    operator_ok = max(report[k] for k in (
        'complete_operator_hermiticity_cm', 'complete_operator_LOCK_spectral_difference_cm',
        'J0_rotation_decoupling_error_cm', 'frame_covariance_spectral_error_cm',
        'rigid_rotor_J1_gap_error_cm')) < 1e-9
    report['operator_controls_pass'] = operator_ok
    report['harmonic_pair_controls_pass'] = all(
        row['maximum_paired_tensor_difference_MHz'] < 1e-6 for row in rows)
    report['analytic_field_controls_pass'] = (
        report['response_reflection_error'] < 1e-8
        and report['Hessian_reflection_relative_error'] < 1e-10
        and report['potential_reflection_error_cm'] < 1e-6
        and report['water_potential_periodicity_error_cm'] < 1e-6
        and report['water_response_periodicity_error'] < 1e-8
        and all(value < 1e-6 for key, value in derivative_rows[-1].items() if key != 'step'))
    base.save(out/'closure_report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
