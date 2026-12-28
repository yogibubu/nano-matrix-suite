#!/usr/bin/env python3
"""Same-field HDO spectral check of deterministic, unexpanded kinetic SOP."""
import argparse
import hashlib
import inspect
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.polyspherical_kinetic import (
    BondFixedKinetic, project_kinetic_sop, apply_modal_products,
)
from matrix_trinity import ContractedRovibStates
from matrix_rovib import coupled_contracted_rovibrational_lines
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.herman_wallis import body_fixed_direction_cosines


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--flatten-log-measure',action='store_true')
    a = p.parse_args()
    host = require_compute_host()
    a.output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('preserved_hdo_reference', a.campaign/'hdo_full_metric_reference.py')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    field_file = a.campaign/'fitted_fields.json'
    field = json.loads(field_file.read_text())['fields']['fine']
    key = 'fine_middle_g36_v64'
    cache = np.load(a.campaign/'full_metric_reference'/f'{key}.npz')
    n = 36
    start = time.monotonic()
    axes = [ref.lobatto(n, bounds) for bounds in ref.DOMAINS['middle']]
    model = BondFixedKinetic(((0, 1), (0, 2)), ref.MASS)
    modal_axes = []
    for i, (nodes, _, derivative) in enumerate(axes):
        ell = 2/nodes if i < 2 else 1/np.tan(nodes)
        native=nodes*ref.BOHR if i < 2 else nodes
        jac=np.full(n,ref.BOHR if i < 2 else 1.)
        if a.flatten_log_measure:
            # chi_u=sqrt(ds/du)*chi_s. Weighted values are unchanged;
            # weighted derivatives transform with the same half-density.
            h=native if i < 2 else np.sin(native)
            log_jacobian=np.ones(n) if i < 2 else np.cos(native)
            derivative=h[:,None]/jac[:,None]*derivative+.5*np.diag(log_jacobian)
            jac=h
            ell=np.zeros(n)
        modal_axes.append(dict(native_points=nodes*ref.BOHR if i < 2 else nodes,
                               values=np.eye(n)[:, 1:-1], derivatives=derivative[:, 1:-1],
                               native_jacobian=jac,
                               log_volume_gradient=ell))
    ops = project_kinetic_sop(model, modal_axes, kinetic_conversion=ref.KINETIC_CM_AMU_ANGSTROM2)
    waves = cache['waves']
    dims = (n-2,)*3
    potential = cache['potential_cm'][1:-1, 1:-1, 1:-1].reshape(-1)
    if a.flatten_log_measure:
        scalar_points=cache['coordinates'][1:-1,1:-1,1:-1].reshape(-1,3).copy()
        scalar_points[:,:2]*=ref.BOHR
        potential=potential+ref.KINETIC_CM_AMU_ANGSTROM2*model.logarithmic_flat_scalar_sop().evaluate(scalar_points)
    applied = apply_modal_products(ops['hamiltonian'], waves, dims)+potential[:, None]*waves
    h = waves.T@applied
    residuals = np.linalg.norm(applied-waves*cache['energies'][None, :], axis=0)
    c = np.array([waves.T@apply_modal_products(t, waves, dims) for t in ops['coriolis']])
    r = np.array([[waves.T@apply_modal_products(t, waves, dims)
                   for t in row] for row in ops['rotational']])
    # The field was acquired in this native bond frame. Do not use its
    # Eckart-rotated components with a bond-fixed kinetic operator.
    coords = cache['coordinates'][1:-1, 1:-1, 1:-1].reshape(-1, 3)
    ds = coords-np.array(field['reference_internal'])
    dipole = np.zeros((len(ds), 3))
    for power, coefficient in zip(field['dipole_exponents'], field['dipole_coefficients_au']):
        dipole += np.prod(ds**np.array(power), axis=1)[:, None]*np.array(coefficient)*ref.DEBYE
    mu = np.array([waves.T@(dipole[:, i, None]*waves) for i in range(3)])
    # Compare exactly the same physical J=1 functions in the two gauges.
    # Reusing unrotated vibrational products instead would compare different
    # finite spaces, which explains their slower gauge-convergence below.
    rotation = ref.embedding(coords, np.array(field['reference_internal']))[2]
    phi = body_fixed_direction_cosines(0, 1)[:, 0, :]
    cartesian = phi.conj().T
    cartesian /= np.linalg.norm(cartesian, axis=0)[None, :]
    angular = np.array([cartesian.conj().T@j@cartesian for j in angular_momentum_operators(1)])
    transported = np.einsum('pab,pv->pavb', rotation, waves).reshape(len(waves), 3, -1)
    native_image = apply_modal_products(ops['hamiltonian'], transported, dims).astype(complex)
    native_image += potential[:, None, None]*transported
    for i in range(3):
        image = apply_modal_products(ops['coriolis'][i], transported, dims)
        native_image += np.einsum('ab,pbv->pav', angular[i], image)
        for j in range(3):
            image = apply_modal_products(ops['rotational'][i][j], transported, dims)
            native_image += np.einsum('ab,pbv->pav', angular[i]@angular[j], image)
    native_j1 = np.einsum('pav,paw->vw', transported.conj(), native_image, optimize=True)
    count = waves.shape[1]
    eckart_j1 = np.kron(np.diag(cache['energies']), np.eye(3)).astype(complex)
    eckart_j1 += np.einsum('aij,akl->ikjl', cache['c'], angular).reshape(3*count, 3*count)
    eckart_j1 += np.einsum('abij,akm,bml->ikjl', cache['r'], angular, angular).reshape(3*count, 3*count)
    en, un = eigh(native_j1)
    ee, ue = eigh(eckart_j1)
    cartesian_direction = phi@cartesian
    if np.max(abs(cartesian_direction-np.eye(3)*cartesian_direction[0, 0])) > 1e-12:
        raise ValueError('Unexpected Cartesian direction-cosine convention')
    native_source = np.einsum('p,pa,pav->v', waves[:, 0], dipole, transported, optimize=True)*cartesian_direction[0, 0]
    eckart_source = np.einsum('ai,ak->ik', cache['dipole'][:, 0], phi@cartesian).reshape(-1)
    sn, se = abs(native_source@un)**2, abs(eckart_source@ue)**2
    allowed = se[:24] > 1e-12
    gauge = dict(finite_space='same 64 Eckart wavefunctions, rotated pointwise into native J=1 frame',
                 hamiltonian_matrix_error_cm=float(np.max(abs(native_j1-eckart_j1))),
                 first24_energy_error_cm=float(np.max(abs(en[:24]-ee[:24]))),
                 first24_strength_absolute_error_D2=float(np.max(abs(sn[:24]-se[:24]))),
                 allowed_first24_strength_relative_error=float(np.max(abs(sn[:24][allowed]/se[:24][allowed]-1))))
    print('GAUGE', json.dumps(gauge), flush=True)
    np.savez_compressed(a.output/'hdo_native_sop_operators.npz', hamiltonian_cm=h,
                        coriolis_cm=c, rotational_cm=r, dipole_debye=mu,
                        energies_cm=cache['energies'])
    comparisons = []
    for count in (32, 48, 64):
        e = cache['energies'][:count]
        states = ContractedRovibStates(e-e[0], np.eye(count), c[:, :count, :count],
                                      r[:, :, :count, :count], mu[:, :count, :count],
                                      'HDO:bond-fixed:exact-native-SOP',
                                      'same acquired PES/DMS; exact native kinetic SOP', {})
        lines = coupled_contracted_rovibrational_lines(states, 0, 1, upper_vibrations=(1, 2, 3, 4))
        old = json.loads((a.campaign/'full_metric_reference'/f'{key}_c64_lines.json').read_text())['lines']
        old = [line for line in old if line['lower_J'] == 0]
        differences = []
        for vibration in (1, 2, 3, 4):
            left = [line for line in old if line['vib_root'] == vibration]
            right = [line for line in lines.lines if line['upper_vibration'] == vibration]
            cost = np.array([[abs(x['frequency_cm']-y['frequency_cm']) for y in right] for x in left])
            ii, jj = linear_sum_assignment(cost)
            for i, j in zip(ii, jj):
                x, y = left[i], right[j]
                differences.append(dict(vibration=vibration, frequency_cm=y['frequency_cm'],
                                        strength_D2=y['strength_D2'],
                                        frequency_error_cm=y['frequency_cm']-x['frequency_cm'],
                                        relative_strength_error=y['strength_D2']/x['strength_D2']-1))
        comparisons.append(dict(vibrations=count, lines=differences,
                                max_frequency_error_cm=max(abs(x['frequency_error_cm']) for x in differences),
                                max_relative_strength_error=max(abs(x['relative_strength_error']) for x in differences)))
        print('LINES', count, comparisons[-1]['max_frequency_error_cm'],
              comparisons[-1]['max_relative_strength_error'], flush=True)
    report = dict(host=host, protocol='bond-fixed-exact-sop-HDO.v1',
                  density_representation='explicit flat-log scalar' if a.flatten_log_measure else 'covariant weak derivatives',
                  source_reference=key, field_sha256=hashlib.sha256(field_file.read_bytes()).hexdigest(),
                  hamiltonian_matrix_error_cm=float(np.max(abs(h-np.diag(cache['energies'])))),
                  max_grid_eigen_residual_cm=float(residuals.max()),
                  same_function_gauge_comparison=gauge,
                  native_eckart_comparisons=comparisons,
                  seconds=time.monotonic()-start,
                  electronic_evaluations=0, stochastic_quadrature=False,
                  same_field=True, metric_taylor_expansion=False)
    report['implementation_sha256'] = hashlib.sha256(Path(inspect.getfile(BondFixedKinetic)).read_bytes()).hexdigest()
    report['driver_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['passed'] = bool(report['hamiltonian_matrix_error_cm'] < 2e-6
                            and gauge['first24_energy_error_cm'] < 2e-4
                            and gauge['allowed_first24_strength_relative_error'] < 2e-4)
    (a.output/'hdo_native_sop_verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
