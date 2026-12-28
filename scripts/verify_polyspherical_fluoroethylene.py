#!/usr/bin/env python3
"""Independent full-12D weak-form qualification of the molecular kinetic SOP.

The reference enumerates a small complete deterministic quadrature, not an
electronic grid. All twelve coordinates vary and all metric blocks are used.
This qualifies the producer in an explicitly finite function space; it is
not a vibrational basis-convergence calculation or a molecular line list.
"""
import argparse
import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import FluoroethyleneGeometry, BOHR
from fluoroethylene_polyspherical_field import NativeFluoroethyleneField
from matrix_dvr.full_metric import (
    KINETIC_CM_AMU_ANGSTROM2 as KIN,
    cartesian_internal_rotation_metric_grid,
)
from matrix_trinity.polyspherical_kinetic import (
    BondFixedKinetic, project_kinetic_sop, modal_product_matrix,
    pdvci_operator_from_modal_products,
)
from matrix_trinity.reference_consistent_composite import pullback_potential_jet


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    host = require_compute_host()
    a.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    reference_file = a.campaign/'reference.json'
    record = json.loads(reference_file.read_text())
    old = FluoroethyleneGeometry(record)
    model = BondFixedKinetic(((0, 1), (0, 3), (0, 4), (1, 2), (1, 5)), old.masses)
    # A constant map between native log-internals and the original normal
    # chart: retain its correlated harmonic field and actual nonzero F1.
    C = np.eye(12)
    C[7, 7] = C[8, 8] = -1
    C[11, 10] = -1
    width = .25*np.sqrt(.5*np.sum(old.normal_chart**2, axis=1))
    width[11] = .25*np.sqrt(.5*np.sum((old.normal_chart[11]+old.normal_chart[10])**2))
    A = np.linalg.solve(old.normal_chart, C*width[None, :])
    s0 = old.internal.copy()
    s0[:5] *= BOHR
    s0[7:9] = np.pi-s0[7:9]
    s0[9:] = (np.pi, 0, np.pi)
    u0 = np.r_[np.log(s0[:5]), np.log(np.tan(s0[5:9]/2)), s0[9:]]
    x, weight = leggauss(3)
    raw = np.column_stack((1-x*x, x*(1-x*x)))
    draw = np.column_stack((-2*x, 1-3*x*x))
    norm = np.sqrt(np.sum(weight[:, None]*raw*raw, axis=0))
    value = np.sqrt(weight)[:, None]*raw/norm
    derivative = np.sqrt(weight)[:, None]*draw/norm
    axes = []
    for i in range(12):
        u = u0[i]+width[i]*x
        if i < 5:
            native = np.exp(u)
            jac = width[i]*native
            ell = np.full(3, 3*width[i])
        elif i < 9:
            native = 2*np.arctan(np.exp(u))
            jac = width[i]*np.sin(native)
            ell = 2*width[i]*np.cos(native)
        else:
            native, jac, ell = u, np.full(3, width[i]), np.zeros(3)
        axes.append(dict(native_points=native, values=value, derivatives=derivative,
                         native_jacobian=jac, log_volume_gradient=ell))
    rows = np.vstack((np.zeros(12, int), np.eye(12, dtype=int)))
    t0 = time.monotonic()
    products = project_kinetic_sop(model, axes, kinetic_conversion=KIN)
    sop = dict(hamiltonian_cm=modal_product_matrix(products['hamiltonian'], rows),
               coriolis_cm=np.array([modal_product_matrix(t, rows) for t in products['coriolis']]),
               rotational_cm=np.array([[modal_product_matrix(t, rows) for t in row]
                                        for row in products['rotational']]))
    sop_seconds = time.monotonic()-t0
    direct = {key: np.zeros_like(array, dtype=complex) for key, array in sop.items()}
    count = 3**12
    t0 = time.monotonic()
    max_metric_error = max_geometry_error = 0.
    for begin in range(0, count, 1024):
        ids = np.column_stack(np.unravel_index(np.arange(begin, min(begin+1024, count)), (3,)*12))
        native = np.column_stack([axis['native_points'][ids[:, i]] for i, axis in enumerate(axes)])
        jacobian = np.column_stack([axis['native_jacobian'][ids[:, i]] for i, axis in enumerate(axes)])
        ell = np.column_stack([axis['log_volume_gradient'][ids[:, i]] for i, axis in enumerate(axes)])
        xyz, tangent = model.geometry(native)
        independent = cartesian_internal_rotation_metric_grid(xyz, old.masses, tangent)['kinetic_cm']
        fullscale = np.column_stack((1/jacobian, np.ones((len(ids), 3))))
        metric = independent*fullscale[:, :, None]*fullscale[:, None, :]
        # The reference metric is built by inverting the full covariant
        # Cartesian Jacobian, independently of B and its SOP algebra.
        if begin == 0:
            B = model.gradient(native)
            gram = KIN*np.einsum('paj,j,pbj->pab', B, 1/np.repeat(old.masses, 3), B)
            max_metric_error = float(np.max(abs(gram-independent))/np.max(abs(independent)))
        y = x[ids]
        oldq = y@A.T
        olds, _ = old.valence(oldq)
        max_geometry_error = max(max_geometry_error, float(np.max(abs(old.raw(olds)[0]*BOHR-xyz))))
        local = [value[ids[:, i]][:, rows[:, i]] for i in range(12)]
        b = np.prod(np.stack(local), axis=0)
        derivatives = []
        for i in range(12):
            part = derivative[ids[:, i]][:, rows[:, i]]
            for j in range(12):
                if i != j:
                    part = part*local[j]
            derivatives.append(part-.5*ell[:, i, None]*b)
        d = np.stack(derivatives, axis=1)
        flux = np.einsum('pij,pjk->pik', metric[:, :12, :12], d, optimize=True)
        direct['hamiltonian_cm'] += .5*np.einsum('pik,pil->kl', d.conj(), flux, optimize=True)
        mixed = np.einsum('pia,pik->pak', metric[:, :12, 12:], d, optimize=True)
        for i in range(3):
            z = mixed[:, i].conj().T@b
            direct['coriolis_cm'][i] += .5j*(z-z.conj().T)
            for j in range(3):
                direct['rotational_cm'][i, j] += .5*b.conj().T@(metric[:, 12+i, 12+j, None]*b)
        if begin % (1024*128) == 0:
            print('REFERENCE', begin, count, flush=True)
    direct_seconds = time.monotonic()-t0
    errors = {key: float(np.max(abs(sop[key]-direct[key]))) for key in sop}
    relative = {key: errors[key]/max(1., float(np.max(abs(direct[key])))) for key in sop}
    from matrix_pdvci import ContractedModeBasis
    from matrix_rovib.native_rotor import angular_momentum_operators
    from scipy.linalg import eigh
    modes = tuple(ContractedModeBasis(str(i), 'finite-weak-form-qualification',
                  np.array([0., 1.]), 2, 2, 3, {'identity': np.eye(2)}) for i in range(12))
    backend = pdvci_operator_from_modal_products(products['hamiltonian'], modes)
    pdvci = backend.sparse_matrix(tuple(map(tuple, rows))).toarray()
    backend_error = float(np.max(abs(pdvci-sop['hamiltonian_cm'])))
    angular = np.array(angular_momentum_operators(1))
    def j1(operators):
        size = len(rows)
        h = np.kron(operators['hamiltonian_cm'], np.eye(3)).astype(complex)
        h += np.einsum('aij,akl->ikjl', operators['coriolis_cm'], angular).reshape(3*size, 3*size)
        h += np.einsum('abij,akm,bml->ikjl', operators['rotational_cm'], angular, angular).reshape(3*size, 3*size)
        return eigh(h, eigvals_only=True)
    j1_error = float(np.max(abs(j1(sop)-j1(direct))))
    # Constant-map transport is exact at every finite amplitude, including F1.
    field_file = a.campaign/'field_curvilinear_fit_derivative_only.npz'
    data = np.load(field_file)
    source = [np.array(0.)]+[data[f'force{i}_cm'] for i in range(1, 5)]
    target = pullback_potential_jet(source, [A]+[np.zeros((12,)*(r+1)) for r in range(2, 5)])
    rng = np.random.default_rng(20261121)
    points = rng.uniform(-1, 1, (31, 12))
    def polynomial(jet, q):
        result = np.full(len(q), float(jet[0]))
        from math import factorial
        for degree, tensor in enumerate(jet[1:], 1):
            labels = 'ijkl'[:degree]
            result += np.einsum(labels+','+','.join('p'+i for i in labels)+'->p',
                                tensor, *([q]*degree), optimize=True)/factorial(degree)
        return result
    potential_error = float(np.max(abs(polynomial(source, points@A.T)-polynomial(target, points))))
    native_field = NativeFluoroethyleneField(a.campaign)
    log_points = u0+points*width
    native_points = np.column_stack((np.exp(log_points[:, :5]),
                                    2*np.arctan(np.exp(log_points[:, 5:9])), log_points[:, 9:]))
    native_potential, native_dipole, rotation = native_field.values(native_points)
    back = np.einsum('pi,pij->pj', native_dipole, rotation)
    dipole_error = float(np.max(abs(back-native_field.source.dipole(points@A.T))))
    native_value_error = float(np.max(abs(native_potential-polynomial(source, points@A.T))))
    report = dict(host=host, protocol='bond-fixed-exact-sop-CH2CHF-12D.v1',
                  modes=12, quantum_test_functions=len(rows), complete_reference_quadrature_points=count,
                  quadrature_order_per_axis=3, all_coordinates_varied=True,
                  spectral_basis_convergence_test=False,
                  operator_errors_cm=errors, operator_relative_errors=relative,
                  point_metric_relative_error=max_metric_error,
                  pdvci_backend_matrix_error_cm=backend_error,
                  finite_space_J1_eigenvalue_error_cm=j1_error,
                  geometry_error_angstrom=max_geometry_error,
                  potential_linear_transport_error_cm=potential_error,
                  native_field_potential_error_cm=native_value_error,
                  native_eckart_dipole_transport_error_D=dipole_error,
                  source_linear_force_norm_cm=float(np.linalg.norm(source[1])),
                  finite_sop_product_terms=sum(len(v.terms) for v in model.metric_sop().values()),
                  one_dimensional_quadrature_nodes=36,
                  sop_projection_seconds=sop_seconds, independent_tensor_reference_seconds=direct_seconds,
                  total_seconds=time.monotonic()-start, electronic_evaluations=0,
                  stochastic_quadrature=False, metric_taylor_expansion=False,
                  field_sha256=hashlib.sha256(field_file.read_bytes()).hexdigest(),
                  reference_sha256=hashlib.sha256(reference_file.read_bytes()).hexdigest())
    report['implementation_sha256'] = hashlib.sha256(Path(inspect.getfile(BondFixedKinetic)).read_bytes()).hexdigest()
    report['driver_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['native_field_adapter_sha256'] = hashlib.sha256(Path(inspect.getfile(NativeFluoroethyleneField)).read_bytes()).hexdigest()
    report['passed'] = bool(max(relative.values()) < 2e-11 and max_metric_error < 2e-11
                            and max_geometry_error < 2e-12 and potential_error < 2e-8
                            and backend_error < 2e-8 and j1_error < 2e-7
                            and native_value_error < 2e-8 and dipole_error < 2e-12)
    np.savez_compressed(a.output/'fluoroethylene_native_sop_qualification.npz', **sop,
                        **{'direct_'+k: v for k, v in direct.items()}, configurations=rows)
    (a.output/'fluoroethylene_native_sop_verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
