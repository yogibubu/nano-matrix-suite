"""Prepare a full molecular SOP, retaining the acquired PES and exact kinetics."""
import argparse
import hashlib
import json
import pickle
import time
from itertools import combinations_with_replacement
from math import factorial
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian
from full_metric_benchmark_common import require_compute_host, lobatto
from fluoroethylene_polyspherical_field import NativeFluoroethyleneField
from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2 as KIN
from matrix_trinity.polyspherical_kinetic import project_kinetic_sop, ModalProduct
from matrix_trinity.reference_consistent_composite import pullback_potential_jet
from matrix_trinity.vibrational_dmrg import TensorProductTerm, compressed_product_sum_mpo


def model_axes(field, data, grid, levels, width):
    n = 12
    s0 = field.native_reference
    B = field.kinetic.gradient(s0)
    g = KIN*(B/np.repeat(field.kinetic.masses, 3)[None])@B.T
    h = np.r_[s0[:5], np.sin(s0[5:9]), np.ones(3)]
    gu = g[:n, :n]/h[:, None]/h[None, :]
    L = field.normal_map
    hu = L.T@data['force2_cm']@L
    value, vector = eigh(gu)
    sqrtg = (vector*np.sqrt(value))@vector.T
    omega2, normal = eigh(sqrtg@hu@sqrtg)
    if np.any(omega2 <= 0):
        raise ValueError('The actual molecular reference Hessian is not positive')
    covariance = .5*sqrtg@(normal/np.sqrt(omega2))@normal.T@sqrtg
    scale = np.sqrt(2*np.diag(covariance))
    A = L*scale[None, :]
    source = [np.array(0.)]+[data[f'force{i}_cm'] for i in range(1, 5)]
    jet = pullback_potential_jet(source, [A]+[np.zeros((n,)*(r+1)) for r in range(2, 5)])
    coordinate, weights, derivative = lobatto(grid, (-width, width))
    axes, energies = [], []
    for i in range(n):
        u = field.log_reference[i]+scale[i]*coordinate
        if i < 5:
            native = np.exp(u)
            jac = scale[i]*native
            ell = np.full(grid, 3*scale[i])
        elif i < 9:
            native = 2*np.arctan(np.exp(u))
            jac = scale[i]*np.sin(native)
            ell = 2*scale[i]*np.cos(native)
        else:
            native, jac, ell = u, np.full(grid, scale[i]), np.zeros(grid)
        points = np.tile(s0, (grid, 1))
        points[:, i] = native
        row = field.kinetic.gradient(points)[:, i]
        kinetic = KIN*np.sum(row**2/np.repeat(field.kinetic.masses, 3), axis=1)/jac**2
        potential = sum(jet[k][(i,)*k]*coordinate**k/factorial(k) for k in range(1, 5))
        p = derivative-.5*np.diag(ell)
        local = .5*p.T@(kinetic[:, None]*p)+np.diag(potential)
        e, v = eigh(local[1:-1, 1:-1], subset_by_index=(0, levels-1))
        values = np.zeros((grid, levels))
        values[1:-1] = v
        axes.append(dict(native_points=native, native_jacobian=jac, log_volume_gradient=ell,
                         values=values, derivatives=derivative@values,
                         computational_points=coordinate, weights=weights,
                         potential_cut_cm=potential, metric_cut_cm=kinetic))
        energies.append(e)
    correlation = covariance/np.sqrt(np.diag(covariance)[:, None]*np.diag(covariance)[None, :])
    order = []
    for ids in (np.arange(9), np.arange(9, 12)):
        adjacency = abs(correlation[np.ix_(ids, ids)]-np.eye(len(ids)))
        _, directions = eigh(laplacian(adjacency))
        order.extend(ids[np.argsort(directions[:, 1])].tolist())
    return axes, np.array(energies), jet, scale, A, np.array(order), np.sqrt(omega2), correlation


def potential_products(jet, axes):
    n = len(axes)
    moments = []
    for axis in axes:
        y, value = axis['computational_points'], axis['values']
        moments.append([np.eye(value.shape[1])]+[value.T@(y[:, None]**p*value) for p in range(1, 5)])
    result = []
    for degree in range(1, 5):
        for indices in combinations_with_replacement(range(n), degree):
            powers = np.bincount(indices, minlength=n)
            coefficient = jet[degree][indices]/np.prod([factorial(int(p)) for p in powers])
            if coefficient != 0:
                result.append(ModalProduct(float(coefficient), tuple((i, moments[i][p])
                                                                     for i, p in enumerate(powers) if p)))
    return result


def tensor_terms(terms, dimensions, order, *, rotation=None):
    output = []
    for term in terms:
        coefficient = term.coefficient
        factors = [np.eye(d) for d in dimensions]
        for i, matrix in term.factors:
            factors[i] = matrix
        factors = [factors[i] for i in order]
        if rotation is not None:
            factors.append(rotation)
        real = []
        for factor in factors:
            if not np.iscomplexobj(factor) or not np.any(factor.imag):
                real.append(factor.real)
            elif not np.any(factor.real):
                real.append(factor.imag)
                coefficient *= 1j
            else:
                real.append(factor)
        if abs(complex(coefficient).imag) < 1e-14:
            coefficient = complex(coefficient).real
        output.append(TensorProductTerm(coefficient, tuple(real)))
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--field', default='curvilinear_fit_derivative_only_tracecal4')
    p.add_argument('--grid', type=int, default=48)
    p.add_argument('--levels', type=int, default=12)
    p.add_argument('--width', type=float, default=5.5)
    p.add_argument('--operator-tolerance', type=float, default=1e-5)
    a = p.parse_args()
    host = require_compute_host()
    a.output.mkdir(parents=True, exist_ok=True)
    field_file = a.campaign/f'field_{a.field}.npz'
    data = np.load(field_file)
    field = NativeFluoroethyleneField(a.campaign, a.field)
    start = time.monotonic()
    input_id = dict(field_sha256=hashlib.sha256(field_file.read_bytes()).hexdigest(),
                    grid=a.grid, levels=a.levels, width=a.width,
                    operator_tolerance=a.operator_tolerance,
                    producer='exact-native-kinetic-p4-modal.v1')
    identity = a.output/'input_identity.json'
    if identity.exists() and json.loads(identity.read_text()) != input_id:
        raise ValueError('Output directory belongs to different frozen inputs')
    identity.write_text(json.dumps(input_id, indent=2)+'\n')
    cache = a.output/'modal_operators.pkl'
    if cache.exists():
        model = pickle.loads(cache.read_bytes())
        print('RESUMED_MODAL_OPERATORS', flush=True)
    else:
        axes, e, jet, scale, A, order, omega, correlation = model_axes(field, data, a.grid, a.levels, a.width)
        kinetic = project_kinetic_sop(field.kinetic, axes, kinetic_conversion=KIN)
        potential = potential_products(jet, axes)
        model = dict(axes=axes, cut_energies_cm=e, kinetic=kinetic, potential=potential,
                     normal_map=A, scale=scale, order=order, harmonic_frequencies_cm=omega,
                     harmonic_correlation=correlation, field_label=a.field, input_id=input_id)
        with cache.open('wb') as f:
            pickle.dump(model, f, pickle.HIGHEST_PROTOCOL)
        print('MODAL_OPERATORS', omega.tolist(), 'ORDER', order.tolist(), 'TERMS', len(kinetic['hamiltonian'])+len(potential), flush=True)
    mpo_cache = a.output/'hamiltonian_mpo.pkl'
    if not mpo_cache.exists():
        terms = tensor_terms(model['kinetic']['hamiltonian']+model['potential'],
                             [a.levels]*12, model['order'])
        def progress(record):
            print('MPO', json.dumps(record), flush=True)
        operator, report = compressed_product_sum_mpo(terms, operator_error_tolerance=a.operator_tolerance,
                maximum_workspace_bytes=64*1024**3, checkpoint=a.output/'mpo_construction.pkl', callback=progress)
        if not report['qualified']:
            raise ValueError('MPO compression did not meet the absolute operator error budget')
        with mpo_cache.open('wb') as f:
            pickle.dump(operator, f, pickle.HIGHEST_PROTOCOL)
        (a.output/'mpo_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('PREPARED', host, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    main()
