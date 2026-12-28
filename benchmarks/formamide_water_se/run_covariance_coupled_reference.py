"""Quantize a complete mixed reference and optionally a local scalar-PES pilot.

This is a local frozen-metric control, not a periodic rovibrational calculation
or an SE fit. No electronic evaluator is imported and no QM can be acquired.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--active-count', type=int, default=4)
    parser.add_argument('--kinetic-conversion', type=float, required=True)
    parser.add_argument('--surface', type=Path)
    parser.add_argument('--active-total', type=int, default=3)
    parser.add_argument('--bath-total', type=int, default=1)
    parser.add_argument('--quadrature', type=int, default=11)
    parser.add_argument('--state-count', type=int, default=4)
    args = parser.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from scipy.linalg import eigh
    from scipy.sparse.linalg import eigsh
    from scipy.special import eval_hermite, gammaln
    from numpy.polynomial.hermite import hermgauss
    from matrix_trinity.covariance_adapted_bath import (
        covariance_adapted_frame, coupled_number_hamiltonian, oscillator_annihilators)
    from matrix_trinity.coupled_bath_galerkin import _TensorSumOperator
    from matrix_trinity.kinetic_bath_response import _normal
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists():
        raise FileExistsError('Completed coupled calculation is preserved')
    def save(name, value):
        tmp = out/(name+'.tmp')
        tmp.write_text(json.dumps(value, indent=2)+'\n')
        tmp.replace(out/name)
    def status(stage, **kw):
        save('status.json', dict(stage=stage, new_QM=0, **kw))
        print(stage, kw, flush=True)
    z = np.load(args.reference)
    force = z['full_force_cm']
    kinetic = np.linalg.inv(z['full_covariant_mass_metric'])*args.kinetic_conversion
    d = args.active_count
    frame = covariance_adapted_frame(kinetic, force, d)
    request = dict(schema='matrix.benchmark.covariance_coupled_reference.v1',
                   reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                   surface_sha256=None if args.surface is None else hashlib.sha256(args.surface.read_bytes()).hexdigest(),
                   driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   active_total=args.active_total, bath_total=args.bath_total,
                   quadrature=args.quadrature, active_count=d,
                   owner_sha256={Path(inspect.getsourcefile(owner)).name:
                       hashlib.sha256(Path(inspect.getsourcefile(owner)).read_bytes()).hexdigest()
                       for owner in (covariance_adapted_frame, _TensorSumOperator, _normal)},
                   kinetic_conversion=args.kinetic_conversion, new_QM=0)
    request_path = out/'request.json'
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise ValueError('Immutable coupled-reference request changed')
    save('request.json', request)
    status('quantizing_complete_harmonic_reference')
    # A complete one-quantum manifold is invariant under every mixed term.
    harmonic = coupled_number_hamiltonian(frame, 1, 1)
    h = harmonic['hamiltonian']
    nb = harmonic['bath_dimension']
    indices = [0] + [i*nb for i in range(1, harmonic['active_dimension'])] + list(range(1, nb))
    columns = []
    for index in indices:
        vector = np.zeros(h.shape[0]); vector[index] = 1
        columns.append((h @ vector)[indices])
    one_quantum = np.column_stack(columns)
    frequencies = eigh(one_quantum, eigvals_only=True)[1:]
    closure = float(abs(frequencies-frame['frequencies_cm']).max())
    vacuum = np.zeros(h.shape[0]); vacuum[0] = 1
    vacuum_error = float(np.linalg.norm(h @ vacuum))
    full_covariance = frame['covariance']
    # Compare the earlier static induced-mass active approximation, not the
    # principal subblock of the inverse complete metric.
    _, q_reduced, _ = _normal(
        args.kinetic_conversion*np.linalg.inv(z['full_covariant_mass_metric'][:d, :d]), force[:d, :d])
    split_covariance = q_reduced @ q_reduced.T/2
    harmonic_report = dict(complete_modes=len(force), fields_removed=False,
        quantized_one_quantum_frequency_error_cm=closure,
        vacuum_residual_cm=vacuum_error, zero_point_cm=frame['zero_point_cm'],
        active_rms_complete=np.sqrt(np.diag(full_covariance)[:d]).tolist(),
        active_rms_static_split=np.sqrt(np.diag(split_covariance)).tolist(),
        active_covariance_complete=full_covariance[:d, :d].tolist(),
        active_covariance_static_split=split_covariance.tolist(),
        canonical_error=frame['canonical_error'],
        active_bath_coordinate_leakage=frame['active_bath_coordinate_leakage'])
    save('harmonic_reference.json', harmonic_report)
    if closure > 1e-7 or vacuum_error > 1e-8:
        raise ValueError('Complete coupled quantum reference failed')
    np.savez_compressed(out/'canonical_frame.npz', **{k: v for k, v in frame.items() if isinstance(v, np.ndarray)})
    result = dict(request=request, harmonic_reference=harmonic_report,
                  scope='Local linear complete-field quantum control; no angular exchange boundary conditions or finite-J rotation',
                  final_DeltaVib_ready=False, SE_ready=False)
    if args.surface is not None:
        if args.quadrature <= args.active_total:
            raise ValueError('Quadrature must integrate the active polynomial overlaps')
        from matrix_dvr.periodic_hermite import periodic_surface_from_dict
        surface = periodic_surface_from_dict(json.loads(args.surface.read_text()))
        states, _ = oscillator_annihilators(d, args.active_total)
        node, weight = hermgauss(args.quadrature)
        meshes = np.meshgrid(*([node]*d), indexing='ij')
        points = np.stack([a.ravel() for a in meshes], axis=1)
        wm = np.meshgrid(*([weight/np.sqrt(np.pi)]*d), indexing='ij')
        weights = np.prod(np.stack(wm), axis=0).ravel()
        values = np.ones((len(points), len(states)))
        for axis in range(d):
            for column, occupation in enumerate(states):
                n = occupation[axis]
                values[:, column] *= eval_hermite(n, points[:, axis])*np.exp(-.5*(n*np.log(2)+gammaln(n+1)))
        u = values*np.sqrt(weights)[:, None]
        gram_error = float(abs(u.T@u-np.eye(len(states))).max())
        if gram_error > 1e-8:
            raise ValueError('Active quadrature is not orthonormal')
        physical = points @ frame['active_map'].T
        v0 = float(surface.evaluate(np.zeros((1, d)), allow_extrapolation=True)[0])
        potential = []
        status('contracting_analytic_scalar', points=len(points), active_basis=len(states))
        for start in range(0, len(points), 256):
            potential.extend(surface.evaluate(physical[start:start+256], allow_extrapolation=True).tolist())
        potential = np.array(potential)-v0
        # Full reference force is statically block diagonal in this input chart.
        # Only the explicit active quadratic is replaced; every mixed kinetic
        # term and all harmonic bath coordinates remain in the Hamiltonian.
        off = float(abs(force[:d, d:]).max())
        if off > 1e-7:
            raise ValueError('Scalar minimum replacement requires a static-mean reference force')
        delta = potential-.5*np.einsum('gi,ij,gj->g', physical, force[:d, :d], physical)
        correction = u.T @ (delta[:, None]*u)
        coupled = coupled_number_hamiltonian(frame, args.active_total, args.bath_total,
                                             active_potential_cm=correction)
        operator = coupled['hamiltonian']
        status('solving_local_coupled_pilot', dimension=operator.shape[0])
        e, vec = eigsh(operator, k=args.state_count, which='SA', tol=1e-10)
        order = np.argsort(e); e = e[order]; vec = vec[:, order]
        residual = np.linalg.norm(operator@vec-vec*e, axis=0)
        if max(residual) > 1e-6:
            raise ValueError('Local coupled eigenvectors did not reach the declared residual')
        ground = vec[:, 0].reshape(len(states), coupled['bath_dimension'])
        probability = np.sum(abs(u @ ground)**2, axis=1)
        probability /= probability.sum()
        rms = np.sqrt(np.einsum('g,gi,gi->i', probability, physical, physical))
        pilot = dict(energies_relative_to_harmonic_ZPE_cm=e.tolist(),
                     eigen_residual_cm=residual.tolist(), active_rms=rms.tolist(),
                     active_basis=len(states), bath_basis=coupled['bath_dimension'],
                     quadrature_gram_error=gram_error,
                     water_probability_outside_one_exchange_cell=float(probability[abs(physical[:, -1])>np.pi/2].sum()),
                     model='Local frozen complete metric plus analytic relaxed scalar; unwrapped angular coordinates',
                     qualified_for_periodic_DeltaVib=False)
        result['local_anharmonic_pilot'] = pilot
        np.savez_compressed(out/'local_pilot.npz', energies_cm=e, vectors=vec,
                            active_occupations=np.array(states), physical_points=physical,
                            quadrature_probability=probability,
                            active_potential_correction_cm=correction)
    save('result.json', result)
    status('complete', final_DeltaVib_ready=False)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
