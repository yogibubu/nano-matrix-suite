"""Matched rotational response of a saved local coupled nuclear pilot.

The harmonic control uses the same product cutoff, reference jets and complete
resolvent. Its subtraction changes a rotational observable only. No force-field
mode is deleted and no finite-J exchange splitting or final SE is inferred.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('reference', 'pilot', 'jets', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--surface', type=Path)
    a = p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from matrix_trinity.covariance_adapted_bath import (
        covariance_adapted_frame, coupled_number_hamiltonian, quadratic_coordinate_terms)
    from matrix_trinity.coupled_bath_galerkin import CoupledBathGalerkin
    report = json.loads((a.pilot/'result.json').read_text())
    request = report['request']; z = np.load(a.reference); jets = np.load(a.jets)
    if min(request['active_total'], request['bath_total']) < 2:
        raise ValueError('The harmonic Coriolis response requires the complete two-quantum manifold in both factors')
    frame = covariance_adapted_frame(request['kinetic_conversion']*np.linalg.inv(z['full_covariant_mass_metric']),
                                     z['full_force_cm'], request['active_count'])
    saved = np.load(a.pilot/'local_pilot.npz')
    # Recover the immutable active matrix saved by the nuclear contraction.
    if 'active_potential_correction_cm' in saved:
        v = saved['active_potential_correction_cm']
    else:
        # Old completed contractions are immutable. Reconstruct just their
        # active matrix, then require the saved eigenpair to remain a qualified
        # eigenpair of the reconstructed Hamiltonian before using its response.
        if a.surface is None or hashlib.sha256(a.surface.read_bytes()).hexdigest() != request['surface_sha256']:
            raise ValueError('Matching analytic scalar required to replay an older contraction')
        from scipy.special import eval_hermite, gammaln
        from numpy.polynomial.hermite import hermgauss
        from matrix_dvr.periodic_hermite import periodic_surface_from_dict
        surface = periodic_surface_from_dict(json.loads(a.surface.read_text()))
        node, weight = hermgauss(request['quadrature'])
        d = frame['active_count']
        mesh = np.meshgrid(*([node]*d), indexing='ij')
        points = np.stack([x.ravel() for x in mesh], axis=1)
        wm = np.meshgrid(*([weight/np.sqrt(np.pi)]*d), indexing='ij')
        weights = np.prod(np.stack(wm), axis=0).ravel()
        physical = points @ frame['active_map'].T
        if not np.array_equal(physical, saved['physical_points']):
            raise ValueError('Saved and replayed quadrature geometries differ')
        states = saved['active_occupations']
        u = np.ones((len(points), len(states)))
        for axis in range(d):
            for column, occupation in enumerate(states):
                n = occupation[axis]
                u[:, column] *= eval_hermite(n, points[:, axis])*np.exp(-.5*(n*np.log(2)+gammaln(n+1)))
        u *= np.sqrt(weights)[:, None]
        value0 = surface.evaluate(np.zeros((1, d)), allow_extrapolation=True)[0]
        potential = np.concatenate([surface.evaluate(physical[i:i+256], allow_extrapolation=True)
                                   for i in range(0, len(points), 256)])-value0
        delta = potential-.5*np.einsum('gi,ij,gj->g', physical, z['full_force_cm'][:d, :d], physical)
        v = u.T @ (delta[:, None]*u)
    d = frame['active_count']; n = len(frame['frequencies_cm'])
    total_a, total_b = request['active_total'], request['bath_total']
    qmap, pmap = frame['coordinate_map'], frame['momentum_map']
    linear = []
    for axis in range(3):
        pq = pmap.T @ jets['coriolis_first_cm'][:, axis, :] @ qmap
        linear.append(quadratic_coordinate_terms(d, total_a, total_b, n, momentum_coordinate=pq))
    quadratic = []
    for axis in range(3):
        row = []
        for other in range(3):
            l = qmap.T @ jets['rotation_first_cm'][axis, other]
            s = qmap.T @ jets['rotation_second_cm'][axis, other] @ qmap
            row.append(quadratic_coordinate_terms(d, total_a, total_b, n,
                constant=jets['equilibrium_tensor_cm'][axis, other], linear=l, second=s))
        quadratic.append(tuple(row))
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output/'result.json').exists():
        raise FileExistsError('Completed local rotational response is preserved')
    results = {}
    for name, correction in (('harmonic', None), ('anharmonic', v)):
        nuclear = coupled_number_hamiltonian(frame, total_a, total_b, active_potential_cm=correction)
        h = nuclear['hamiltonian']
        if name == 'harmonic':
            energy = 0.; vector = np.zeros(h.shape[0]); vector[0] = 1
        else:
            energy = saved['energies_cm'][0]; vector = saved['vectors'][:, 0]
        engine = CoupledBathGalerkin(h, tuple(linear), tuple(quadratic),
            nuclear['active_dimension'], nuclear['bath_dimension'], nuclear['bath_occupations'], 0.,
            'Hermitian normal-ordered reference and Weyl rotational polynomials')
        result = engine.rotational_tensor(energy, vector, tolerance=1e-10)
        results[name] = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in result.items()}
        (a.output/(name+'.json')).write_text(json.dumps(results[name], indent=2)+'\n')
        print(name, json.dumps(results[name]), flush=True)
    delta = (np.array(results['anharmonic']['tensor_cm'])-np.array(results['harmonic']['tensor_cm']))*29979.2458
    summary = dict(new_QM=0, results=results, anharmonic_minus_harmonic_tensor_MHz=delta.tolist(),
        diagonal_replacement_ABC_MHz=np.diag(delta).tolist(), replacement_BplusC_MHz=float(delta[1, 1]+delta[2, 2]),
        source_sha256=dict(pilot=hashlib.sha256((a.pilot/'local_pilot.npz').read_bytes()).hexdigest(),
                           reference=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
                           jets=hashlib.sha256(a.jets.read_bytes()).hexdigest(),
                           driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        owner_sha256={Path(inspect.getsourcefile(owner)).name:
            hashlib.sha256(Path(inspect.getsourcefile(owner)).read_bytes()).hexdigest()
            for owner in (quadratic_coordinate_terms, CoupledBathGalerkin)},
        scope='Local frozen-metric coupled control and matched harmonic rotational subtraction; no periodic exchange sectors',
        harmonic_response_complete_two_quantum_manifold=True,
        final_DeltaVib_ready=False, SE_ready=False)
    (a.output/'result.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
