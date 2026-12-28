"""Numerical calibration of the mapped measure against analytic oscillators."""
import json
import os
import numpy as np
from fit_three_hydrogen_surface import BASE, save
from matrix_dvr.coordinate_domains import TriangularGaussianDomain, surface_from_cartesian_jet_grid
from matrix_dvr.coordinate_grids import confined_dvr_grid
from matrix_dvr.lam_metric import lam_rotation_surface_from_metric_tensors, ROTATIONAL_FACTOR_MHZ_AMU_ANGSTROM2
from matrix_rovib.lam_rotation import solve_lam_rotation, read_lam_rotation_surface


def main():
    if 'oracle' not in os.uname().nodename and os.uname().nodename != 'Mac.homenet.telecomitalia.it':
        raise RuntimeError('Remote numerical calibration only')
    folder = BASE / os.environ.get('FAM_DOMAIN_CALIBRATION_OUT', 'mapped_measure_qualification')
    reports = []
    factor = ROTATIONAL_FACTOR_MHZ_AMU_ANGSTROM2
    for dimension, sizes in ((2, (61, 81, 101)), (3, (31, 41, 51))):
        taper = np.zeros((dimension, dimension))
        taper[0, 1] = .6
        if dimension == 3:
            taper[0, 2], taper[1, 2] = .1, .2
        shear = np.zeros_like(taper)
        shear[0, 1] = float(os.environ.get('FAM_DOMAIN_CALIBRATION_SHEAR', '0'))
        domain = TriangularGaussianDomain(np.full(dimension, 6.), taper, shear)
        rows = []
        for size in sizes:
            axes = tuple(confined_dvr_grid(-1., 1., size) for _ in range(dimension))
            t = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
            q, J = domain.evaluate(t)
            shape = (size,)*dimension
            inertia = np.broadcast_to(factor*np.eye(3), shape+(3, 3))
            coupling = np.zeros(shape+(3, dimension))
            internal = factor*np.einsum('...ai,...aj->...ij', J, J)
            surface = lam_rotation_surface_from_metric_tensors(axes, (q*q).sum(axis=-1),
                inertia, coupling, internal, periodic=(False,)*dimension)
            result = solve_lam_rotation(surface, j_values=(0,), lam_state_count=4,
                level_count=4, diagonalizer_backend='arpack', primitive_basis='dvr')
            rows.append(dict(grid=size, energy=float(result.basis.energies_MHz[0]),
                             exact_infinite_domain_energy=dimension))
        h2 = (2/(np.array(sizes)+1))**2
        energies = np.array([row['energy'] for row in rows])
        limits = [float(np.linalg.solve(np.column_stack([np.ones(2), h2[i:i+2]]),
                                        energies[i:i+2])[0]) for i in range(2)]
        reports.append(dict(dimension=dimension, variants=rows,
            pairwise_h2_limits=limits, limit_error=limits[-1]-dimension,
            passed=bool(abs(limits[-1]-dimension) < 1e-3
                        and abs(energies[-1]-dimension) < abs(energies[0]-dimension))))
        save(folder/'oscillator_results.json', reports)
    # Identity pullback must reproduce the existing Cartesian-jet construction.
    source = BASE/'DVR_3D_combined_H_v3'
    old = read_lam_rotation_surface(source/'grid35x33x67_surface.npz')
    cache = np.load(source/'grid35x33x67_native_geometry.npz')
    masses = np.load(BASE/'chart_3D.npz')['masses_amu']
    rebuilt = surface_from_cartesian_jet_grid(old.coordinates, old.potential_MHz, masses,
        cache['geometry_A'], cache['tangents_A_per_q'], periodic=old.periodic)
    errors = {name: float(np.max(abs(np.asarray(getattr(old, name))-getattr(rebuilt, name))))
              for name in ('F_MHz', 'rho', 'R_MHz', 'geometric_potential_MHz')}
    passed = all(row['passed'] for row in reports) and max(errors.values()) < 1e-5
    save(folder/'qualification.json', dict(passed=bool(passed),
        oscillator_calibration=reports, identity_pullback_max_errors=errors,
        new_QM_jobs=0, molecular_domain_convergence_qualified=False))
    print(json.dumps(dict(passed=bool(passed), oscillator=reports, identity_errors=errors)), flush=True)
    if not passed:
        raise RuntimeError('Mapped-measure calibration failed')


if __name__ == '__main__':
    main()
