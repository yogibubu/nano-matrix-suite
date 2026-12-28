"""Direct constrained S2 DVR including the fast even conditional coordinate.

The existing periodic surfaces and full curvilinear sine-DVR owner are reused.
Mode 23 is quantized explicitly: neither its zero-point energy nor an
approximate Born--Huang correction is added to this Hamiltonian.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from matrix_chem.primitive_coordinates import Primitive, eval_primitive
from matrix_dvr.affine_periodic import AffinePeriodicHermiteSurface
from matrix_dvr.periodic_fields import PeriodicVectorField
from matrix_dvr.response_bath import PeriodicResponseQuadraticBath
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.full_metric import cartesian_affine_rotation_metric_grid, cartesian_internal_rotation_metric

ROOT = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def save(path, record):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2)+'\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quadrature-check-only', action='store_true',
        help='Certify saved final states on a finer quadrature without rediagonalization')
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    fast = ROOT/'mode23-refined-v2'
    fit = json.loads((fast/'result.json').read_text())
    if not fit['fit_passed'] or not json.loads((ROOT/'coupled-block/bath-fit.json').read_text())['passed']:
        raise ValueError('Both finite-data conditional-field qualifications required')
    chart = np.load(fast/'observations.npz')
    origin = chart['origin_angstrom']; masses = chart['masses_amu']
    D = chart['transform_angstrom'].reshape(len(masses), 3, 4)
    threshold = 1e-4
    omitted_force = float(abs(chart['force_cm'][:, 2]).max())
    omitted_bilinear = float(abs(chart['hessian_cm'][:, :2, 2]).max())
    if max(omitted_force, omitted_bilinear) >= threshold:
        raise ValueError('Measured fast linear/bilinear terms exceed declared truncation threshold')
    scalar_path = ROOT/'inversion-cut/periodic-inversion-fit-v3/periodic_surface.json'
    bath_path = ROOT/'coupled-block/bath-field.json'
    matrix_path = fast/'matrix-log-field.json'
    scalar = AffinePeriodicHermiteSurface.from_dict(json.loads(scalar_path.read_text()))
    bath = PeriodicResponseQuadraticBath.from_dict(json.loads(bath_path.read_text()))
    log_field = PeriodicVectorField.from_dict(json.loads(matrix_path.read_text()))
    reference_hessian = float(chart['hessian_cm'][2, 2, 2])
    provenance = json.loads((ROOT/'inversion-cut/coordinate-provenance-v2.json').read_text())
    primitive = Primitive('dihedral', tuple(i-1 for i in provenance['atoms_1based']))
    out = fast/'four-coordinate-v1'; out.mkdir(exist_ok=True)
    sources = [scalar_path, bath_path, matrix_path, fast/'observations.npz']
    manifest = dict(host=socket.getfqdn(), source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        model='periodic inversion, two conditional odd harmonic directions, one conditional even harmonic direction',
        coordinate_parent_modes_1based=[1, 4, 8, 23], primary_coordinate='frozen inversion chord, not the exact parent normal mode',
        complete_four_coordinate_kinetic=True, full_internal_rotation_volume=True,
        fast_coordinate_quantized_explicitly=True, adiabatic_ZPE_added=False, Born_Huang_term_added=False,
        omitted_fast_force_maximum_cm=omitted_force, omitted_fast_bilinear_maximum_cm=omitted_bilinear,
        omitted_fast_linear_bilinear_threshold_cm=threshold,
        unmeasured_terms='transverse cubic/quartic and other off-path higher terms omitted as model truncation',
        fixed_electronic_sample_count=5, new_electronic_evaluations=0, memory_gb=128, BLAS_threads=4,
        scope='four-coordinate constrained nuclear model; not a complete two-surface anharmonic optical spectrum')
    if (out/'manifest.json').exists() and json.loads((out/'manifest.json').read_text()) != manifest:
        raise ValueError('Checkpoint Hamiltonian identity changed')
    save(out/'manifest.json', manifest)
    check = np.array([[0., 0., 0., 0.], [1., .2, -.3, .4]])
    batched = cartesian_affine_rotation_metric_grid(origin, masses, D, check)
    direct = [cartesian_internal_rotation_metric(origin+np.einsum('ias,s->ia', D, q), masses, D,
        np.zeros(D.shape+(4,))) for q in check]
    errors = dict(kinetic=float(abs(batched['kinetic_cm']-np.array([m['kinetic_cm'] for m in direct])).max()),
        volume=float(abs(batched['log_volume_gradient']-np.array([m['log_volume_gradient'] for m in direct])).max()))
    if max(errors.values()) > 1e-9:
        raise ValueError('General batched/scalar affine metric disagreement')
    save(out/'metric-owner-comparison.json', errors)
    runs = []
    controls = [('pilot', 3., 5., 5.5, (32, 8, 8, 10), (80, 20, 20, 24)),
        ('basis', 3., 5., 5.5, (48, 12, 12, 14), (112, 28, 28, 32)),
        ('domain', 3.5, 6., 6., (56, 14, 14, 16), (128, 32, 32, 36))]
    progress_path = out/'progress.json'
    if args.quadrature_check_only:
        if not (out/'domain.json').exists():
            raise ValueError('Completed final-domain checkpoint required')
        controls = [('quadrature-check', 3.5, 6., 6., (56, 14, 14, 16), (144, 36, 36, 40))]
        progress_path = out/'quadrature-progress.json'
    for name, wall, slow_wall, fast_wall, counts, quadrature in controls:
        record = out/(name+'.json')
        if record.exists():
            runs.append(json.loads(record.read_text())); continue
        save(progress_path, dict(status='running', current=name, completed=len(runs), total=len(controls)))
        start = perf_counter(); cache = {}
        def metric_fields(points):
            # The solver calls both callbacks on the same quadrature bank.
            if 'kinetic' not in cache:
                kinetic = np.empty((len(points), 4, 4)); volume = np.empty((len(points), 4))
                for first in range(0, len(points), 32768):
                    last = min(first+32768, len(points))
                    value = cartesian_affine_rotation_metric_grid(origin, masses, D, points[first:last])
                    kinetic[first:last] = value['kinetic_cm'][:, :4, :4]
                    volume[first:last] = value['log_volume_gradient']
                cache.update(kinetic=kinetic, volume=volume)
            return cache
        def potential(points):
            t, inverse = np.unique(points[:, 0], return_inverse=True)
            angle = np.array([np.angle(np.exp(1j*(eval_primitive(primitive, origin+x*D[:, :, 0])
                -provenance['planar_angle_radian']))) for x in t])
            v = scalar.evaluate((angle-provenance['reference_displacement_radian'])[:, None], allow_extrapolation=True)
            conditional = bath.evaluate(angle[:, None], derivatives=False)
            h23 = reference_hessian*np.exp(log_field.evaluate(angle[:, None])[:, 0])
            b = points[:, 1:3]
            return (v[inverse]+np.einsum('pi,pi->p', conditional['force'][inverse], b)
                +.5*np.einsum('pi,pij,pj->p', b, conditional['hessian'][inverse], b)
                +.5*h23[inverse]*points[:, 3]**2)
        bounds = [[-wall, wall], [-slow_wall, slow_wall], [-slow_wall, slow_wall], [-fast_wall, fast_wall]]
        operator = CurvilinearSineDVR(bounds, counts, quadrature,
            lambda q: metric_fields(q)['kinetic'], lambda q: metric_fields(q)['volume'], potential)
        preparation = perf_counter()-start
        if args.quadrature_check_only:
            with np.load(out/'domain.npz') as checkpoint:
                solution = {key: checkpoint[key] for key in checkpoint.files}
            vectors = solution['eigenvectors']
            action = operator @ vectors
            energies = np.einsum('ij,ij->j', vectors, action)
            solution['energies_cm'] = energies
            solution['residuals_cm'] = np.linalg.norm(action-vectors*energies[None, :], axis=0)
        else:
            solution = operator.solve(levels=4, tolerance=1e-9, maximum_iterations=5000)
        waves = operator.quadrature_wavefunctions(solution['eigenvectors'])
        walls = np.array([wall, slow_wall, slow_wall, fast_wall])
        edge = np.any(abs(operator.points) > .9*walls, axis=1)
        source = abs(operator.points[:, 0]) > 1.5
        e = solution['energies_cm']
        row = dict(name=name, bounds=bounds, basis_counts=list(counts), quadrature=list(quadrature),
            dimension=int(np.prod(counts)), energies_cm=e.tolist(), excitation_energies_cm=(e-e[0]).tolist(),
            maximum_residual_cm=float(max(solution['residuals_cm'])),
            probability_outer_ten_percent=np.sum(abs(waves[edge])**2, axis=0).tolist(),
            probability_outside_primary_source_envelope=np.sum(abs(waves[source])**2, axis=0).tolist(),
            source_probability_scope='quadrature estimate; no off-path electronic validation',
            preparation_seconds=preparation, total_seconds=perf_counter()-start)
        if args.quadrature_check_only:
            previous = np.array(json.loads((out/'domain.json').read_text())['energies_cm'])
            row.update(method='saved-state Rayleigh quotients and complete residuals; no eigensolve',
                energy_increments_cm=(e-previous).tolist(),
                absolute_residual_tolerance_cm=.001,
                quadrature_check_passed=bool(max(abs(e-previous)) < .001 and max(solution['residuals_cm']) < .001),
                scope='fixed basis/domain quadrature check; no claim of off-path electronic validation')
        np.savez_compressed(out/(name+'.npz'), **{k: v for k, v in solution.items() if k != 'diagnostics'})
        save(record, row); runs.append(row); print(json.dumps(row), flush=True)
        cache.clear()
        del operator, solution, waves
    if args.quadrature_check_only:
        save(progress_path, dict(status='completed', completed=len(runs), total=len(controls)))
        return
    difference = np.array(runs[-1]['energies_cm'])-runs[-2]['energies_cm']
    save(out/'result.json', dict(manifest=manifest, runs=runs, last_energy_increment_cm=difference.tolist(),
        first_interval_cm=runs[-1]['excitation_energies_cm'][1],
        first_two_levels_last_increment_below_1cm=bool(max(abs(difference[:2])) < 1.),
        scope='constrained-model numerical checks; not all-mode molecular or two-surface optical convergence'))
    save(out/'progress.json', dict(status='completed', completed=len(runs), total=len(controls)))


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
