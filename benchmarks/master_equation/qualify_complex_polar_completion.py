"""Fit the approved polar completion and qualify its shared diagonal DVR."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    host = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if host != 'Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root = Path(__file__).resolve().parents[2]
    job = root / 'molecular'
    for source in sorted((root / 'packages').glob('*/src')):
        sys.path.insert(0, str(source))
    import matrix_zaff
    matrix_zaff.__path__.insert(0, str(root / 'packages/matrix-zaff/src/matrix_zaff'))
    import numpy as np
    from scipy.optimize import minimize_scalar, brentq
    from scipy.special import logsumexp
    from matrix_zaff.rigid_orbit_contact import RigidOrbitContactPotential
    from matrix_dvr.anchored_periodic_eg import fit_anchored_periodic_eg
    from matrix_dvr.contact_periodic_eg import ContactCorrectedPeriodicEG
    from matrix_dvr.msr import periodic_rotor_levels

    base = job / 'output/master_equation'
    folder = base / 'polar_completion'
    plan = json.loads((folder / 'plan.json').read_text())
    approval = json.loads((folder / 'approval.json').read_text())
    samples = json.loads((folder / 'samples.json').read_text())
    if not approval['approved'] or approval['plan_sha256'] != digest(folder / 'plan.json'):
        raise ValueError('approval bound to the frozen plan required')
    if samples['plan_sha256'] != digest(folder / 'plan.json') or samples['acquired_new_geometries'] != 4:
        raise ValueError('the four approved observations are required')
    for path, key in ((job / 'input/RC_hessian.npz', 'reference_geometry_sha256'),
                      (job / 'input/RC.json', 'reference_energy_sha256'),
                      (job / 'runtime/energy.dylib', 'library_sha256'),
                      (job / 'runtime/CH5O2_VBMM_2023.checked.f', 'scalar_source_sha256')):
        if digest(path) != plan[key]:
            raise ValueError('source/reference identity changed')
    original_path = base / 'polar_two_node_refinement/samples.json'
    if digest(original_path) != plan['previous_samples_sha256']:
        raise ValueError('previous observations changed')
    old = json.loads(original_path.read_text())['profiles'][0]
    row = samples['profiles'][0]
    q = np.deg2rad(row['coordinates'])
    energy = np.array(row['energies_cm'])
    train = np.ones(len(q), bool)
    train[row['validation_indices']] = False
    if np.array(row['coordinates'])[~train].tolist() != [210., 240.]:
        raise ValueError('both checking roles must be preserved')
    xyz = np.load(job / 'input/RC_hessian.npz')['xyz_A']
    orbit = next(p for p in json.loads((base / 'soft_motion_plan.json').read_text())['profiles']
                 if p['name'] == 'fragment_COM_polar')
    vector = np.average(xyz[6:], axis=0, weights=[15.99491461957, 1.00782503223]) - orbit['pivot_A']
    radial = json.loads((base / 'soft_motions/fit_qualification.json').read_text())['profiles'][0]['model']
    orbit_args = (xyz, (6, 7), orbit['axis'], orbit['pivot_A'], vector)
    prior_terms = (
        dict(family='exp', pair=[7, 1], amplitude_cm=radial['repulsion'],
             reference_A=radial['reference_contact'], width_A_inverse=radial['exponent']),
        *[dict(family='inverse', pair=[7, 1], amplitude_cm=-radial[f'attraction{p}'],
               reference_A=radial['reference_contact'], power=p) for p in (4, 6)])
    prior = RigidOrbitContactPotential(*orbit_args, prior_terms)

    def contacts(width):
        groups = []
        for angular_power, offset in ((0, 0.), (2, 1.)):
            groups.append(tuple(dict(family='exp', pair=[hyd, 6], amplitude_cm=1.,
                reference_A=3., width_A_inverse=width, angle=[0, hyd, 6],
                angular_power=angular_power, cosine_offset=offset) for hyd in (2, 3, 4)))
        for power in (0, 1, 2):
            groups.append((dict(family='exp', pair=[5, 6], amplitude_cm=1., reference_A=3.,
                width_A_inverse=width, angle=[1, 5, 6], angular_power=power, cosine_offset=0.),))
        return groups

    # Identify the compact geometric seed from the pre-extension training data
    # only. Both checking energies are excluded here and from the residual fit.
    oq = np.deg2rad(old['coordinates'])
    ot = np.ones(len(oq), bool)
    ot[old['validation_indices']] = False
    ot &= oq != 0
    target = np.r_[np.array(old['energies_cm'])[ot] - prior.evaluate(oq[ot]),
                   old['reference_gradient_cm'] - prior.evaluate(0., derivative=1),
                   old['reference_curvature_cm'] - prior.evaluate(0., derivative=2)]

    def identify(width, full=False):
        columns = []
        for terms in contacts(width):
            component = RigidOrbitContactPotential(*orbit_args, terms)
            columns.append(np.r_[component.evaluate(oq[ot]), component.evaluate(0., derivative=1),
                                 component.evaluate(0., derivative=2)])
        matrix = np.array(columns).T
        scale = np.linalg.norm(matrix, axis=0)
        coeff = np.linalg.lstsq(matrix / scale, target, rcond=1e-12)[0] / scale
        error = matrix @ coeff - target
        return (coeff, error, np.linalg.cond(matrix / scale)) if full else float(error @ error)

    widths = np.linspace(.3, 4., 150)
    losses = [identify(w) for w in widths]
    candidates = []
    for k in range(1, len(widths) - 1):
        if losses[k] < min(losses[k - 1], losses[k + 1]):
            result = minimize_scalar(identify, bounds=(widths[k - 1], widths[k + 1]),
                                     method='bounded', options={'xatol': 1e-12})
            coeff, error, condition = identify(result.x, True)
            if min(coeff[:2]) >= 0:
                candidates.append((result.fun, result.x, coeff, error, condition))
    if not candidates:
        raise ValueError('no physical contact seed identified on original training constraints')
    cost, width, coeff, seed_error, condition = min(candidates, key=lambda c: c[0])
    fitted_terms = list(prior_terms)
    for amplitude, group in zip(coeff, contacts(width)):
        fitted_terms.extend(dict(t, amplitude_cm=float(amplitude)) for t in group)
    contact = RigidOrbitContactPotential(*orbit_args, tuple(fitted_terms))
    correction, audit = fit_anchored_periodic_eg(q[train], energy[train] - contact.evaluate(q[train]),
        None, reference_energy_cm=0.,
        reference_torque_cm=row['reference_gradient_cm'] - contact.evaluate(0., derivative=1),
        reference_curvature_cm=row['reference_curvature_cm'] - contact.evaluate(0., derivative=2),
        fourier_degree=5, reflection_even=False)
    model = ContactCorrectedPeriodicEG(contact, correction)
    error = model.evaluate(q) - energy
    grid = np.linspace(0., 2 * np.pi, 4097)
    slopes = model.evaluate(grid, derivative=1)
    roots = [brentq(lambda a: model.evaluate(a, derivative=1), a, b)
             for a, b, ga, gb in zip(grid[:-1], grid[1:], slopes[:-1], slopes[1:]) if ga * gb < 0]
    minima = [float(r) for r in roots if model.evaluate(r, derivative=2) > 0]
    gate = plan['max_validation_error_cm']
    passed = bool(max(abs(error)) <= gate and len(minima) == 1)
    if not passed:
        raise ValueError(f'completed polar energy/shape gate fails: {error.tolist()}, minima={minima}')
    model_path = folder / 'periodic_surface.json'
    model_path.write_text(json.dumps(model.to_dict(), indent=2) + '\n')
    # Serialization and analytic-derivative checks evaluate this fitted model only.
    copy = ContactCorrectedPeriodicEG.from_dict(json.loads(model_path.read_text()))
    np.testing.assert_allclose(copy.evaluate(grid), model.evaluate(grid), atol=1e-9)
    step = 1e-5
    derivative_error = max(abs((model.evaluate(grid + step) - model.evaluate(grid - step)) / (2 * step)
                               - model.evaluate(grid, derivative=1)))
    second_error = max(abs((model.evaluate(grid + step, derivative=1) - model.evaluate(grid - step, derivative=1)) / (2 * step)
                           - model.evaluate(grid, derivative=2)))
    temperatures = np.array([200., 250., 298., 350., 400., 500., 600.])
    beta = 1.4387768775039338 / temperatures
    levels = []
    partitions = []
    for size in (159, 239):
        angles = np.linspace(0., 2 * np.pi, 8 * size, endpoint=False)
        potential = model.evaluate(angles)
        spectrum = periodic_rotor_levels(row['effective_mass_or_inertia_amu_A2'], 1, 0.,
            phi_rad=angles, potential_cm=potential, basis_size=size) + min(potential)
        levels.append(spectrum)
        partitions.append(logsumexp(-beta[:, None] * spectrum, axis=1))
    level_error = float(max(abs(levels[0][:20] - levels[1][:20])))
    partition_error = float(max(abs(np.expm1(partitions[0] - partitions[1]))))
    spectrum_passed = level_error < .1 and partition_error < .01
    np.savez_compressed(folder / 'fragment_COM_polar_DVR.npz', levels_cm=levels[-1],
        weights=np.ones(len(levels[-1])), temperatures_K=temperatures, log_partition=partitions[-1])
    report = dict(schema='matrix.master_equation.polar_completion.v1', host=host,
        qualified=passed and spectrum_passed, energy_fit_qualified=passed,
        DVR_qualified=spectrum_passed, tolerance_cm=gate,
        checking_angles_degree=np.array(row['coordinates'])[~train].tolist(),
        checking_errors_cm=error[~train].tolist(), training_max_error_cm=float(max(abs(error[train]))),
        angles_degree=row['coordinates'], errors_cm=error.tolist(),
        baseline_width_A_inverse=float(width), baseline_coefficients=coeff.tolist(),
        baseline_training_max_jet_error=float(max(abs(seed_error))), baseline_scaled_condition=float(condition),
        correction_fit_audit=audit, stationary_angles_degree=np.rad2deg(roots).tolist(),
        stable_minimum_count=len(minima), analytic_gradient_max_difference=float(derivative_error),
        analytic_Hessian_max_difference=float(second_error),
        reference_gradient_error_cm=float(model.evaluate(0., derivative=1) - row['reference_gradient_cm']),
        reference_curvature_error_cm=float(model.evaluate(0., derivative=2) - row['reference_curvature_cm']),
        basis_sizes=[159, 239], lowest_20_level_max_change_cm=level_error,
        partition_max_relative_change=partition_error, lowest_20_levels_cm=levels[-1][:20].tolist(),
        temperatures_K=temperatures.tolist(), log_partition=partitions[-1].tolist(),
        sample_sha256=digest(folder / 'samples.json'), plan_sha256=digest(folder / 'plan.json'),
        artifact_sha256=digest(model_path), driver_sha256=digest(__file__),
        new_source_evaluations=0, new_electronic_jobs=0, checking_used_for_coefficients=False,
        qualification_scope='fixed independent energy checks and constant-inertia diagonal polar DVR',
        complete_density_of_states_qualified=False)
    (folder / 'qualification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
