"""One bounded calibration of the compact field against archived VRC poses."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

def solve_flux_error(groups, shape, bound, initial, scales, max_iterations, checkpoint):
    """Minimize the mean squared relative surface-flux error with analytic derivatives."""
    from scipy.optimize import Bounds, LinearConstraint, minimize
    from matrix_kinetics.capture_constrained_global import constraint_residuals

    prepared = [(basis/scales, target, np.log(weights, where=weights > 0,
                 out=np.full_like(weights, -np.inf)), thermal)
                for basis, target, weights, thermal in groups]
    count = sum(len(thermal) for _, _, _, thermal in prepared)

    def evaluate(z):
        # log1p of the MSE has exactly the same minimizers. It keeps the
        # optimizer's objective and gradient finite for large Boltzmann ratios.
        from scipy.special import logsumexp

        logs, gradients = [], []
        for basis, target, log_weight, thermal in prepared:
            delta_energy = target - basis @ z
            terms = log_weight + delta_energy[:, None]*thermal
            log_ratio = logsumexp(terms, axis=0)
            logs.extend(log_ratio)
            gradients.extend(-thermal[:, None]*(np.exp(terms-log_ratio).T @ basis))
        logs = np.asarray(logs)
        gradients = np.asarray(gradients)
        shift = max(0., float(logs.max()))
        ratio = np.exp(logs-shift)
        unit = np.exp(-shift)
        delta = np.where(abs(logs) < .5, np.expm1(np.minimum(logs, .5))*unit, ratio-unit)
        total = count*unit**2 + delta@delta
        return float(2*shift + np.log(total/count)), 2*(delta*ratio)@gradients/total

    row_scale = np.max(abs(shape), axis=1)
    if np.any((row_scale == 0) & (bound > 0)):
        raise ValueError('Inconsistent zero radial constraint')
    row_scale = np.where(row_scale > 0, row_scale, 1.)
    iteration = 0

    def save(z):
        nonlocal iteration
        iteration += 1
        checkpoint(z, dict(iteration=iteration, objective=float(evaluate(z)[0])))

    before, gradient = evaluate(initial)
    direction = initial / max(1., np.linalg.norm(initial))
    step = 1e-5
    fd = (evaluate(initial+step*direction)[0]-evaluate(initial-step*direction)[0])/(2*step)
    if not np.isclose(fd, gradient@direction, rtol=1e-6, atol=1e-8):
        raise ValueError('Flux objective derivative failed finite-difference check')
    result = minimize(evaluate, initial, jac=True, method='SLSQP',
                      bounds=Bounds(0., np.inf),
                      constraints=[LinearConstraint(shape/row_scale[:, None], bound/row_scale, np.inf)],
                      callback=save, options=dict(maxiter=max_iterations, ftol=1e-12))
    loss, gradient = evaluate(result.x)
    multipliers = np.asarray(getattr(result, 'multipliers', []))
    if multipliers.shape == row_scale.shape:
        multipliers = multipliers/row_scale
    report = constraint_residuals(shape, bound, result.x, gradient, multipliers, len(initial))
    report.update(success=bool(result.success), message=str(result.message), iterations=int(result.nit),
                  initial_rms_relative_flux_error=float(np.sqrt(np.expm1(before))),
                  rms_relative_flux_error=float(np.sqrt(np.expm1(loss))), solver='scipy.optimize.SLSQP',
                  numerically_converged=bool(result.success and report['numerically_converged']))
    return result.x, report


def archived_log_flux_jets(groups, scales):
    """Return log flux ratios and their derivatives on fixed VRC poses."""
    from functools import lru_cache
    from scipy.special import logsumexp

    prepared = [(basis/scales, target, np.log(weights, where=weights > 0,
                 out=np.full_like(weights, -np.inf)), thermal)
                for basis, target, weights, thermal in groups]

    @lru_cache(maxsize=1)
    def evaluate(coefficients):
        ratios, jacobians = [], []
        for basis, target, log_weight, thermal in prepared:
            terms = log_weight + (target-basis @ coefficients)[:, None]*thermal
            log_ratio = logsumexp(terms, axis=0)
            ratios.extend(log_ratio)
            jacobians.extend(-thermal[:, None]*(np.exp(terms-log_ratio).T @ basis))
        return np.asarray(ratios), np.asarray(jacobians)

    return evaluate


def solve_maximum_flux_error(groups, shape, bound, initial, scales, max_iterations, checkpoint,
                             ordering=None):
    """Minimize the largest absolute relative flux error using an auxiliary bound."""
    from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, minimize
    from matrix_kinetics.capture_constrained_global import constraint_residuals

    log_flux_jets = archived_log_flux_jets(groups, scales)

    def flux_jets(coefficients):
        ratio, jacobian = log_flux_jets(coefficients)
        return np.expm1(ratio), np.exp(ratio)[:, None]*jacobian

    def nonlinear_values(z):
        relative, _ = flux_jets(tuple(z[:-1]))
        values = np.r_[z[-1]-relative, z[-1]+relative]
        if ordering is not None:
            values = np.r_[values, ordering @ (relative+1.)]
        return values

    def nonlinear_jacobian(z):
        _, jac = flux_jets(tuple(z[:-1]))
        rows = np.column_stack((np.concatenate((-jac, jac)), np.ones(2*len(jac))))
        if ordering is not None:
            rows = np.concatenate((rows, np.column_stack((ordering @ jac, np.zeros(len(ordering))))))
        return rows

    initial_errors, jac = flux_jets(tuple(initial))
    direction = initial/max(1., np.linalg.norm(initial))
    step = 1e-5
    forward = flux_jets(tuple(initial + step*direction))[0]
    backward = flux_jets(tuple(initial - step*direction))[0]
    if not np.allclose((forward-backward)/(2*step), jac@direction, rtol=1e-6, atol=1e-8):
        raise ValueError('Flux constraint Jacobian failed finite-difference check')

    row_scale = np.max(abs(shape), axis=1)
    if np.any((row_scale == 0) & (bound > 0)):
        raise ValueError('Inconsistent zero radial constraint')
    row_scale = np.where(row_scale > 0, row_scale, 1.)
    radial = np.column_stack((shape, np.zeros(len(shape))))
    gradient = np.r_[np.zeros(len(initial)), 1.]
    initial_max = float(np.max(abs(initial_errors)))
    iteration = 0

    def save(z):
        nonlocal iteration
        iteration += 1
        checkpoint(z[:-1], dict(iteration=iteration, objective=float(z[-1])))

    result = minimize(lambda z: (z[-1], gradient), np.r_[initial, initial_max], jac=True,
                      method='SLSQP', bounds=Bounds(0., np.inf),
                      constraints=[LinearConstraint(radial/row_scale[:, None], bound/row_scale, np.inf),
                                   NonlinearConstraint(nonlinear_values, 0., np.inf, jac=nonlinear_jacobian)],
                      callback=save, options=dict(maxiter=max_iterations, ftol=1e-12))
    z = result.x
    jac = nonlinear_jacobian(z)
    values = nonlinear_values(z)
    multipliers = np.asarray(getattr(result, 'multipliers', []))
    if multipliers.shape == (len(radial)+len(values),):
        multipliers = np.r_[multipliers[:len(radial)]/row_scale, multipliers[len(radial):]]
    report = constraint_residuals(np.concatenate((radial, jac)),
                                  np.r_[bound, jac@z-values], z, gradient, multipliers, len(z))
    errors, _ = flux_jets(tuple(z[:-1]))
    if ordering is not None:
        report['minimum_pilot_ordering_slack'] = float((ordering @ (errors+1.)).min())
        report['ordering_constraint_count'] = len(ordering)
    report.update(success=bool(result.success), message=str(result.message), iterations=int(result.nit),
                  initial_max_relative_flux_error=initial_max,
                  max_relative_flux_error=float(np.max(abs(errors))), objective=float(z[-1]),
                  solver='scipy.optimize.SLSQP',
                  numerically_converged=bool(result.success and report['numerically_converged']))
    return z[:-1], report


def calibrate(root, integration, *, resume_from=None, max_iterations=60, direct_flux=False, bottleneck_only=False, minimax=False,
              preserve_minimum=False):
    from scipy.constants import Boltzmann, physical_constants
    from scipy.stats import qmc
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_constrained_global import solve_linear_constraints
    from pilot_regularity_flux_case import prepare_context, run as compare_flux
    from refit_capture_shepard import radial_signs, ray_geometry

    context = prepare_context(root, integration)
    binding = context['binding']
    reference_engine = context['engines'][0]
    reference = context['reference']
    field = context['candidate']
    identity = context['identity']
    xyz = context['source']['xyz']
    if field.coefficients.size != 24 or context['info']['inversion_projection']:
        raise ValueError('This approved calibration requires the frozen 24-coefficient model')
    pilot = context['out']
    summary = json.loads((pilot / 'summary.json').read_text())
    out = root / ('archived_pose_continuation' if resume_from else 'archived_pose_calibration')
    if direct_flux:
        out = root / 'archived_direct_flux_scaled'
    if bottleneck_only:
        if not direct_flux:
            raise ValueError('Bottleneck selection requires direct flux fitting')
        out = root / 'archived_bottleneck_flux'
    if minimax:
        if not (direct_flux and bottleneck_only and resume_from):
            raise ValueError('Minimax requires direct bottleneck fitting and a saved starting model')
        out = root / 'archived_competing_minimax'
    if preserve_minimum:
        if not minimax:
            raise ValueError('Flux-order constraints require minimax fitting')
        out = root / 'archived_ordered_minimax'
    out.mkdir(exist_ok=True)
    inputs = dict(pilot_identity=identity, driver_sha256=sha256_file(__file__),
                  host=identity['host'], max_iterations=max_iterations, new_qm=0)
    if direct_flux:
        inputs['objective'] = 'mean squared relative canonical flux error over all pilot surfaces and temperatures'
    if bottleneck_only:
        inputs['objective'] = 'mean squared relative canonical flux error at the pilot reference minima and their adjacent surfaces'
    if minimax:
        inputs['objective'] = 'maximum absolute relative canonical flux error near the competing pilot minima'
        inputs['competing_relative_window'] = .01
        starting_model = resume_from.parent / 'model.json'
        inputs['starting_model_sha256'] = sha256_file(starting_model)
    if preserve_minimum:
        previous_fit = resume_from.parent / 'fit.json'
        inputs['selection_sha256'] = sha256_file(previous_fit)
        inputs['flux_order_constraint'] = 'candidate flux of each selected competitor >= candidate flux at frozen reference minimum'
    if resume_from:
        previous_inputs = json.loads((resume_from.parent / 'inputs.json').read_text())
        if previous_inputs['pilot_identity'] != identity:
            raise ValueError('Continuation uses a different archived pilot')
        inputs['resume_sha256'] = sha256_file(resume_from)
    manifest = out / 'inputs.json'
    if manifest.exists():
        saved_inputs = json.loads(manifest.read_text())
        if saved_inputs != inputs:
            # A report-only repair can finish an already persisted solution.
            if not (out / 'solution.json').exists() or any(
                saved_inputs.get(key) != value for key, value in inputs.items()
                if key != 'driver_sha256'
            ):
                raise ValueError('Calibration inputs changed')
    else:
        atomic_json_write(manifest, inputs, allow_nan=False)
    model = out / 'model.json'
    if model.exists() and (out / 'fit.json').exists():
        return model

    temperatures = np.array(identity['temperatures_kelvin'])
    thermal = physical_constants['Hartree energy'][0] / (Boltzmann * temperatures)
    selected = []
    for ref, fit in zip(summary['reference_bottleneck_indices'],
                        summary['candidate_bottleneck_indices'], strict=True):
        selected.append({i for j in (ref, fit) for i in (j-1, j, j+1)
                         if 0 <= i < len(binding.surfaces)})
    if bottleneck_only:
        selected = [{i for i in (j-1, j, j+1) if 0 <= i < len(binding.surfaces)}
                    for j in summary['reference_bottleneck_indices']]
    elif direct_flux:
        selected = [set(range(len(binding.surfaces))) for _ in temperatures]
    if preserve_minimum:
        selected = [set(indices) for indices in json.loads(previous_fit.read_text())['selected_surfaces']]
    elif minimax:
        competing = out / 'selection_pilot'
        compare_flux(root, integration, starting_model, False, competing)
        selection = json.loads((competing / 'summary.json').read_text())
        for t, indices in enumerate(selected):
            for key in ('reference_flux', 'candidate_flux'):
                flux = np.array([row[key][t] for row in selection['rows']])
                contenders = np.flatnonzero(flux <= flux.min()*1.01)
                indices.update(int(i) for j in contenders for i in (j-1, j, j+1)
                               if 0 <= i < len(binding.surfaces))
    matrices, targets, groups, cells = [], [], [], []
    for i in sorted(set.union(*selected)):
        facets = binding.surfaces[i]
        saved = np.load(pilot / f'surface_{i:02d}.npz')['flux_contributions'][:, 0]
        temperatures_used = [t for t, indices in enumerate(selected) if i in indices]
        flux = saved[:, :, temperatures_used]
        normalization = flux.sum(axis=(0, 1))
        count = np.array([len(selected[t]) for t in temperatures_used])
        if np.any(normalization <= 0):
            raise ValueError('Relative flux fitting requires a positive reference flux')
        factor = thermal[temperatures_used]**2 / (normalization * count * len(temperatures))
        group_basis, group_target, group_weights = [], [], []
        for rep in range(identity['replicates']):
            points = qmc.Sobol(6, scramble=True, seed=identity['seed']+rep).random_base2(identity['power'])
            owners = np.minimum((points[:, 0]*len(facets)).astype(int), len(facets)-1)
            for k in range(len(facets)):
                indices = np.flatnonzero(owners == k)
                if not len(indices):
                    continue
                center, rotation, _, exposed, *_ = reference_engine.surface_geometry(
                    facets, k, points[indices, 1:], kinematics=True)
                values = flux[rep, indices]
                if np.any(values[~exposed] != 0):
                    raise ValueError('Archived exposure mask does not match reconstructed poses')
                if not exposed.any():
                    continue
                a = np.broadcast_to(binding.fragments[0].coordinates_angstrom,
                                    (exposed.sum(), *binding.fragments[0].coordinates_angstrom.shape))
                b = np.einsum('nij,aj->nai', rotation[exposed],
                              binding.fragments[1].coordinates_angstrom) + center[exposed, None]
                poses = binding.original_atom_order(np.concatenate((a, b), axis=1))
                weight = np.sqrt(values[exposed] @ factor)
                basis = field.design_jets(poses, gradient=False)[:, 0]
                target_energy = reference(poses) - field.electrostatic(poses)
                matrices.append(basis * weight[:, None])
                targets.append(target_energy * weight)
                if direct_flux:
                    group_basis.append(basis)
                    group_target.append(target_energy)
                    group_weights.append(values[exposed]/normalization)
        if direct_flux:
            groups.append((np.concatenate(group_basis), np.concatenate(group_target),
                           np.concatenate(group_weights), thermal[temperatures_used]))
            cells.extend((i, t) for t in temperatures_used)

    ordering = None
    if preserve_minimum:
        cell_index = {cell: k for k, cell in enumerate(cells)}
        ordering = []
        for t, ref_index in enumerate(summary['reference_bottleneck_indices']):
            ref_flux = summary['rows'][ref_index]['reference_flux'][t]
            for i in sorted(selected[t] - {ref_index}):
                row = np.zeros(len(cells))
                row[cell_index[i, t]] = summary['rows'][i]['reference_flux'][t]/ref_flux
                row[cell_index[ref_index, t]] = -1.
                ordering.append(row)
        ordering = np.asarray(ordering)

    matrix, target = np.concatenate(matrices), np.concatenate(targets)
    scales = np.maximum(np.linalg.norm(matrix, axis=0), 1e-30)
    normalized = matrix / scales
    hessian = normalized.T @ normalized + 1e-4 * np.eye(len(scales))
    linear = -normalized.T @ target

    shapes, lower, rays = [], [], []
    for curve in context['info']['radial_curves']:
        patches = [p for p in reference.patches if sorted(p.training_indices) ==
                   sorted(curve['reference_patch_indices'])]
        patch = min(patches, key=lambda p: float(abs(p.chart.features(
            xyz[list(p.training_indices)])[:, 1:]).max()))
        nodes = np.asarray(patch.electronic.record['radii'])
        radii = np.unique(np.r_[nodes, np.linspace(nodes[0], nodes[-1], 2049)])
        poses, frames = ray_geometry(patch, {'xyz': xyz}, radii)
        sign, margin = radial_signs(patch, radii)
        _, gradients, _, _ = field.electrostatic.evaluate_arrays(poses)
        slope = np.einsum('nka,na->nk', frames, gradients.reshape(len(poses), -1))[:, 0]
        shapes.append(sign[:, None] * field.design_jets(poses, frames)[:, 1] / scales)
        lower.append(margin - sign*slope)
        rays.append((poses, frames, sign, margin))
    shape, bound = np.concatenate(shapes), np.concatenate(lower)
    initial = field.coefficients.ravel()*scales
    prior_iterations = 0
    if resume_from:
        previous = json.loads(resume_from.read_text())
        coefficients = np.asarray(previous['coefficients'], float)
        if coefficients.shape != scales.shape or not np.isfinite(coefficients).all():
            raise ValueError('Continuation checkpoint coefficient shape or values are invalid')
        initial = coefficients * scales
        prior_iterations = previous.get('iteration', previous.get('solver', {}).get('iterations'))
        if prior_iterations is None:
            raise ValueError('Continuation checkpoint is missing its iteration count')
    checkpoint_file = out / 'checkpoint.json'
    consumed = 0
    if checkpoint_file.exists():
        saved = json.loads(checkpoint_file.read_text())
        initial = np.asarray(saved['coefficients'])*scales
        consumed = saved['iteration']

    def checkpoint(values, record):
        atomic_json_write(checkpoint_file, dict(record, iteration=consumed+record['iteration'],
                                               coefficients=(values/scales).tolist()), allow_nan=False)

    start = time.monotonic()
    solution = out / 'solution.json'
    if solution.exists():
        saved = json.loads(solution.read_text())
        coeff, solver = np.asarray(saved['coefficients']), saved['solver']
    elif consumed >= max_iterations:
        raise RuntimeError('Calibration iteration budget exhausted')
    else:
        if minimax:
            z, solver = solve_maximum_flux_error(groups, shape, bound, initial, scales,
                                                 max_iterations-consumed, checkpoint, ordering)
        elif direct_flux:
            z, solver = solve_flux_error(groups, shape, bound, initial, scales,
                                         max_iterations-consumed, checkpoint)
        else:
            z, solver, _ = solve_linear_constraints(
                shape, bound, initial, bound_count=len(scales), hessian=hessian, linear=linear,
                maxiter=max_iterations-consumed, checkpoint=checkpoint)
        solver['iterations'] += consumed
        coeff = z/scales
        atomic_json_write(solution, dict(coefficients=coeff.tolist(), solver=solver), allow_nan=False)
    if np.any(coeff < 0):
        raise ValueError('Positive coefficient constraint failed')
    field.coefficients = coeff.reshape(field.coefficients.shape)
    checks = []
    for poses, frames, sign, margin in rays:
        slope = field.predict_jets(poses, frames)[:, 1]
        checks.append(dict(minimum_slack=float((sign*slope-margin).min()),
                           sampled_sign_changes=int(np.count_nonzero(slope[:-1]*slope[1:] < 0))))
    atomic_json_write(model, field.to_dict(), allow_nan=False)
    fit = dict(solver=solver, prior_iterations=prior_iterations,
               cumulative_iterations=prior_iterations+solver['iterations'], seconds=time.monotonic()-start, pose_count=len(target),
               selected_surfaces=[sorted(indices) for indices in selected], radial_checks=checks,
               model_sha256=sha256_file(model), fit_writer_sha256=sha256_file(__file__), new_qm=0)
    atomic_json_write(out / 'fit.json', fit, allow_nan=False)
    print(json.dumps(fit), flush=True)
    return model


def assess(out, *, selected_cells=None):
    from matrix_core import atomic_json_write

    production = out / 'independent'
    summary = json.loads((production / 'summary.json').read_text())
    radii = summary['identity']['radii_angstrom']
    surface_means = np.array([
        np.load(production / f'surface_{i:02d}.npz')['flux_contributions'].mean(axis=2)
        for i in range(len(radii))
    ])
    rows = []
    for t, temperature in enumerate(summary['identity']['temperatures_kelvin']):
        ref = summary['reference_bottleneck_indices'][t]
        fit = summary['candidate_bottleneck_indices'][t]
        indices = sorted({i for j in (ref, fit) for i in (j-1, j, j+1) if 0 <= i < len(radii)})

        def compare(ref_index, fit_index):
            r = surface_means[ref_index, :, 0, t]
            f = surface_means[fit_index, :, 1, t]
            delta = f-r
            relative = float(delta.mean()/r.mean())
            se = float(delta.std(ddof=1)/np.sqrt(len(delta))/r.mean())
            return dict(relative_difference=relative, paired_relative_se=se,
                        bound=abs(relative)+2*se)

        row = dict(temperature_kelvin=temperature, ref_min_radius=radii[ref],
                   fit_min_radius=radii[fit], variational=compare(ref, fit),
                   neighbors=[dict(radius_angstrom=radii[i], **compare(i, i)) for i in indices])
        if selected_cells is not None:
            row['additional_pilot_competitors'] = [
                dict(radius_angstrom=radii[i], **compare(i, i))
                for i in sorted(set(selected_cells[t])-set(indices))]
        rows.append(row)
    passed = all(row['variational']['bound'] <= .01 and
                 all(x['bound'] <= .01 for x in row['neighbors']+row.get('additional_pilot_competitors', []))
                 for row in rows)
    report = dict(passed_one_percent=passed, rows=rows, scope='Frozen reference model comparison')
    atomic_json_write(out / 'acceptance.json', report, allow_nan=False)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    from pilot_regularity_flux_case import run as compare_flux

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--integration', type=Path, required=True)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--max-iterations', type=int, default=60)
    parser.add_argument('--direct-flux', action='store_true')
    parser.add_argument('--bottleneck-only', action='store_true')
    parser.add_argument('--minimax', action='store_true')
    parser.add_argument('--preserve-minimum', action='store_true')
    args = parser.parse_args()
    model = calibrate(args.root, args.integration, resume_from=args.resume_from,
                      max_iterations=args.max_iterations, direct_flux=args.direct_flux,
                      bottleneck_only=args.bottleneck_only, minimax=args.minimax,
                      preserve_minimum=args.preserve_minimum)
    compare_flux(args.root, args.integration, model, True, model.parent / 'independent')
    assess(model.parent)
