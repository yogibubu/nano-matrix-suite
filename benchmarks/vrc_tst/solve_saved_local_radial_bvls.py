"""Prepared BVLS comparison on the exact frozen local-radial linear problem.

Run only after explicit approval of the numerical solver comparison. No
change of representation, labels, bounds, weights, ridge or radial exponent.
"""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from scipy.optimize import lsq_linear
from two_molecular_reactions import host_identity


def run(source, completed, problem, output):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction
    from postprocess_local_analytic_radial import validate_existing
    identity = json.loads((problem/'problem.json').read_text())
    packet = problem/'linear_problem.npz'; original = completed/'local_field.json'
    if (identity['packet_sha256'] != sha256_file(packet)
            or identity['original_model_sha256'] != sha256_file(original)
            or identity['observations_sha256'] != sha256_file(source/'fit_root_followed/endpoints.npz')):
        raise ValueError('the exact frozen numerical problem changed')
    problem_data = np.load(packet)
    a, b, scale = problem_data['matrix'], problem_data['rhs'], problem_data['scale']
    limit = a.shape[1]
    settings = dict(schema='matrix.vrc.local-analytic-radial-bvls.v1', host=host,
        authorization='User explicitly approved BVLS on the identical saved linear problem, 2026-12-11',
        observations_sha256=identity['observations_sha256'],
        original_model_sha256=sha256_file(original), original_problem_sha256=sha256_file(packet),
        method='bvls', tolerance=1e-13, max_iterations=limit, regularization=1e-4,
        unchanged_matrix=True, unchanged_rhs=True, unchanged_bounds=True,
        unchanged_form_centers_widths_exponent_gaussian=True, controls_used=False, new_qm=0,
        driver_sha256=sha256_file(__file__))
    output.mkdir(parents=True, exist_ok=True); manifest = output/'request.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError('frozen BVLS comparison changed')
    atomic_json_write(manifest, settings, allow_nan=False)
    field_path = output/'local_field.json'
    if not field_path.exists():
        started = output/'solver_started.json'
        if started.exists():
            raise RuntimeError('BVLS was already started; inspect its live process before restarting')
        atomic_json_write(started, dict(started=True, problem_sha256=sha256_file(packet)), allow_nan=False)
        print(json.dumps(dict(stage='identical_problem_bvls', parameters=limit)), flush=True)
        result = lsq_linear(a, b, bounds=(0, np.inf), method='bvls', tol=1e-13, max_iter=limit)
        field = LocalAnalyticRadialInteraction.from_dict(json.loads(original.read_text()))
        before = field.to_dict(); field.coefficients = (result.x/scale).reshape(-1, 3)
        after = field.to_dict()
        if {k:v for k,v in before.items() if k!='coefficients'} != {k:v for k,v in after.items() if k!='coefficients'}:
            raise ValueError('BVLS changed more than the fitted amplitudes')
        residual = a@result.x-b; gradient = a.T@residual
        projected = result.x-np.maximum(result.x-gradient, 0.)
        report = dict(converged=bool(result.success), status=int(result.status), message=result.message,
            iterations=int(result.nit), optimality=float(result.optimality), cost=float(2*result.cost),
            projected_gradient_max=float(abs(projected).max()), parameter_count=limit,
            regularization=1e-4, tolerance=1e-13, max_iterations=limit,
            solver='scipy.optimize.lsq_linear', method='bvls', controls_used=False,
            original_trf_cost=identity['original_cost'])
        atomic_json_write(field_path, after, allow_nan=False)
        atomic_json_write(output/'coefficient_fit.json', report, allow_nan=False)
        np.savez_compressed(output/'solution.npz', scaled_coefficients=result.x, scale=scale)
    finalize_saved_solution(source, completed, problem, output)


def finalize_saved_solution(source, completed, problem, output):
    """Restore only IEEE roundoff at the exact nonnegative bound, then check."""
    host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction
    from postprocess_local_analytic_radial import validate_existing
    identity = json.loads((problem/'problem.json').read_text())
    packet = problem/'linear_problem.npz'; saved = np.load(output/'solution.npz')
    if (identity['packet_sha256'] != sha256_file(packet)
            or identity['original_model_sha256'] != sha256_file(completed/'local_field.json')):
        raise ValueError('frozen coefficient problem changed')
    raw = saved['scaled_coefficients']; scale = saved['scale']
    allowance = 64*np.finfo(float).eps*max(1., float(abs(raw).max()))
    if not np.isfinite(raw).all() or raw.min() < -allowance:
        raise ValueError('bound violation exceeds floating-point roundoff; solution rejected')
    feasible = np.maximum(raw, 0.)
    arrays = np.load(packet); a, b = arrays['matrix'], arrays['rhs']
    change = a@(feasible-raw)
    data_rows = a.shape[0]-a.shape[1]
    if data_rows % 6:
        raise ValueError('the frozen five-direction molecular profile is required')
    physical_change = (change[:data_rows]*1e-4*np.sqrt(data_rows/6)).reshape(-1, 6)
    field = LocalAnalyticRadialInteraction.from_dict(json.loads((completed/'local_field.json').read_text()))
    field.coefficients = (feasible/scale).reshape(-1, 3)
    field_path = output/'local_field.json'
    backup = output/'local_field_raw_bvls.json'
    if not backup.exists():
        shutil.copyfile(field_path, backup)
    atomic_json_write(field_path, field.to_dict(), allow_nan=False)
    residual = a@feasible-b; gradient = a.T@residual
    report = dict(raw_minimum_scaled_coefficient=float(raw.min()), roundoff_allowance=allowance,
        coefficients_restored_to_exact_zero=int((raw<0).sum()),
        maximum_energy_change_hartree=float(abs(physical_change[:, 0]).max()),
        maximum_projected_gradient_change_au=float(abs(physical_change[:, 1:]).max()),
        feasible_cost=float(residual@residual),
        feasible_projected_gradient_max=float(abs(feasible-np.maximum(feasible-gradient, 0.)).max()),
        original_problem_sha256=sha256_file(packet), exported_field_sha256=sha256_file(field_path),
        original_coefficients_preserved=True, acceptance_gates_unchanged=True,
        coefficient_solve_performed=False, driver_sha256=sha256_file(__file__))
    atomic_json_write(output/'bound_roundoff.json', report, allow_nan=False)
    validate_existing(source, output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'completed', 'problem', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--finalize-existing', action='store_true')
    a = p.parse_args()
    function = finalize_saved_solution if a.finalize_existing else run
    function(*(getattr(a, name).resolve() for name in ('source', 'completed', 'problem', 'output')))
