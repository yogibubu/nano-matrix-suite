"""Training-only numerical span diagnostic; exports no alternative field.

Remove the ridge rows only for a projection/rank diagnostic. No production
coefficient, regularization, fit selection or control prediction is changed.
"""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from two_molecular_reactions import host_identity


def run(original_problem, completed):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    original = np.load(original_problem/'linear_problem.npz')
    solution = np.load(completed/'solution.npz')
    a = original['matrix']; b = solution['rhs']; columns = a.shape[1]
    rows = a.shape[0]-columns
    if rows % 6 or b.shape != (a.shape[0],):
        raise ValueError('the fixed complete-geometry E/G profile is required')
    matrix, target = a[:rows], b[:rows]
    coefficients, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=None)
    error = matrix@coefficients-target
    count = rows//6
    data_cost = float(error@error)
    physical = (error*1e-4*np.sqrt(count)).reshape(count, 6)
    report = dict(schema='matrix.vrc.local-radial-numerical-span-audit.v2', host=host,
        matrix_packet_sha256=sha256_file(original_problem/'linear_problem.npz'),
        signed_solution_sha256=sha256_file(completed/'solution.npz'),
        driver_sha256=sha256_file(__file__), matrix_shape=list(matrix.shape),
        numerical_rank=int(rank), rcond_policy='numpy.linalg.lstsq default machine-epsilon times max dimension',
        relative_singular_cutoff=float(np.finfo(float).eps*max(matrix.shape)),
        largest_singular_value=float(singular[0]), smallest_singular_value=float(singular[-1]),
        unregularized_data_cost_in_retained_numerical_span=data_cost,
        necessary_data_cost_upper_bound_for_all_original_training_gates=6.,
        all_training_gates_impossible_in_retained_span=bool(data_cost>6.),
        training_projection_energy_max=float(abs(physical[:, 0]).max()),
        training_projection_gradient_max=float(abs(physical[:, 1:]).max()),
        alternative_coefficients_exported=False, model_selected=False, controls_used=False, new_qm=0,
        scope='numerically resolved linear span; not a theorem about arbitrarily large unstable coefficients')
    atomic_json_write(completed/'numerical_span_audit.json', report, allow_nan=False)
    print(json.dumps(report), flush=True)


def correct_legacy_normalization(completed):
    """Correct only the redundant N division in an existing v1 report."""
    host_identity()
    from matrix_core import atomic_json_write, sha256_file
    path = completed/'numerical_span_audit.json'
    report = json.loads(path.read_text())
    if report['schema'].endswith('.v2'):
        return
    if report['schema'] != 'matrix.vrc.local-radial-numerical-span-audit.v1':
        raise ValueError('unsupported span diagnostic')
    backup = completed/'numerical_span_audit_raw_v1.json'
    if not backup.exists():
        shutil.copyfile(path, backup)
    count = report['matrix_shape'][0]//6
    cost = report['unregularized_data_cost_in_retained_numerical_span']*count
    report.update(schema='matrix.vrc.local-radial-numerical-span-audit.v2',
        unregularized_data_cost_in_retained_numerical_span=cost,
        all_training_gates_impossible_in_retained_span=bool(cost>6.),
        original_diagnostic_sha256=sha256_file(backup),
        normalization_correction='remove second N division; matrix/RHS already carry 1/sqrt(N)',
        normalization_correction_driver_sha256=sha256_file(__file__),
        new_svd_or_coefficient_solve_performed=False)
    atomic_json_write(path, report, allow_nan=False)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original_problem', type=Path); p.add_argument('completed', type=Path)
    p.add_argument('--correct-existing-normalization', action='store_true')
    a = p.parse_args()
    if a.correct_existing_normalization:
        correct_legacy_normalization(a.completed.resolve())
    else:
        run(a.original_problem.resolve(), a.completed.resolve())
