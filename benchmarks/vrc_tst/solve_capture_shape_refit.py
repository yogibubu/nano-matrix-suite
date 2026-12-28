"""Execute each approved frozen shape LP once, then validate the scalar PES."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from two_molecular_reactions import host_identity


def assemble(problem):
    """Use the frozen column scales and 1e-4 row units; signed c=z/scale."""
    scale = problem['column_scale']
    k = problem['training_matrix']/scale/1e-4
    b = problem['shape_matrix']/scale/1e-4
    matrix = np.vstack((k, -k, -b))
    rhs = np.r_[problem['training_upper'], -problem['training_lower'], -problem['shape_rhs']]/1e-4
    return np.concatenate((matrix, -matrix), axis=1), rhs


def solve(name, prepared_root, output_root):
    host = host_identity()
    from scipy.optimize import linprog
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    from audit_capture_scan_junctions import run as audit
    prepared = prepared_root/name; output = output_root/name
    proposal_path = prepared/'proposal.json'; proposal = json.loads(proposal_path.read_text())
    matrix_path = prepared/'linear_shape_problem.npz'; basis_path = prepared/'correction_basis.json'
    if (sha256_file(matrix_path) != proposal['matrix_sha256']
            or sha256_file(basis_path) != proposal['correction_basis_sha256']):
        raise ValueError('frozen coefficient problem or native basis changed')
    root = Path('/Users/vincenzobarone/CodexRuns/bane-hermite-covered-20261211')/name
    previous = Path('/Users/vincenzobarone/CodexRuns/bane-faithful-reference-20261211')/name
    source = previous/'fit_root_followed/endpoints.npz'
    model_path = root/'model.json'; source_request = root/'request.json'
    if (sha256_file(model_path) != proposal['source_model_sha256']
            or sha256_file(source) != proposal['observations_sha256']
            or sha256_file(source_request) != proposal['source_request_sha256']):
        raise ValueError('selected field, observations or frozen roles changed')
    data = np.load(source); roles = json.loads(source_request.read_text())
    held = data['held']; train = np.setdiff1d(np.arange(len(data['xyz'])), held)
    if (data['ids'][train].tolist() != roles['training_ids']
            or data['ids'][held].tolist() != roles['excluded_ids']):
        raise ValueError('construction/control membership changed')
    output.mkdir(parents=True, exist_ok=True)
    problem = np.load(matrix_path); dimension = proposal['coefficient_count']
    if proposal['proposed_max_iterations'] != 2*dimension:raise ValueError('approved LP cap changed')
    request = dict(schema='matrix.vrc.authorized-shape-lp.v1', host=host,
        authorization='User explicitly approved the two prepared constrained solves on Mac Studio, unchanged data/controls/gates and no QM',
        proposal_sha256=sha256_file(proposal_path), matrix_sha256=sha256_file(matrix_path),
        basis_sha256=sha256_file(basis_path), driver_sha256=sha256_file(__file__),
        observations_sha256=sha256_file(source), original_model_sha256=sha256_file(model_path),
        method='highs-ds', maxiter=2*dimension, row_units=1e-4,
        objective='L1 norm of exported column-scaled coefficients',
        optimizer_calls_authorized=1, new_qm=0, energy_gate=1e-4, gradient_gate=1e-4)
    manifest = output/'request.json'
    if manifest.exists() and json.loads(manifest.read_text()) != request:raise ValueError('authorized solve changed')
    atomic_json_write(manifest, request, allow_nan=False)
    result_path = output/'solver_result.json'
    if result_path.exists():
        report = json.loads(result_path.read_text())
        if (output/'solution.npz').exists():
            coefficients = np.load(output/'solution.npz')['coefficients']
        else:
            print(json.dumps(report), flush=True); return report
    else:
        if (output/'solver_started.json').exists():
            raise RuntimeError('a solve was already launched; preserve/check its process before any retry')
        A, rhs = assemble(problem)
        atomic_json_write(output/'solver_started.json', dict(matrix_sha256=sha256_file(matrix_path),
            decision_variables=2*dimension, inequalities=len(rhs), method='highs-ds', maxiter=2*dimension,
            new_qm=0), allow_nan=False)
        started = time.monotonic()
        result = linprog(np.ones(2*dimension), A_ub=A, b_ub=rhs, bounds=(0., None),
            method='highs-ds', options=dict(maxiter=2*dimension, disp=True))
        report = dict(optimizer_converged=bool(result.success), status=int(result.status),
            message=result.message, iterations=int(result.nit),
            objective=None if result.fun is None else float(result.fun),
            wall_seconds=time.monotonic()-started, optimizer_calls=1, maxiter=2*dimension,
            data_and_roles_unchanged=True, control_targets_used=False, new_qm=0,
            physical_field_qualified=False)
        if result.x is None:
            atomic_json_write(result_path, report, allow_nan=False)
            atomic_json_write(output/'status.json', dict(completed=True, passed=False,
                reason='approved LP returned no coefficient vector', solver=report,
                corrected_field_exported=False, spurious_extrema_eliminated=False,
                released_for_vrc_or_md=False), allow_nan=False)
            print(json.dumps(report), flush=True); return report
        coefficients = (result.x[:dimension]-result.x[dimension:])/problem['column_scale']
        np.savez_compressed(output/'solution.npz', scaled_positive_negative=result.x, coefficients=coefficients)
        kc = problem['training_matrix']@coefficients
        shape = problem['shape_matrix']@coefficients-problem['shape_rhs']
        report.update(minimum_shape_slack=float(shape.min()),
            shape_violations=int(np.count_nonzero(shape < 0)),
            training_bound_violation_max=float(max(0., np.max(problem['training_lower']-kc),
                                                       np.max(kc-problem['training_upper']))))
        atomic_json_write(result_path, report, allow_nan=False)
    # Preserve a finite returned vector even on a failed LP, but never qualify
    # an iteration-limited or infeasible optimizer result as a final fit.
    parent = ScanCompletedPairInteraction.from_dict(json.loads(model_path.read_text()))
    basis = EnvelopedHermiteResidual.from_dict(json.loads(basis_path.read_text()))
    basis.coefficients = coefficients
    corrected = ScanCompletedPairInteraction(PairResidualInteraction(parent, parent.parent.chart, basis), ())
    atomic_json_write(output/'model.json', corrected.to_dict(), allow_nan=False)
    view = output/'original_validation'; view.mkdir(exist_ok=True)
    final = view/'pair_residual_scan_monotone'; final.mkdir(exist_ok=True)
    shutil.copyfile(output/'model.json', final/'model.json')
    runtime = Path(__import__('matrix_kinetics').__file__).resolve().parent.parent
    if not (view/'pair_runtime').exists():(view/'pair_runtime').symlink_to(runtime)
    obs = view/'independent_capture'; obs.mkdir(exist_ok=True)
    np.savez_compressed(obs/'qm_observations.npz', xyz_angstrom=data['xyz'], frames=data['frames'],
        observations=np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0])), held=held, ids=data['ids'])
    reference = Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
    for label in ('correct_pair_residual.py', 'complete_pair_scans.py', 'validate_corrected_pair.py'):
        shutil.copyfile(reference/label, view/label)
    with (view/'validator.log').open('w') as log:
        code = subprocess.run([sys.executable, str(view/'validate_corrected_pair.py')], cwd=view,
            stdout=log, stderr=subprocess.STDOUT).returncode
    validation = json.loads((final/'validation.json').read_text())
    audit(previous, output, output/'junction_audit')
    audit_result = json.loads((output/'junction_audit/audit.json').read_text())
    # A sampled count alone is not a continuous-domain shape certificate.
    counts = [dict(training_indices=row['training_indices'],
        nodal_changes=row['acquired_node_radial_sign_changes'],
        corrected_changes=row['extended_full_field_derivative_sign_changes'])
        for row in audit_result['rays']]
    excess = any(row['corrected_changes'] > row['nodal_changes'] for row in counts)
    status = dict(completed=True, passed=bool(report['optimizer_converged'] and code == 0
        and report['shape_violations'] == 0 and not excess), solver=report, validation=validation,
        radial_extrema=counts, sampled_extra_extrema_detected=excess,
        continuum_shape_certified=False, released_for_vrc_or_md=False,
        new_qm=0, data_and_roles_unchanged=True, control_targets_used_for_fit=False)
    atomic_json_write(output/'status.json', status, allow_nan=False)
    print(json.dumps(status), flush=True)
    return status


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=('h2s_oh', 'syn_vinyl_alcohol_cn'))
    p.add_argument('prepared', type=Path); p.add_argument('output', type=Path)
    a = p.parse_args(); solve(a.name, a.prepared.resolve(), a.output.resolve())
