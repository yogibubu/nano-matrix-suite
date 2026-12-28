"""Approved common-full-field correction using the identical saved matrix."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
from two_molecular_reactions import host_identity


def run(source, template_path, completed, problem, output):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction, SignedLocalRadialCorrection
    from postprocess_local_analytic_radial import validate_existing
    import matrix_kinetics.capture_local_radial as owner
    identity = json.loads((problem/'problem.json').read_text())
    datafile = source/'fit_root_followed/endpoints.npz'; packet = problem/'linear_problem.npz'
    if (identity['observations_sha256'] != sha256_file(datafile)
            or identity['packet_sha256'] != sha256_file(packet)
            or identity['original_model_sha256'] != sha256_file(completed/'local_field.json')):
        raise ValueError('frozen coefficient problem or electronic observations changed')
    data = np.load(datafile); train = np.setdiff1d(np.arange(len(data['xyz'])), data['held'])
    x = np.ascontiguousarray(data['xyz'][train]); frames = data['frames'][train]
    target = np.column_stack((data['energies'][train, 0], data['derivatives'][train, 0]))
    original = json.loads((completed/'local_field.json').read_text())
    basis = LocalAnalyticRadialInteraction.from_dict(original); basis.coefficients[:] = 0.
    common = PairResidualInteraction.from_dict(json.loads(template_path.read_text())).pair
    field = SignedLocalRadialCorrection(common, basis, np.zeros_like(basis.coefficients))
    mean = field.common_jets(x, frames)
    arrays = np.load(packet); a, scale = arrays['matrix'], arrays['scale']
    nparameters = a.shape[1]
    rebuilt = basis.design_jets(x, frames).reshape(-1, nparameters)/1e-4/np.sqrt(len(x))/scale
    if not np.array_equal(rebuilt, a[:len(train)*6]):
        raise ValueError('local basis no longer reproduces the exact saved matrix')
    b = np.r_[(target-mean).ravel()/1e-4/np.sqrt(len(x)), np.zeros(nparameters)]
    zero_objective = float(b@b)
    output.mkdir(parents=True, exist_ok=True)
    request = dict(schema='matrix.vrc.authorized-signed-local-residual.v1', host=host,
        authorization='User explicitly approved full common field plus signed local residual and inversion projection, 2026-12-11',
        observations_sha256=sha256_file(datafile), source_matrix_sha256=sha256_file(packet),
        common_template_sha256=sha256_file(template_path), common_counted_once=True,
        common_projection='identity-and-global-inversion', physical_parameters_changed=False,
        local_basis_and_scales_bit_identical=True, coefficients='unbounded signed correction',
        solver='scipy.optimize.lsq_linear', method='bvls', tolerance=1e-13,
        regularization=1e-4, max_iterations=nparameters,
        training_ids=data['ids'][train].tolist(), excluded_ids=data['ids'][data['held']].tolist(),
        energy_gate=1e-4, gradient_gate=1e-4, controls_used_as_fit_labels=False, new_qm=0,
        owner_sha256=sha256_file(owner.__file__), driver_sha256=sha256_file(__file__))
    manifest = output/'request.json'
    if manifest.exists() and json.loads(manifest.read_text()) != request:
        raise ValueError('frozen signed-residual protocol changed')
    atomic_json_write(manifest, request, allow_nan=False)
    model_path = output/'local_field.json'
    if not model_path.exists():
        marker = output/'solver_started.json'
        if marker.exists():
            raise RuntimeError('the direct solve was already started; inspect live processes before restarting')
        atomic_json_write(marker, dict(started=True, source_matrix_sha256=sha256_file(packet)), allow_nan=False)
        print(json.dumps(dict(stage='exact_signed_residual_solve', parameters=nparameters,
            zero_residual_objective=zero_objective)), flush=True)
        result = lsq_linear(a, b, bounds=(-np.inf, np.inf), method='bvls', tol=1e-13, max_iter=nparameters)
        objective = float(np.sum((a@result.x-b)**2))
        if objective > zero_objective+128*np.finfo(float).eps*max(1., zero_objective):
            raise RuntimeError('the fitted objective is worse than the zero-correction baseline')
        field.coefficients = (result.x/scale).reshape(-1, 3)
        prediction = field.predict_jets(x, frames); error = prediction-target
        report = dict(converged=bool(result.success), status=int(result.status), message=result.message,
            iterations=int(result.nit), optimality=float(result.optimality), cost=objective,
            zero_residual_objective=zero_objective, zero_correction_not_worsened=True,
            parameter_count=nparameters, regularization=1e-4, tolerance=1e-13,
            solver='scipy.optimize.lsq_linear', method='bvls-unbounded-direct',
            training_energy_max=float(abs(error[:, 0]).max()),
            training_gradient_max=float(abs(error[:, 1:]).max()), controls_used=False)
        atomic_json_write(model_path, field.to_dict(), allow_nan=False)
        atomic_json_write(output/'coefficient_fit.json', report, allow_nan=False)
        np.savez_compressed(output/'solution.npz', scaled_coefficients=result.x, scale=scale, rhs=b)
    validate_existing(source, output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'template_path', 'completed', 'problem', 'output'):
        p.add_argument(name, type=Path)
    a = p.parse_args(); run(*(getattr(a, name).resolve() for name in
        ('source', 'template_path', 'completed', 'problem', 'output')))
