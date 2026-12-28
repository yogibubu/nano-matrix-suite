"""Refit the native Hermite residual to every saved electronic observation."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from guide_h2s_scans_by_flux import context, load, validate_completed_field
from matrix_core import atomic_json_write, sha256_file
from two_molecular_reactions import host_identity


def run(case, parent, output):
    host = host_identity()
    _, field, model_path, source, _ = context(parent, case)
    observations = parent/'original_validation_view/independent_capture/qm_observations.npz'
    with np.load(observations, allow_pickle=False) as data:
        xyz, frames, target, held = (data[key] for key in ('xyz_angstrom', 'frames', 'observations', 'held'))
    if len(held) != source['excluded_count'] or not len(held):
        raise ValueError('The source must preserve the separate electronic comparison')
    prior = field.parent.residual
    features, jacobian = field.parent.chart.jets(xyz)
    directions = np.einsum('nka,nap->nkp', frames, jacobian)
    width = target.shape[1]
    old = np.setdiff1d(np.arange(len(xyz)), held)
    if not (np.allclose(features[old], prior.points, atol=1.e-12, rtol=0.)
            and np.allclose(directions[old], prior.directions, atol=1.e-12, rtol=0.)):
        raise ValueError('The new centers must extend the same Hermite representation')
    expanded = replace(prior, points=features, directions=directions, coefficients=np.zeros(target.size))
    prior_coefficients = np.zeros_like(target)
    prior_coefficients[old] = prior.coefficients.reshape(-1, width)
    saved = field.predict_jets(xyz, frames)
    covariance = expanded.covariance(features, directions)
    covariance = (covariance+covariance.T)/2
    noise = load(parent/'demonstrated_procedure/parent_report.json')['selected']['noise']
    matrix = covariance.copy()
    matrix.flat[:: len(matrix)+1] += noise**2+1.e-14
    factor = cho_factor(matrix)
    alpha = cho_solve(factor, (target-saved).ravel()-((noise**2+1.e-14)*prior_coefficients).ravel())
    knots = sorted({i for patch in field.patches for i in patch.training_indices})
    rows = (width*np.asarray(knots)[:, None]+np.arange(width)).ravel()
    # Restrict changes to zero on the fixed radial scans. The covariance
    # multiplier already includes the conservative projected gradients.
    anchors = covariance[rows]
    response = cho_solve(factor, anchors.T)
    adjustment = np.linalg.lstsq(anchors @ response, anchors @ alpha, rcond=1.e-12)[0]
    alpha -= response @ adjustment
    if np.max(abs(anchors @ alpha)) > 1.e-9:
        raise ValueError('The all-observation fit changed an acquired scan knot')
    residual = replace(expanded, coefficients=prior_coefficients.ravel()+alpha)
    fitted = replace(field, parent=replace(field.parent, residual=residual))
    prediction = fitted.predict_jets(xyz, frames)
    error = abs(prediction-target)
    evidence = dict(refit_all_observations=True, host=host, source_model_sha256=sha256_file(model_path),
                    source_observations_sha256=sha256_file(observations), fit_count=len(target),
                    original_geometry_count=len(old), former_control_count=len(held), independent_control_count=0,
                    max_energy_error=float(error[:,0].max()), max_gradient_error=float(error[:,1:].max()),
                    rms_energy_error=float(np.sqrt(np.mean(error[:,0]**2))),
                    rms_gradient_error=float(np.sqrt(np.mean(error[:,1:]**2))),
                    max_scan_knot_change=float(np.max(abs(prediction[knots]-saved[knots]))))
    if evidence['max_scan_knot_change'] > 1.e-9:
        raise ValueError('The serialized fit must preserve the acquired values and slopes')
    validate_completed_field(parent, output, fitted, evidence)
    atomic_json_write(output/'all_observations.json', evidence, allow_nan=False)
    print(evidence, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'parent', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.case.resolve(), args.parent.resolve(), args.output.resolve())
