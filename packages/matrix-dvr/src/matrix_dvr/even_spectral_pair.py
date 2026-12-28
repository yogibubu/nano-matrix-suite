"""Symmetric adiabatic-pair energy interpolation through spectral invariants.

The energy sum and squared gap are even polynomials. Their square-root
eigenvalues can describe an avoided crossing without a high-order scalar fit.
No electronic eigenvectors, mixing angles or derivative couplings are inferred.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from .analytic_surface import fit_analytic_surface, validate_sample_plan, POLICY_ID, POLICY_SHA256


@dataclass(frozen=True)
class EvenSpectralPair:
    trace: object
    squared_gap: object

    def minimum_squared_gap(self):
        model = self.squared_gap
        coefficients = np.zeros(max(t[0] for t in model.terms)+1)
        for value, term in zip(model.coefficients, model.terms):
            coefficients[term[0]] = value
        derivative = np.polynomial.chebyshev.chebder(coefficients)
        roots = np.polynomial.chebyshev.chebroots(derivative)
        interior = roots.real[(abs(roots.imag) < 1e-10) & (abs(roots.real) <= 1.)]
        return float(np.min(np.polynomial.chebyshev.chebval(np.r_[-1., interior, 1.], coefficients)))

    def evaluate(self, coordinates):
        trace = self.trace.evaluate(coordinates)
        gap2 = self.squared_gap.evaluate(coordinates)
        if np.any(gap2 <= 0):
            raise ValueError('positive squared gap required; clipping would change the model')
        gap = np.sqrt(gap2)
        return np.column_stack(((trace-gap)/2, (trace+gap)/2))


def fit_even_spectral_pair(coordinates, energies_cm, *, degree):
    q = np.asarray(coordinates, float).reshape(-1)
    energies = np.asarray(energies_cm, float)
    if energies.shape != (len(q), 2) or not np.isfinite(energies).all() or np.any(energies[:, 1] <= energies[:, 0]):
        raise ValueError('ordered distinct finite adiabatic pair required')
    # Remove one common energy origin before fitting; do not zero each branch.
    origin = float(energies[np.argmin(abs(q)), 0])
    shifted = energies-origin
    trace = fit_analytic_surface(q, shifted.sum(axis=1), degree=degree, family='even_chebyshev')
    gap = fit_analytic_surface(q, np.diff(shifted, axis=1).ravel()**2, degree=degree, family='even_chebyshev')
    model = EvenSpectralPair(trace, gap)
    if model.minimum_squared_gap() <= 0:
        raise ValueError('squared-gap polynomial is not positive over the complete fitted domain')
    return model, origin


def run_even_spectral_pair_request(request_path):
    request_path = Path(request_path).resolve()
    raw = request_path.read_bytes(); request = json.loads(raw)
    q = np.asarray(request['training_coordinates'], float).reshape(-1)
    energies = np.asarray(request['energies_cm'], float)
    validate_sample_plan(sample_count=len(q), sample_budget=request['sample_budget'], adaptive_qm=request.get('adaptive_qm', False))
    indices = request['validation_indices']
    if not indices or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(q):
        raise ValueError('distinct in-budget held-out validation points required')
    if (energies.shape != (len(q), 2) or np.any(np.diff(q) <= 0)
            or not np.allclose(q, -q[::-1], atol=1e-12, rtol=0)
            or not np.allclose(energies, energies[::-1], atol=1e-8, rtol=0)):
        raise ValueError('ordered reflection-consistent pair and symmetric coordinate domain required')
    heldout = np.zeros(len(q), bool); heldout[indices] = True
    tolerance = float(request['max_validation_error_cm'])
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('positive declared energy tolerance required')
    trial, origin = fit_even_spectral_pair(q[~heldout], energies[~heldout], degree=request['degree'])
    error = float(np.max(abs(trial.evaluate(q[heldout])+origin-energies[heldout])))
    if error > tolerance:
        raise ValueError('adiabatic-pair fit fails held-out energy validation')
    model, origin = fit_even_spectral_pair(q, energies, degree=request['degree'])
    residual = float(np.max(abs(model.evaluate(q)+origin-energies)))
    if residual > tolerance:
        raise ValueError('adiabatic-pair fit fails sample energy residual gate')
    axes = request['grid_axes']
    if len(axes) != 1:
        raise ValueError('one explicit nonperiodic DVR coordinate required')
    nodes = np.asarray(axes[0], float)
    if nodes.ndim != 1 or len(nodes) < 2 or np.any(np.diff(nodes) <= 0):
        raise ValueError('increasing finite analytic grid required')
    values = model.evaluate(nodes)+origin
    out = (request_path.parent/request.get('output_directory', 'even_spectral_pair')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    artifact = out/'analytic_adiabatic_pair.npz'
    np.savez_compressed(artifact, coordinates=nodes, adiabatic_energies_cm=values,
        energy_origin_cm=origin, trace_coefficients=model.trace.coefficients,
        gap_squared_coefficients=model.squared_gap.coefficients, terms=model.trace.terms,
        center=model.trace.center, scale=model.trace.scale)
    report = dict(schema='matrix.dvr.analytic_surface_result.v1', policy_id=POLICY_ID,
        policy_sha256=POLICY_SHA256, request_sha256=hashlib.sha256(raw).hexdigest(),
        family='even_spectral_pair', degree=request['degree'], sample_count=len(q),
        sample_budget=request['sample_budget'], validation_max_error_cm=error,
        fit_max_error_cm=residual, minimum_squared_gap_cm2=model.minimum_squared_gap(),
        positivity_check='all real stationary points and both domain endpoints',
        grid_source='analytic_function_only', QM_evaluations_for_generated_grid=0,
        artifact=str(artifact), artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        status='fit_validated',
        scope='adiabatic energy interpolation only; electronic mixing and derivative couplings are not inferred')
    target = out/'analytic_surface_result.json'
    target.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return target
