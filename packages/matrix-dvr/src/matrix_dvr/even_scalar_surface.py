"""Finite-domain even scalar potentials from a fixed electronic sample set.

The rational and C2 piecewise forms are explicit alternatives to a global
even polynomial. Reflection partners are never independent validation data.
No electronic backend is called and extrapolation is forbidden.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.interpolate import CubicSpline, PPoly

FAMILIES = frozenset({'even_rational_6_4', 'even_piecewise_c2'})
PROTOCOL_ID = 'dvr-sparse-analytic-fit.v2'


@dataclass(frozen=True)
class EvenScalarSurface:
    family: str
    radius: float
    offset: float
    coefficients: np.ndarray
    knots: np.ndarray

    def evaluate(self, coordinates):
        q = np.asarray(coordinates, float)
        if q.ndim == 2 and q.shape[1] == 1:
            q = q[:, 0]
        if q.ndim != 1 or not np.isfinite(q).all():
            raise ValueError('one finite scalar coordinate required')
        if np.any(abs(q) > self.radius * (1 + 1e-12)):
            raise ValueError('scalar DVR potential cannot extrapolate')
        z = (q / self.radius)**2
        if self.family == 'even_rational_6_4':
            a, b, c, d, e = self.coefficients
            return self.offset + z * (a + z * (b + z * c)) / (1 + z * (d + z * e))
        if self.family == 'even_piecewise_c2':
            return self.offset + PPoly(self.coefficients, self.knots, extrapolate=False)(z)
        raise ValueError('unsupported even scalar family')

    def shape_audit(self):
        if self.family == 'even_rational_6_4':
            a, b, c, d, e = self.coefficients
            candidates = [0., 1.]
            if e and 0 < -d / (2 * e) < 1:
                candidates.append(-d / (2 * e))
            minimum = float(min(1 + z * (d + z * e) for z in candidates))
            resolution = 64 * np.finfo(float).eps * max(1., abs(d), abs(e))
            if minimum <= resolution:
                raise ValueError('rational potential has a pole or unresolved denominator on the domain')
            return dict(pole_free=True, minimum_denominator=minimum,
                        denominator_check='all endpoints and interior stationary points in Q^2')
        if self.family == 'even_piecewise_c2':
            if (self.coefficients.shape != (4, len(self.knots)-1)
                    or len(self.knots) < 4 or np.any(np.diff(self.knots) <= 0)
                    or self.knots[0] != 0. or self.knots[-1] != 1.):
                raise ValueError('complete ordered C2 polynomial pieces required')
            jumps = []
            for order in range(3):
                derivative = PPoly(self.coefficients, self.knots).derivative(order)
                scale = max(1., float(np.max(abs(derivative(self.knots)))))
                delta = []
                for j in range(1, len(self.knots)-1):
                    # Evaluate adjacent polynomial pieces at the same knot;
                    # finite coordinate offsets would confuse continuity with slope.
                    left = np.polyval(derivative.c[:, j-1], self.knots[j]-self.knots[j-1])
                    right = derivative.c[-1, j]
                    delta.append(abs(left-right))
                error = float(max(delta, default=0.))
                if error > 4096 * np.finfo(float).eps * scale:
                    raise ValueError('piecewise potential fails C2 continuity')
                jumps.append(error)
            return dict(continuity='C2 in Q^2 and Q', boundary_condition='not-a-knot',
                        maximum_value_first_second_derivative_jumps=jumps)
        raise ValueError('unsupported even scalar family')


def _unique_even_samples(coordinates, values):
    q = np.asarray(coordinates, float)
    if q.ndim == 2 and q.shape[1] == 1:
        q = q[:, 0]
    y = np.asarray(values, float)
    if (q.ndim != 1 or y.shape != q.shape or not len(q) or not np.isfinite(q).all()
            or not np.isfinite(y).all() or np.any(np.diff(q) <= 0)
            or not np.allclose(q, -q[::-1], atol=1e-12, rtol=0)
            or not np.allclose(y, y[::-1], atol=1e-8, rtol=0)):
        raise ValueError('ordered reflection-consistent scalar samples required')
    positive = q >= 0
    if not np.any(q == 0) or q[-1] <= 0:
        raise ValueError('retained planar anchor and positive coordinate extent required')
    return q[positive], y[positive]


def fit_even_scalar_surface(coordinates, values, *, family):
    q, y = _unique_even_samples(coordinates, values)
    radius = float(q[-1]); offset = float(y[0]); z = (q / radius)**2
    if family == 'even_rational_6_4':
        delta = y-offset
        design = np.column_stack((z, z*z, z**3, -delta*z, -delta*z*z))
        if len(q) < 6 or np.linalg.matrix_rank(design) != 5:
            raise ValueError('five independent nonzero samples required for rational degree 6/4')
        coefficients = np.linalg.lstsq(design, delta, rcond=None)[0]
        model = EvenScalarSurface(family, radius, offset, coefficients, np.empty(0))
    elif family == 'even_piecewise_c2':
        if len(q) < 4:
            raise ValueError('at least four independent knots required for C2 interpolation')
        spline = CubicSpline(z, y-offset, bc_type='not-a-knot', extrapolate=False)
        model = EvenScalarSurface(family, radius, offset, spline.c, spline.x)
    else:
        raise ValueError('explicit extended even scalar family required')
    model.shape_audit()
    return model


def run_even_scalar_surface_request(request_path):
    from matrix_core import resolve_keymaker_protocol
    from .analytic_surface import validate_sample_plan
    path = Path(request_path).resolve(); raw = path.read_bytes(); request = json.loads(raw)
    protocol = resolve_keymaker_protocol(PROTOCOL_ID)
    q = np.asarray(request['training_coordinates'], float)
    if q.ndim == 2 and q.shape[1] == 1:
        q = q[:, 0]
    y = np.asarray(request['energies_cm'], float)
    validate_sample_plan(sample_count=len(q), sample_budget=request['sample_budget'],
                         adaptive_qm=request.get('adaptive_qm', False))
    _unique_even_samples(q, y)
    indices = request['validation_indices']
    if (not indices or any(isinstance(i, bool) or not isinstance(i, int) for i in indices)
            or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(q)):
        raise ValueError('distinct in-budget held-out validation indices required')
    mask = np.zeros(len(q), bool); mask[indices] = True
    if not np.array_equal(mask, mask[::-1]):
        raise ValueError('hold out both reflection partners to prevent validation leakage')
    if mask[0] or mask[-1] or np.any(mask & (q == 0)):
        raise ValueError('retain domain endpoints and the planar energy anchor')
    tolerance = float(request['max_validation_error_cm'])
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('positive unchanged validation tolerance required')
    family = request['family']
    trial = fit_even_scalar_surface(q[~mask], y[~mask], family=family)
    error = float(np.max(abs(trial.evaluate(q[mask])-y[mask])))
    if error > tolerance:
        raise ValueError('extended even scalar fit fails held-out validation')
    model = fit_even_scalar_surface(q, y, family=family)
    residual = float(np.max(abs(model.evaluate(q)-y)))
    if residual > tolerance:
        raise ValueError('extended even scalar fit fails sample residual gate')
    axes = request['grid_axes']
    if len(axes) != 1:
        raise ValueError('one scalar DVR grid required')
    nodes = np.asarray(axes[0], float)
    if nodes.ndim != 1 or len(nodes) < 2 or not np.isfinite(nodes).all() or np.any(np.diff(nodes) <= 0):
        raise ValueError('ordered finite DVR grid required')
    dense = model.evaluate(nodes)
    out = (path.parent/request.get('output_directory', 'analytic_surface')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    artifact = out/'analytic_dvr_grid.npz'
    np.savez_compressed(artifact, coordinates=nodes[:, None], potential_cm=dense,
                        family=model.family, radius=model.radius, offset=model.offset,
                        coefficients=model.coefficients, knots=model.knots)
    report = dict(schema='matrix.dvr.analytic_surface_result.v1', policy_id=PROTOCOL_ID,
                  policy_sha256=protocol.sha256, request_sha256=hashlib.sha256(raw).hexdigest(),
                  sample_count=len(q), independent_sample_count=int(np.count_nonzero(q >= 0)),
                  sample_budget=request['sample_budget'], family=family,
                  validation_max_error_cm=error, fit_max_error_cm=residual,
                  validation_tolerance_cm=tolerance, shape=model.shape_audit(),
                  grid_source='analytic_function_only', QM_evaluations_for_generated_grid=0,
                  artifact=str(artifact), artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                  status='fit_validated')
    target = out/'analytic_surface_result.json'
    target.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return target


def read_even_scalar_surface(artifact):
    with np.load(artifact, allow_pickle=False) as data:
        model = EvenScalarSurface(str(data['family']), float(data['radius']),
                                  float(data['offset']), data['coefficients'], data['knots'])
    if (not np.isfinite([model.radius, model.offset]).all() or model.radius <= 0
            or not np.isfinite(model.coefficients).all() or not np.isfinite(model.knots).all()):
        raise ValueError('finite scalar potential coefficients required')
    model.shape_audit()
    return model
