"""Finite shape-feasibility diagnostic in the existing C2 quintic family.

Energies and first derivatives are fixed. Only shared nodal second
derivatives vary. A linear program tests monotonicity on compatible intervals;
quartic-derivative critical points supply additional exact separation cuts.
No molecular field is replaced, and no new electronic observation is used.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly, PPoly
from scipy.optimize import linprog
from two_molecular_reactions import host_identity


def feasibility(record):
    r = np.array(record['radii']); e = np.array(record['energies']); g = np.array(record['radial'])
    if record['coordinate'] == 'inverse':
        order = np.arange(len(r)-1, -1, -1); t = (1/r)[order]
        e, g = e[order], (-r*r*g)[order]
    else:t = r
    n = len(t)
    base = BPoly.from_derivatives(t, [[v, d, 0.] for v, d in zip(e, g)])
    columns = [BPoly.from_derivatives(t, [[0., 0., v] for v in np.eye(n)[j]]) for j in range(n)]
    secant = np.diff(e)/np.diff(t)
    active = np.flatnonzero((secant*g[:-1] >= 0)&(secant*g[1:] >= 0)&(secant != 0))
    points = []; signs = []; margins = []
    interval_margins = {int(i):1e-8*min(abs(g[i]), abs(g[i+1])) for i in active}
    for i in active:
        local = np.linspace(t[i], t[i+1], 33)
        points.extend(local); signs.extend([float(np.sign(secant[i]))]*len(local))
        margins.extend([interval_margins[int(i)]]*len(local))
    if not active.size:return dict(feasible=None, reason='no interval with compatible monotonic data')
    # L1 curvature minimization is diagnostic only; it is not a new fit score.
    history = []
    for iteration in range(32):
        q = np.array(points); s = np.array(signs)
        matrix = np.column_stack([p.derivative()(q) for p in columns])
        scale = np.linalg.norm(matrix, axis=0); scale = np.maximum(scale, np.finfo(float).tiny)
        # Express inequalities in the unchanged 1e-4 derivative units so
        # the LP's absolute residual does not dominate the root certificate.
        a = -s[:, None]*matrix/scale/1e-4
        b = (s*base.derivative()(q)-np.asarray(margins))/1e-4
        eye = np.eye(n)
        A = np.block([[a, np.zeros_like(a)], [eye, -eye], [-eye, -eye]])
        B = np.r_[b, np.zeros(2*n)]
        result = linprog(np.r_[np.zeros(n), np.ones(n)], A_ub=A, b_ub=B,
            bounds=[(None, None)]*n+[(0., None)]*n, method='highs',
            options={'primal_feasibility_tolerance':1e-10, 'dual_feasibility_tolerance':1e-10})
        history.append(dict(iteration=iteration, success=bool(result.success),
            status=int(result.status), message=result.message, constraints=len(B)))
        if not result.success:
            return dict(feasible=False, compatible_intervals=active.tolist(), history=history,
                        exact_energies_and_first_derivatives=True, curve_replaced=False)
        h = result.x[:n]/scale
        poly = BPoly.from_derivatives(t, [[v, d, dd] for v, d, dd in zip(e, g, h)])
        derivative = PPoly.from_bernstein_basis(poly).derivative()
        critical = derivative.derivative().roots(extrapolate=False)
        minima = []; deficits = []
        for i in active:
            candidates = np.r_[t[i], t[i+1], critical[(critical > t[i])&(critical < t[i+1])]]
            values = np.sign(secant[i])*derivative(candidates)
            worst = int(np.argmin(values)); minima.append(float(values[worst]))
            margin = interval_margins[int(i)]; deficits.append(float(margin-values[worst]))
            if values[worst] < margin-1e-12:
                points.append(float(candidates[worst])); signs.append(float(np.sign(secant[i])))
                margins.append(margin)
        history[-1]['minimum_signed_derivative_at_critical_points'] = min(minima)
        if max(deficits) <= 1e-12:
            roots = derivative.roots(extrapolate=False)
            interior = roots[np.isfinite(roots)&(roots > t[0])&(roots < t[-1])]
            return dict(feasible=True, compatible_intervals=active.tolist(),
                shared_second_derivatives=h.tolist(), minimum_signed_derivative=min(minima),
                polynomial_derivative_roots=interior.tolist(), history=history,
                numeric_shape_certificate_tolerance=1e-12,
                interval_positive_derivative_margins=interval_margins,
                exact_energies_and_first_derivatives=True, curve_replaced=False,
                original_accuracy_gates_changed=False)
    return dict(feasible=False, reason='finite separation-cut cap reached', history=history,
                curve_replaced=False)


def run(previous, output):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    source = previous/'qualification/final_scan_complete/model.json'
    data = json.loads(source.read_text()); rows = []; seen = set()
    for patch in data['patches']:
        members = tuple(patch['training_indices'])
        if members in seen:continue
        seen.add(members)
        rows.append(dict(training_indices=list(members), result=feasibility(patch['electronic'])))
    report = dict(schema='matrix.vrc.c2-radial-shape-feasibility.v1', host=host,
        source_model_sha256=sha256_file(source), driver_sha256=sha256_file(__file__),
        rays=rows, controls_used=False, new_qm=0, production_field_modified=False,
        multidimensional_shape_certified=False, candidate_fits_started=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(output, report, allow_nan=False); print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('previous', type=Path); p.add_argument('output', type=Path)
    a = p.parse_args(); run(a.previous.resolve(), a.output.resolve())
