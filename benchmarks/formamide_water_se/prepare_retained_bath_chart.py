"""Fit geometry-only continuation of the original 17 transverse coordinates.

All inputs after the 13 electronic source geometries are analytic coordinate
replays. No electronic observations or additional QM enter this construction.
"""
from pathlib import Path
import itertools, json, os, sys
import numpy as np
from scipy.linalg import logm
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'): sys.path.insert(0, str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir(): sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_dvr.periodic_fields import PeriodicVectorField, fit_periodic_vector_field
from matrix_dvr.internal_tree import InternalTreeChart, MovingInternalTreeChart
from matrix_dvr.retained_bath_chart import RetainedBathInternalTreeChart


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote scientific numerics only')
    out = ROOT/'global_angular_chart'; z = np.load(out/'analytic_transport_samples.npz')
    source = np.load(out/'physical_source.npz'); a = source['active_indices']; b = source['bath_indices']
    q = z['q']; N, d = q.shape; n = len(b); nv = n+d; eye = np.eye(d, dtype=int)
    A, A1 = z['native_to_natural_bath_first'], z['native_to_natural_bath_first_active']
    c1, c2 = z['path_first'], z['path_second']; U, U1 = A[:, a], A1[:, a]
    effective = A[:, b]-np.einsum('pij,pjk->pik', c1, U)
    effective1 = A1[:, b]-np.einsum('pijc,pjk->pikc', c2, U)-np.einsum('pij,pjkc->pikc', c1, U1)
    base = effective[0]; relative = np.linalg.solve(base, effective)
    relative1 = np.stack([np.linalg.solve(base, effective1[..., k]) for k in range(d)], axis=-1)
    cache = out/'retained_frame_log_geometry.npz'
    # This cache is reusable only for the exact complete kinematic arrays.
    import hashlib
    digest = hashlib.sha256(b''.join(np.ascontiguousarray(x).tobytes() for x in (q, relative, relative1))).hexdigest()
    if cache.exists() and str(np.load(cache)['input_digest']) == digest:
        cached = np.load(cache); logs, logs1 = cached['logs'], cached['logs1']
    else:
        logs = np.empty((N, n, n)); logs1 = np.empty((N, n, n, d)); zero = np.zeros((n, n))
        for k in range(N):
            value = logm(relative[k])
            if np.max(abs(value.imag)) > 1e-9: raise ValueError('No real principal geometric frame logarithm')
            logs[k] = value.real
            for j in range(d):
                block = logm(np.block([[relative[k], relative1[k, :, :, j]], [zero, relative[k]]]))
                if np.max(abs(block.imag)) > 1e-9: raise ValueError('Complex frame-log derivative')
                logs1[k, :, :, j] = block[:n, n:].real
            if k % 50 == 0: print(json.dumps(dict(stage='geometric_frame_log', completed=k+1, total=N)), flush=True)
        # Exact reference logarithm and its Frechet derivative at identity.
        logs[0] = 0.; logs1[0] = relative1[0]
        np.savez_compressed(cache, logs=logs, logs1=logs1, input_digest=digest)
    descriptor = json.loads((out/'enriched_moving_path.json').read_text()); t = descriptor['tree']
    tree = InternalTreeChart(tuple(t['order']), tuple(tuple(r) for r in t['references']))
    path = MovingInternalTreeChart(tree, np.array(descriptor['reference_values']), a, PeriodicVectorField.from_dict(descriptor['field']))
    old_parity = np.r_[np.ones(n-2, int), -np.ones(2, int)]
    natural_parity = np.array([-1 if k in (14, 20) else 1 for k in range(nv)])
    tri = np.tril_indices(n)
    orders = [(0,)*d]+[tuple(e) for e in eye]; scale = np.max(abs(q), axis=0)
    plan = dict(schema='matrix.benchmark.retained_bath_geometry_plan.v1', analytic_samples=N, new_QM=0,
        electronic_acquisition_unchanged=True, degrees=[6, 8], frame='Beff(theta)=Beff(0) exp(S(theta))',
        source='Only previously generated analytic coordinate geometry jets',
        active_domain_degrees=[[-90,90]]*3+[[-180,180]], physical_tail_qualification=False)
    (out/'retained_bath_geometry_plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    cases = []
    for degree in plan['degrees']:
        residual = [p for p in itertools.product(range(degree+1), repeat=d) if 2 <= sum(p) <= degree]
        def fit_jet(values, first, parity):
            values = values.reshape(N, -1); first = first.reshape(N, -1, d)
            obs = np.array([values]+[first[:, :, j] for j in range(d)])
            anchors = [(0,)*d]+[tuple(e) for e in eye]
            coefficients = np.array([values[0]]+[first[0, :, j] for j in range(d)])
            return fit_periodic_vector_field(q, obs, orders=orders, powers=residual, scales=scale,
                tail_lengths_radian=scale*2., anchor_powers=anchors, anchor_coefficients=coefficients,
                component_parity=parity, relative_ridge=1e-12, derivative_weights=[1.]+[.15]*d,
                envelope_power=2)
        ufield, uaudit = fit_jet(U, U1, np.tile(-old_parity, d))
        sfield, saudit = fit_jet(logs, logs1, (old_parity[:, None]*old_parity[None, :]).reshape(-1))
        bath_values = z['native_to_natural_bath_second'][:, :, tri[0], tri[1]].reshape(N, -1)
        bparity = (natural_parity[:, None]*old_parity[tri[0]][None, :]*old_parity[tri[1]][None, :]).reshape(-1)
        bfield, baudit = fit_periodic_vector_field(q, bath_values[None], orders=[(0,)*d],
            powers=[p for p in itertools.product(range(degree+1), repeat=d) if 1 <= sum(p) <= degree],
            scales=scale, tail_lengths_radian=scale*2., anchor_powers=[(0,)*d], anchor_coefficients=bath_values[:1],
            component_parity=bparity, relative_ridge=1e-12, derivative_weights=[1.], envelope_power=2)
        model = RetainedBathInternalTreeChart(path, base, ufield, sfield, bfield)
        dest = out/f'retained_bath_geometry_degree{degree}.json'
        dest.write_text(json.dumps(model.to_dict(), indent=2)+'\n')
        replay = RetainedBathInternalTreeChart.from_dict(json.loads(dest.read_text()))
        minimum = np.inf; maximum_condition = 0.; failures = []
        jet = replay.internal_jets(q)
        error = np.stack([np.max(abs(jet['first'][:,:,d:]-A),axis=(1,2)),
            np.max(abs(jet['second'][:,:,d:,:d]-A1),axis=(1,2,3)),
            np.max(abs(jet['second'][:,:,d:,d:]-z['native_to_natural_bath_second']),axis=(1,2,3))],axis=1)
        grid = np.array(list(itertools.product(*([np.linspace(-np.pi/2, np.pi/2, 5)]*3+[np.linspace(-np.pi, np.pi, 9)]))))
        path_values = replay.path.path_field.evaluate(grid)
        for k, theta in enumerate(grid):
            try:
                natural = replay.path.reference_values.copy(); natural[a] += theta; natural[b] += path_values[k]
                tree.geometry(natural)
            except (ValueError, np.linalg.LinAlgError) as exc:
                failures.append(dict(degrees=np.degrees(theta).tolist(), error=str(exc)))
        try:
            wide = replay.internal_jets(grid)
            singular = np.linalg.svd(wide['first'], compute_uv=False)
            minimum = float(singular[:,-1].min()); maximum_condition = float(np.max(singular[:,0]/singular[:,-1]))
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures.append(dict(degrees=None, error=str(exc)))
        row = dict(degree=degree, U_fit=uaudit, log_frame_fit=saudit, bath_curvature_fit=baudit,
            source_maximum_errors=dict(zip(('bath_first','active_bath_second','bath_second'), error[:13].max(axis=0).tolist())),
            entire_analytic_envelope_maximum_errors=dict(zip(('bath_first','active_bath_second','bath_second'), error.max(axis=0).tolist())),
            reference_errors=error[0].tolist(), wide_internal_minimum_singular=minimum,
            wide_internal_maximum_condition=maximum_condition, wide_failures=failures[:12], wide_failure_count=len(failures),
            geometry_only=True, final_DeltaVib_ready=False)
        cases.append(row); print(json.dumps(row), flush=True)
    (out/'retained_bath_geometry_comparison.json').write_text(json.dumps(dict(cases=cases, new_QM=0,
        automatically_adopted=False, kinematic_accuracy_does_not_validate_electronic_tails=True), indent=2)+'\n')


if __name__ == '__main__': main()
