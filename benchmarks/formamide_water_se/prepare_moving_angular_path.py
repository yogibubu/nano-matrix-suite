"""Preserve the acquired native path while constructing a global angular atlas."""
from pathlib import Path
import json, itertools, os, sys
import numpy as np
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'): sys.path.insert(0, str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir(): sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_dvr.internal_tree import InternalTreeChart, MovingInternalTreeChart
from matrix_dvr.periodic_fields import fit_periodic_vector_field
from matrix_dvr.periodic_hermite import derivative_orders


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote scientific chart preparation only')
    out = ROOT/'global_angular_chart'; physical = np.load(out/'physical_source.npz'); native = np.load(ROOT/'analytic_4D'/'native_source.npz')
    tree = InternalTreeChart((0, 2, 1, 3, 4, 5, 7, 8, 6),
        ((), (0,), (0, 2), (0, 1, 2), (2, 0, 1), (2, 0, 1), (1, 0, 2), (7, 1, 0), (7, 8, 1)))
    a = physical['active_indices']; b = physical['bath_indices']; q = physical['displacement'][:, a]; cm = 219474.6313632
    c = physical['displacement'][:, b]; c1 = []; c2 = []
    for k in range(13):
        jet = tree.coordinate_jet(native['geometry_A'][k]); D = native['tangent_A_per_q'][k, :, :4]; DD = native['second_A_per_q2'][k, :, :4, :4]
        J = native['theta_first'][k]; Jinv = np.linalg.inv(J)
        first = jet['first'][b]@D@Jinv
        second_old = np.einsum('iab,aj,bk->ijk', jet['second'][b], D, D, optimize=True)+np.einsum('ia,ajk->ijk', jet['first'][b], DD)
        second = np.einsum('ijk,ja,kb->iab', second_old-np.einsum('ic,cjk->ijk', first, native['theta_second'][k]), Jinv, Jinv, optimize=True)
        c1.append(first); c2.append(second)
    c1 = np.array(c1); c2 = np.array(c2); eye = np.eye(4, dtype=int); orders = derivative_orders(4)
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    observations = np.array([c, *[c1[:, :, i] for i in range(4)], *[c2[:, :, i, j] for i, j in pairs]])
    powers = [tuple(e) for e in eye]; coefficients = list(c1[0].T)
    for i, j in pairs:
        powers.append(tuple(eye[i]+eye[j])); coefficients.append(c2[0, :, i, j]*(.5 if i == j else 1.))
    residual = [p for p in itertools.product(range(11), repeat=4) if 3 <= sum(p) <= 10]
    parity = np.array([-1 if int(k) in (14, 20) else 1 for k in b]); scale = np.max(abs(q), axis=0)
    path, audit = fit_periodic_vector_field(q, observations, orders=orders, powers=residual, scales=scale,
        tail_lengths_radian=scale*1.2, anchor_powers=powers, anchor_coefficients=coefficients,
        component_parity=parity, relative_ridge=1e-10, derivative_weights=[.15**sum(o) for o in orders], envelope_power=1)
    moving = MovingInternalTreeChart(tree, physical['reference_coordinates'], a, path)
    geometry_error = []; path_first_error = []; path_second_error = []
    for k in range(13):
        x = moving.geometry(q[k]); reference = physical['geometry_A'][k]
        geometry_error.append(float(np.max(abs(x-reference))))
        p1 = np.stack([path.evaluate(q[k:k+1], e)[0] for e in eye], axis=-1)
        p2 = np.stack([np.stack([path.evaluate(q[k:k+1], e+f)[0] for f in eye], axis=-1) for e in eye], axis=-2)
        path_first_error.append(float(np.max(abs(p1-c1[k])))); path_second_error.append(float(np.max(abs(p2-c2[k]))))
    G = physical['gradient_hartree']; H = physical['hessian_hartree']; transformed_g = []; transformed_h = []; transforms = []; seconds = []
    for k in range(13):
        T = np.zeros((21, 21)); T[a, np.arange(4)] = 1.; T[b, 4+np.arange(17)] = 1.; T[b, :4] = c1[k]
        Q = np.zeros((21, 21, 21)); Q[b, :4, :4] = c2[k]
        transformed_g.append(G[k]@T)
        transformed_h.append(T.T@H[k]@T+np.einsum('i,ijk->jk', G[k], Q))
        transforms.append(T); seconds.append(Q)
    Hnew = np.array(transformed_h); Gnew = np.array(transformed_g); T = transforms[0]; Q = seconds[0]
    cubic = np.einsum('abc,ai,bj,ck->ijk', physical['reference_cubic_hartree'], T, T, T, optimize=True)
    correction = np.einsum('ab,aij,bk->ijk', H[0], Q, T, optimize=True)
    cubic += correction+correction.transpose(0, 2, 1)+correction.transpose(2, 0, 1)
    # The electronic source holdout is untouched; geometry-only coordinate
    # construction uses all source geometries and no electronic observations.
    energy_gradient_error = float(np.max(abs(Gnew[:, :4]-native['gradient_hartree_per_theta']))*cm)
    energy_hessian_error = float(np.max(abs(Hnew[:, :4, :4]-native['hessian_hartree_per_theta2']))*cm)
    coverage = []; failures = []
    for theta in itertools.product(*([np.radians([-90., -45., 0., 45., 90.])]*3+[np.radians([-180., -120., -60., 0., 60., 120., 180.])])):
        try: moving.geometry(np.array(theta)); coverage.append(theta)
        except ValueError as error: failures.append(dict(degrees=np.degrees(theta).tolist(), error=str(error)))
    report = dict(schema='matrix.benchmark.moving_angular_path.v1', new_QM=0, geometry_only_construction=True,
        geometry_source_count=13, electronic_holdout_unchanged=True, path_fit=audit,
        source_geometry_errors_A=geometry_error, source_path_first_errors=path_first_error, source_path_second_errors=path_second_error,
        full_chain_gradient_error_cm=energy_gradient_error, full_chain_Hessian_error_cm=energy_hessian_error,
        broad_geometry_count=len(coverage), broad_geometry_failures=failures, final_DeltaVib_ready=False,
        source_path_preserved=bool(max(geometry_error)<1e-4 and energy_gradient_error<1e-5 and energy_hessian_error<1e-4))
    (out/'moving_path.json').write_text(json.dumps(dict(tree=tree.to_dict(), reference_values=physical['reference_coordinates'].tolist(), active_indices=a.tolist(), field=path.to_dict()), indent=2)+'\n')
    (out/'moving_path_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(out/'moving_path_source.npz', q=q, geometry_A=physical['geometry_A'], gradient_hartree=Gnew, hessian_hartree=Hnew,
        energy_hartree=physical['energy_hartree'], reference_cubic_hartree=cubic, validation=physical['validation'], reference=physical['reference'],
        exact_path_first=c1, exact_path_second=c2, masses_amu=physical['masses_amu'])
    print(json.dumps(report, indent=2), flush=True)
    if not report['source_path_preserved'] or failures: raise ValueError('Moving angular path did not pass geometry/source conservation')


if __name__ == '__main__': main()
