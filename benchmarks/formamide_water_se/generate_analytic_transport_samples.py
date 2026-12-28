"""Enrich chart transport from analytic functions and geometries only, no QM.

The electronic acquisition remains exactly 12 points plus the parent. Extra
samples replay the accepted analytic 21-component model and its derivatives.
"""
from pathlib import Path
import json, itertools, os, sys
import numpy as np
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'): sys.path.insert(0, str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir(): sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_smith import read_gic_definition_from_xyzin, build_eckart_constrained_gic_chart, build_gic_b_matrix
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative
from matrix_dvr.internal_tree import InternalTreeChart
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface
from matrix_dvr.field_pullback import pullback_scalar_jet
from matrix_dvr.periodic_fields import fit_periodic_vector_field
from matrix_dvr.periodic_hermite import derivative_orders


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote analytic replay only')
    src = ROOT/'analytic_4D'; out = ROOT/'global_angular_chart'; native = np.load(src/'native_source.npz')
    physical = np.load(out/'physical_source.npz'); a = physical['active_indices']; b = physical['bath_indices']
    cfg = np.load(ROOT/'chart.npz'); change = np.load(src/'bath_source_polynomial.npz')['coordinate_rechart']; S = cfg['sonic_displacement_per_q']@change
    definition = read_gic_definition_from_xyzin(ROOT/'smith.xyzin')
    original = build_eckart_constrained_gic_chart(definition, cfg['reference_A'], cfg['masses_amu'], tolerance=1e-12, max_iterations=120)
    tree = InternalTreeChart((0, 2, 1, 3, 4, 5, 7, 8, 6),
        ((), (0,), (0, 2), (0, 1, 2), (2, 0, 1), (2, 0, 1), (1, 0, 2), (7, 1, 0), (7, 8, 1)))
    q0 = physical['reference_coordinates']; bath = HermiteQuadraticBath.from_dict(json.loads((src/'hermite_bath_model_positions.json').read_text()))
    potential = DampedPeriodicHermiteSurface.from_dict(json.loads((out/'damped_periodic_case9.json').read_text()))
    chemical_q = native['q']; axis_nodes = int(os.environ.get('IA_ANALYTIC_TRANSPORT_NODES', '5'))
    if axis_nodes < 3 or axis_nodes % 2 != 1: raise ValueError('Odd finite analytic replay order >=3 required')
    # Cover the entire accepted model envelope, including both source
    # holdouts. These nodes evaluate functions, never electronic energies.
    extra = np.array(list(itertools.product(*[np.linspace(-s, s, axis_nodes) for s in bath.scale])))
    samples = [q.copy() for q in chemical_q]
    for q in extra:
        if not any(np.max(abs(q-p)) < 1e-10 for p in samples): samples.append(q)
    samples = np.array(samples); values = bath.evaluate(samples); eye = np.eye(4, dtype=int); records = []; minima = []; retained_cubic = None
    (out/'analytic_transport_plan.json').write_text(json.dumps(dict(schema='matrix.benchmark.analytic_transport_plan.v1',
        source='Accepted analytic model and exact coordinate geometry, never additional electronic data',
        electronic_acquisition_count=12, parent_reused=True, new_QM=0, analytic_samples=len(samples), native_q=samples.tolist(),
        all_21_components_retained=True), indent=2)+'\n')
    for k, q in enumerate(samples):
        x = original.geometry_at_displacement_angstrom(S@np.r_[q, np.zeros(17)])
        B = np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=x).rows)
        augmented = np.vstack([B, original.rigid_constraint_rows])
        D = np.linalg.solve(augmented, np.vstack([S, np.zeros((6, 21))]))
        bp = build_sparse_gic_b_matrix_derivative(definition, coordinates_angstrom=x)
        if bp.numerical_fallback_primitives: raise ValueError('Analytic native curvature required')
        rhs = -np.einsum('iab,aj,bk->ijk', bp.to_dense(), D, D, optimize=True)
        DD = np.linalg.solve(augmented, np.vstack([rhs.reshape(21, -1), np.zeros((6, 441))])).reshape(27, 21, 21)
        natural = tree.coordinate_jet(x); Jnat = natural['first']@D
        Qnat = np.einsum('iab,aj,bk->ijk', natural['second'], D, D, optimize=True)+np.einsum('ia,ajk->ijk', natural['first'], DD)
        raw = tree.values(x)-q0
        for i, p in enumerate(tree.primitives):
            if p.kind == 'dihedral': raw[i] = np.arctan2(np.sin(raw[i]), np.cos(raw[i]))
        theta = raw[a]; ja = Jnat[a, :4]; qa = Qnat[a, :4, :4]; inverse_active = np.linalg.inv(ja)
        c1 = Jnat[b, :4]@inverse_active
        c2 = np.einsum('ijk,ja,kb->iab', Qnat[b, :4, :4]-np.einsum('ic,cjk->ijk', c1, qa), inverse_active, inverse_active, optimize=True)
        J = np.vstack([Jnat[a], Jnat[b]-c1@Jnat[a]])
        Qb = Qnat[b]-np.einsum('ia,ajk->ijk', c1, Qnat[a])-np.einsum('iab,aj,bk->ijk', c2, Jnat[a], Jnat[a], optimize=True)
        Q = np.concatenate([Qnat[a], Qb]); inverse = np.linalg.inv(J)
        inverse_second = -np.einsum('ai,ijk,jb,kc->abc', inverse, Q, inverse, inverse, optimize=True)
        ge = np.array([potential.evaluate(theta[None], e, allow_extrapolation=True)[0] for e in eye])
        he = np.array([[potential.evaluate(theta[None], e+f, allow_extrapolation=True)[0] for f in eye] for e in eye])
        old_g = np.r_[ja.T@ge, values['force'][k]]
        old_h = np.block([[ja.T@he@ja+np.einsum('i,ijk->jk', ge, qa), values['force_first'][k].T],
                          [values['force_first'][k], values['hessian'][k]]])
        # Keep the accepted transverse coordinates. Only the active path is
        # reparameterized: q_old=chi(theta), with b_old unchanged. This avoids
        # a second quadratic truncation in a different transverse slice.
        active_inverse_second = -np.einsum('ai,ijk,jb,kc->abc', inverse_active, qa, inverse_active, inverse_active, optimize=True)
        retained_first = np.eye(21); retained_first[:4, :4] = inverse_active
        retained_second = np.zeros((21, 21, 21)); retained_second[:4, :4, :4] = active_inverse_second
        retained = pullback_scalar_jet(old_g, old_h, retained_first, retained_second)
        if k == 0:
            source_cubic = np.load(src/'bath_source_polynomial.npz')['source_cubic_cm']
            retained_cubic = np.einsum('abc,ai,bj,ck->ijk', source_cubic, retained_first, retained_first, retained_first, optimize=True)
            correction = np.einsum('ab,aij,bk->ijk', old_h, retained_second, retained_first, optimize=True)
            retained_cubic += correction+correction.transpose(0, 2, 1)+correction.transpose(2, 0, 1)
        model = pullback_scalar_jet(old_g, old_h, inverse, inverse_second)
        minima.append(float(np.linalg.eigvalsh(model['hessian'][4:, 4:]).min()))
        records.append(dict(q=theta, native_q=q, gradient_cm=model['gradient'], hessian_cm=model['hessian'], geometry_A=x,
            bath_tangents_A=(D@inverse)[:, 4:],
            retained_gradient_cm=retained['gradient'], retained_hessian_cm=retained['hessian'],
            retained_bath_tangents_A=D[:, 4:], native_to_natural_bath_first=Jnat[:, 4:],
            native_to_natural_bath_second=Qnat[:, 4:, 4:],
            native_to_natural_bath_first_active=np.einsum('iba,ac->ibc', Qnat[:, 4:, :4], inverse_active),
            path_offset=raw[b], path_first=c1, path_second=c2,
            validation=bool(k < 13 and native['validation'][k]), reference=bool(k == 0)))
        if k % 10 == 0: print(json.dumps(dict(stage='algebraic_full_field_replay', completed=k+1, total=len(samples), new_QM=0)), flush=True)
    arrays = {key:np.array([r[key] for r in records]) for key in records[0]}
    cubic = np.load(out/'moving_path_source.npz')['reference_cubic_hartree']
    np.savez_compressed(out/'analytic_transport_samples.npz', **arrays, reference_cubic_hartree=cubic, retained_reference_cubic_cm=retained_cubic)
    np.savez_compressed(out/f'analytic_transport_samples_{len(samples)}.npz', **arrays, reference_cubic_hartree=cubic, retained_reference_cubic_cm=retained_cubic)
    # Coordinate construction may use all geometries: no extra electronic
    # observations, including held-out ones, enter these kinematic coefficients.
    theta = arrays['q']; parity = np.array([-1 if int(k) in (14, 20) else 1 for k in b]); scale = np.max(abs(theta), axis=0)
    orders = derivative_orders(4); pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    obs = np.array([arrays['path_offset'], *[arrays['path_first'][:, :, i] for i in range(4)], *[arrays['path_second'][:, :, i, j] for i, j in pairs]])
    powers = [tuple(e) for e in eye]; coefficients = list(arrays['path_first'][0].T)
    for i, j in pairs:
        powers.append(tuple(eye[i]+eye[j])); coefficients.append(arrays['path_second'][0, :, i, j]*(.5 if i == j else 1.))
    residual = [p for p in itertools.product(range(13), repeat=4) if 3 <= sum(p) <= 12]
    path, audit = fit_periodic_vector_field(theta, obs, orders=orders, powers=residual, scales=scale,
        tail_lengths_radian=scale*1.2, anchor_powers=powers, anchor_coefficients=coefficients,
        component_parity=parity, relative_ridge=1e-10, derivative_weights=[.15**sum(o) for o in orders], envelope_power=1)
    path_record = dict(tree=tree.to_dict(), reference_values=q0.tolist(), active_indices=a.tolist(), field=path.to_dict())
    (out/'enriched_moving_path.json').write_text(json.dumps(path_record, indent=2)+'\n')
    report = dict(schema='matrix.benchmark.analytic_transport_replay.v1', analytic_sample_count=len(samples), new_QM=0,
        minimum_transformed_bath_eigenvalue_cm=min(minima), rejected_transformed_bath_nonpositive_count=int(np.sum(np.array(minima) <= 0)),
        retained_bath_minimum_eigenvalue_cm=float(np.linalg.eigvalsh(values['hessian']).min()),
        selected_route='Retain original accepted transverse coordinates; reparameterize only the active angular path', path_fit=audit,
        source='Existing accepted analytic model only; not new independent electronic evidence', final_DeltaVib_ready=False)
    (out/'analytic_transport_report.json').write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(report), flush=True)
    if report['retained_bath_minimum_eigenvalue_cm'] <= 0: raise ValueError('Accepted retained bath is not positive throughout replay')


if __name__ == '__main__': main()
