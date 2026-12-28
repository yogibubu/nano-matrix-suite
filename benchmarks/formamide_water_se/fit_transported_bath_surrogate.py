"""Approximate the algebraically transported accepted model, never new QM."""
from pathlib import Path
import json, itertools, os, sys
import numpy as np
from scipy.linalg import logm
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'): sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_dvr.periodic_fields import PeriodicQuadraticBath, fit_periodic_vector_field
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote analytic model fit only')
    out = ROOT/'global_angular_chart'; z = np.load(out/'analytic_transport_samples.npz'); q = z['q']
    G = z['retained_gradient_cm']; H = z['retained_hessian_cm']; C = z['retained_reference_cubic_cm']
    Hb = H[:, 4:, 4:]; gb = G[:, 4:]; dg = H[:, 4:, :4]; n = 17; d = 4; eye = np.eye(d, dtype=int)
    train = ~z['validation'] & ~z['reference']; held = z['validation']; scale = np.max(abs(q[train]), axis=0)
    parity = np.load(ROOT/'analytic_4D'/'bath_source_polynomial.npz')['bath_parity']; tri = np.tril_indices(n)
    L = np.linalg.cholesky(Hb[0])
    def whiten(matrix): return np.linalg.solve(L, np.linalg.solve(L, matrix).T).T
    logs = np.array([logm(whiten(h)) for h in Hb])
    if np.max(abs(np.imag(logs))) > 1e-9: raise ValueError('Positive source log required')
    logs = np.real(logs)[:, tri[0], tri[1]]; log_anchor = np.array([whiten(C[4:, 4:, k])[tri] for k in range(d)])
    anchor_powers = [tuple(e) for e in eye]; anchor_coefficients = list(dg[0].T)
    for i in range(d):
        for j in range(i, d):
            anchor_powers.append(tuple(eye[i]+eye[j])); anchor_coefficients.append(C[4:, i, j]*(.5 if i == j else 1.))
    hp = [p for p in itertools.product(range(7), repeat=d) if 2 <= sum(p) <= 6]
    gp = [p for p in itertools.product(range(13), repeat=d) if 3 <= sum(p) <= 12]
    cases = [dict(length=ell, force_ridge=r, hessian_ridge=1e-8) for ell in (1., 1.5) for r in (1e-10, 1e-8)]
    (out/'transported_surrogate_plan.json').write_text(json.dumps(dict(schema='matrix.benchmark.transported_surrogate_plan.v1',
        cases=cases, source='Analytic replay points, not QM', analytic_count=len(q), new_QM=0,
        target_extra_response_error_A=.001, target_extra_lowering_error_cm=.1), indent=2)+'\n')
    actual = -np.linalg.solve(Hb, gb[..., None])[..., 0]; lower = .5*np.einsum('pi,pi->p', gb, actual); rows = []
    potential = DampedPeriodicHermiteSurface.from_dict(json.loads((out/'damped_periodic_case9.json').read_text()))
    grid = np.array(list(itertools.product(*([np.linspace(-np.pi/2, np.pi/2, 7)]*3+[np.linspace(-np.pi, np.pi, 13)]))))
    for index, case in enumerate(cases):
        lengths = scale*case['length']
        hfield, haudit = fit_periodic_vector_field(q[train], logs[train][None], orders=[(0,)*d], powers=hp, scales=lengths,
            tail_lengths_radian=lengths, anchor_powers=eye, anchor_coefficients=log_anchor,
            component_parity=parity[tri[0]]*parity[tri[1]], relative_ridge=case['hessian_ridge'], derivative_weights=[1.], envelope_power=1)
        observations = np.stack([gb, *[dg[:, :, k] for k in range(d)]])
        gfield, gaudit = fit_periodic_vector_field(q[train], observations[:, train], orders=[(0,)*d, *eye], powers=gp, scales=lengths,
            tail_lengths_radian=lengths, anchor_powers=anchor_powers, anchor_coefficients=anchor_coefficients,
            component_parity=parity, relative_ridge=case['force_ridge'], derivative_weights=[1., *(.2*scale)], envelope_power=1)
        bath = PeriodicQuadraticBath(L, gfield, hfield); values = bath.evaluate(q)
        dx = np.einsum('pab,pb->pa', z['retained_bath_tangents_A'], values['response']-actual).reshape(len(q), 9, 3)
        response_error = float(np.linalg.norm(dx[held], axis=-1).max()); lowering_error = float(np.max(abs(values['energy_lowering'][held]-lower[held])))
        report = dict(case=index, **case, force_audit=gaudit, hessian_audit=haudit,
            analytic_holdout_extra_response_Cartesian_max_A=response_error, analytic_holdout_extra_lowering_max_cm=lowering_error,
            analytic_holdout_extra_lowering_errors_cm=(values['energy_lowering']-lower)[held].tolist(),
            bath_coordinates='Original accepted 17-coordinate transverse basis retained',
            local_analytic_replay_qualified=bool(response_error <= .001 and lowering_error <= .1), new_QM=0, final_DeltaVib_ready=False)
        try:
            wide = bath.evaluate(grid, derivatives=False); energy = potential.evaluate(grid, allow_extrapolation=True)+wide['energy_lowering']; k = int(np.argmin(energy))
            report.update(wide_numerically_regular=True, wide_relaxed_minimum_cm=float(energy[k]), wide_relaxed_minimum_degrees=np.degrees(grid[k]).tolist(),
                wide_minimum_bath_eigenvalue_cm=float(np.linalg.eigvalsh(wide['hessian']).min()))
        except ValueError as error: report.update(wide_numerically_regular=False, wide_rejection=str(error))
        (out/f'transported_surrogate_case{index}.json').write_text(json.dumps(bath.to_dict(), indent=2)+'\n')
        rows.append(report); (out/'transported_surrogate_comparison.json').write_text(json.dumps(dict(candidates=rows,
            source='Algebraic accepted-model replay; chemical uncertainty unchanged', new_QM=0, final_DeltaVib_ready=False), indent=2)+'\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
