"""Fixed analytic tail comparison on the existing Ia source; no QM callbacks."""
from pathlib import Path
import json, itertools, os, sys
import numpy as np
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'): sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_dvr.periodic_hermite import derivative_orders
from matrix_dvr.damped_periodic import fit_damped_periodic_surface, DampedPeriodicHermiteSurface


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote scientific fit only')
    source = ROOT/'analytic_4D'; out = ROOT/'global_angular_chart'; z = np.load(source/'native_source.npz')
    q = z['theta']; cm = 219474.6313632; E = (z['energy_hartree']-z['energy_hartree'][0])*cm
    G = z['gradient_hartree_per_theta']*cm; H = z['hessian_hartree_per_theta2']*cm
    orders = derivative_orders(4); pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    Y = np.array([E, *G.T, *[H[:, i, j] for i, j in pairs]])
    train = ~z['validation'] & ~z['reference']; held = z['validation']; scale = np.max(abs(q[train]), axis=0)
    quartic = [p for p in itertools.product(range(5), repeat=4) if sum(p) == 4]
    powers = quartic+[tuple(p) for p in 6*np.eye(4, dtype=int)]
    grid = np.array(list(itertools.product(*([np.linspace(-np.pi/2, np.pi/2, 9)]*3+[np.linspace(-np.pi, np.pi, 17)]))))
    cases = [dict(lengths=[h, h, h, w], power=p) for h, w in ((.4, 1.), (.6, 1.2), (.8, 1.5), (1., 2.)) for p in (1, 2)]
    cases += [dict(lengths=[h, h, h, w], power=4) for h, w in ((.6, 1.2), (.8, 1.5), (1., 2.))]
    plan = dict(schema='matrix.benchmark.damped_tail_plan.v1', cases=cases, feature_count=len(powers), training=10,
                heldout=2, new_QM=0, acquisition_unchanged=True, heldout_energy_gate_cm=2.,
                scope='Frozen native bath electronic sheet; physical chart transverse refit still required')
    (out/'damped_periodic_plan.json').write_text(json.dumps(plan, indent=2)+'\n'); rows = []
    for i, case in enumerate(cases):
        model, audit = fit_damped_periodic_surface(q[train], Y[:, train], H[0], powers=powers,
            feature_scales=scale, tail_lengths_radian=case['lengths'], envelope_power=case['power'],
            orders=orders, derivative_weights=[.15**sum(o) for o in orders])
        prediction = np.array([model.evaluate(q, o, allow_extrapolation=True) for o in orders]); error = prediction-Y
        wide = model.evaluate(grid, allow_extrapolation=True); k = int(np.argmin(wide))
        row = dict(case=i, **case, **audit, training_energy_RMS_cm=float(np.sqrt(np.mean(error[0, train]**2))),
            heldout_energy_errors_cm=error[0, held].tolist(), heldout_gradient_RMS_cm_per_rad=float(np.sqrt(np.mean(error[1:5, held]**2))),
            heldout_Hessian_RMS_cm_per_rad2=float(np.sqrt(np.mean(error[5:, held]**2))),
            wide_grid_minimum_cm=float(wide[k]), wide_grid_minimum_degrees=np.degrees(grid[k]).tolist(),
            wide_grid_maximum_cm=float(wide.max()), qualified_source_energy=bool(np.max(abs(error[0, held])) <= 2.))
        (out/f'damped_periodic_case{i}.json').write_text(json.dumps(model.to_dict(), indent=2)+'\n')
        replay = DampedPeriodicHermiteSurface.from_dict(json.loads((out/f'damped_periodic_case{i}.json').read_text()))
        row['serialization_error_cm'] = float(np.max(abs(replay.evaluate(q, allow_extrapolation=True)-prediction[0])))
        rows.append(row); print(json.dumps(row), flush=True)
    (out/'damped_periodic_comparison.json').write_text(json.dumps(dict(candidates=rows, new_QM=0,
        final_DeltaVib_ready=False, transverse_field_refitted=False, automatically_adopted=False), indent=2)+'\n')


if __name__ == '__main__': main()
