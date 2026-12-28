"""Scientific Cartesian/energy derivative audit of the wide angular atlas."""
from pathlib import Path
import json, os, sys
import numpy as np
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'): sys.path.insert(0, str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir(): sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_dvr.internal_tree import InternalTreeChart, MovingInternalTreeChart
from matrix_dvr.periodic_fields import PeriodicVectorField
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface
from matrix_dvr.full_metric import cartesian_internal_rotation_metric


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote scientific derivative audit only')
    out = ROOT/'global_angular_chart'; record = json.loads((out/'moving_path.json').read_text())
    tree = InternalTreeChart(tuple(record['tree']['order']), tuple(tuple(r) for r in record['tree']['references']))
    field = PeriodicVectorField.from_dict(record['field']); chart = MovingInternalTreeChart(tree, np.array(record['reference_values']), np.array(record['active_indices']), field)
    potential = DampedPeriodicHermiteSurface.from_dict(json.loads((out/'damped_periodic_case9.json').read_text()))
    mass = np.load(out/'physical_source.npz')['masses_amu']; rows = []
    for point in (np.zeros(4), np.radians([45., -50., 40., 100.]), np.radians([-60., 55., -50., -140.])):
        jet = chart.cartesian_jet(point); D = jet['tangent']; DD = jet['second']; x = jet['geometry_A']
        metric = cartesian_internal_rotation_metric(x, mass, D.reshape(9, 3, 21), DD.reshape(9, 3, 21, 21))
        def geometry(q): return chart.geometry(q[:4], q[4:])
        base = np.r_[point, np.zeros(17)]; eye = np.eye(21); angular_eye = np.eye(4, dtype=int)
        for step in (2e-4, 1e-4):
            first_error = second_error = energy_first = energy_second = 0.
            for k in (0, 1, 2, 3, 4, 19, 20):
                plus = geometry(base+eye[k]*step); minus = geometry(base-eye[k]*step)
                first_error = max(first_error, float(np.max(abs((plus-minus).reshape(-1)/(2*step)-D[:, k]))))
                second_error = max(second_error, float(np.max(abs((plus-2*x+minus).reshape(-1)/step**2-DD[:, k, k]))))
                if k < 4:
                    plus_e = potential.evaluate((point+angular_eye[k]*step)[None], allow_extrapolation=True)[0]
                    minus_e = potential.evaluate((point-angular_eye[k]*step)[None], allow_extrapolation=True)[0]
                    analytic = potential.evaluate(point[None], angular_eye[k], allow_extrapolation=True)[0]
                    energy_first = max(energy_first, float(abs((plus_e-minus_e)/(2*step)-analytic)/max(1., abs(analytic))))
                    plus_g = np.array([potential.evaluate((point+angular_eye[k]*step)[None], e, allow_extrapolation=True)[0] for e in angular_eye])
                    minus_g = np.array([potential.evaluate((point-angular_eye[k]*step)[None], e, allow_extrapolation=True)[0] for e in angular_eye])
                    analytic2 = np.array([potential.evaluate(point[None], e+angular_eye[k], allow_extrapolation=True)[0] for e in angular_eye])
                    energy_second = max(energy_second, float(np.max(abs((plus_g-minus_g)/(2*step)-analytic2))/max(1., float(np.max(abs(analytic2))))))
            rows.append(dict(active_degrees=np.degrees(point).tolist(), step=step, Cartesian_first_max_error=first_error,
                Cartesian_second_diagonal_max_error=second_error, energy_first_relative_error=energy_first,
                energy_second_relative_error=energy_second, minimum_metric_eigenvalue=float(np.linalg.eigvalsh(metric['covariant_metric']).min())))
    fine = [r for r in rows if r['step'] == 1e-4]
    report = dict(schema='matrix.benchmark.wide_chart_derivative_audit.v1', rows=rows, new_QM=0,
        qualified_kinematics=bool(max(r['Cartesian_first_max_error'] for r in fine)<1e-5 and max(r['Cartesian_second_diagonal_max_error'] for r in fine)<1e-5
            and max(r['energy_first_relative_error'] for r in fine)<1e-5 and max(r['energy_second_relative_error'] for r in fine)<1e-5),
        physical_transverse_continuation_qualified=False, final_DeltaVib_ready=False)
    (out/'global_chart_derivative_audit.json').write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(report, indent=2), flush=True)
    if not report['qualified_kinematics']: raise ValueError('Global angular derivative audit failed')


if __name__ == '__main__': main()
