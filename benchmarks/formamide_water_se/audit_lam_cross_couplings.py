"""Independent mixed-force and geometric-jet controls on acquired LAM points.

No refitting, electronic acquisition, or modification of source observations.
"""
from pathlib import Path
import itertools, json, os, sys
import numpy as np

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0, str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.periodic_hermite import periodic_surface_from_dict
from matrix_dvr.schur_bath import conditional_quadratic_bath
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets


def main():
    if os.uname().nodename not in ('oracle.sns.it', 'Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote scientific audit only')
    src = Path(os.environ['IA_RELAXED_SOURCE'])
    out = src/'LOCK_LAM_cross_controls'
    out.mkdir(exist_ok=True)
    plan = json.loads((src/'acquisition_plan.json').read_text())
    minimum = periodic_surface_from_dict(json.loads((src/'measured_field_fit/minimum.json').read_text()))
    model = base.PeriodicQuadraticBath.from_dict(json.loads((src/'measured_field_fit/bath.json').read_text()))
    eye = np.eye(4, dtype=int)
    def hessian(points):
        return np.array([[minimum.evaluate(points, a+b, allow_extrapolation=True)
                          for b in eye] for a in eye]).transpose(2, 0, 1)
    rows = []
    mixed = ~np.eye(4, dtype=bool)
    for point in plan['points']:
        z = np.load(src/'transported'/(point['id']+'.npz'))
        q = z['q_radian'][None]
        target = z['minimum_hessian_cm']
        predicted = hessian(q)[0]
        error = predicted-target
        gradient = np.array([minimum.evaluate(q, a, allow_extrapolation=True)[0] for a in eye])
        target_gradient = z['gradient_cm'][:4]+z['hessian_cm'][:4, 4:]@z['quadratic_stationarity_displacement']
        rows.append(dict(id=point['id'], role=point['role'], q_degrees=np.degrees(q[0]),
            gradient_error_cm_per_rad=gradient-target_gradient,
            target_Hessian_cm_per_rad2=target, predicted_Hessian_cm_per_rad2=predicted,
            Hessian_error_cm_per_rad2=error,
            mixed_Hessian_max_error_cm_per_rad2=float(abs(error[mixed]).max()),
            relative_Hessian_error=float(np.linalg.norm(error)/np.linalg.norm(target))))
    reference = np.load(ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz')
    def quartic(step):
        Q = np.zeros((4, 4, 4, 4)); H0 = hessian(np.zeros((1, 4)))[0]
        for i in range(4):
            for j in range(i, 4):
                if i == j:
                    H = hessian(np.array([eye[i]*step, -eye[i]*step]))
                    value = (H[0]+H[1]-2*H0)/step**2
                else:
                    H = hessian(np.array([eye[i]+eye[j], -eye[i]-eye[j],
                                          eye[i]-eye[j], -eye[i]+eye[j]])*step)
                    value = (H[0]+H[1]-H[2]-H[3])/(4*step**2)
                Q[:, :, i, j] = value; Q[:, :, j, i] = value
        return Q
    Q1, Q2 = quartic(.002), quartic(.001)
    extrapolated = (4*Q2-Q1)/3
    powers = list(itertools.combinations_with_replacement(range(4), 4))
    quartics = [dict(indices=list(ids), mixed=len(set(ids)) > 1,
        native_cm=float(reference['minimum_fourth_cm'][ids]),
        extrapolated_cm=float(extrapolated[ids]),
        error_cm=float(extrapolated[ids]-reference['minimum_fourth_cm'][ids])) for ids in powers]
    chart = base.RetainedBathInternalTreeChart.from_dict(json.loads(
        (ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()))
    metadata = json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text())
    def geometry(points, complete):
        v = model.evaluate(points, second=True)
        p = conditional_quadratic_bath(v['hessian'], v['hessian_first'], [15, 16])
        p['bath_order'] = np.array(metadata['bath_order'])
        return mean_tree_bath_jets(chart.path, points, v['response'], v['response_first'], p,
            response_second=v['response_second'] if complete else None)
    probes = np.radians([[0., 0., 0., 0.], [7., -5., 3., 40.]])
    legacy, complete = geometry(probes, False), geometry(probes, True)
    jet_rows = []
    for step in (2e-5, 1e-5):
        derivatives = []
        for axis in range(4):
            plus, minus = geometry(probes+eye[axis]*step, True), geometry(probes-eye[axis]*step, True)
            derivatives.append((plus['first'][:, :, :4]-minus['first'][:, :, :4])/(2*step))
        FD = np.stack(derivatives, axis=-1)
        jet_rows.append(dict(step=step,
            legacy_mixed_second_jet_max_error=float(abs(FD-legacy['second'][:, :, :4, :4]).max()),
            complete_mixed_second_jet_max_error=float(abs(FD-complete['second'][:, :, :4, :4]).max())))
    fit = json.loads((src/'measured_field_fit/fit_audit.json').read_text())['scalar_fit']
    report = dict(host=os.uname().nodename, new_QM=0, acquired_point_controls=rows,
        reference_Hessian_error_cm=float(abs(hessian(np.zeros((1, 4)))[0]-reference['reference_H']).max()),
        reference_quartic_controls=quartics, second_geometry_jet_controls=jet_rows,
        scalar_feature_count=fit['feature_count'], scalar_effective_rank=fit['effective_rank'],
        caveat='A rank deficiency diagnoses data support; ablation of physical couplings is a control, not an adopted potential')
    base.save(out/'cross_coupling_report.json', report)
    print(json.dumps(dict(reference_Hessian_error_cm=report['reference_Hessian_error_cm'],
        held_out=[row for row in rows if row['role']=='held_out'],
        maximum_quartic_error_cm=max(abs(row['error_cm']) for row in quartics),
        second_geometry_jet_controls=jet_rows,
        scalar_feature_count=fit['feature_count'], scalar_effective_rank=fit['effective_rank']),
        default=lambda a:a.tolist(), indent=2), flush=True)


if __name__ == '__main__':
    main()
