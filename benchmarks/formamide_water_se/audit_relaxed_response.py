"""Finite-derivative and archived-path replay of an analytic response model."""
from pathlib import Path
import os, sys, json
import numpy as np
from scipy.interpolate import CubicSpline
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.schur_bath import conditional_quadratic_bath
from audit_one_lam_reduction import rotational_constants


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Remote scientific audit only')
    root = ROOT/'relaxed_response_refinement'
    model = base.PeriodicQuadraticBath.from_dict(json.loads((root/'response_hermite.json').read_text()))
    chart = base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()))
    order = json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text())['bath_order']
    q = np.radians([[5., -3., 2., 37.], [-9., 4., -2., 61.]])
    exact = model.evaluate(q, second=True)
    errors = []
    for step in (2e-5, 1e-5):
        first=[]; second=[]
        for i in range(4):
            shift = np.eye(4)[i]*step
            plus = model.evaluate(q+shift); minus = model.evaluate(q-shift)
            first.append((plus['response']-minus['response'])/(2*step))
            second.append((plus['response_first']-minus['response_first'])/(2*step))
        errors.append(dict(step=step, first=float(abs(np.stack(first,axis=-1)-exact['response_first']).max()),
            second=float(abs(np.stack(second,axis=-1)-exact['response_second']).max())))
    data = np.load(root/'response_sources.npz'); old = np.load(os.environ['IA_ONE_LAM_ARCHIVE'])
    # Geometry interpolation is a replay target, not an additional QM holdout.
    points = np.linspace(old['q_knots_rad'][0], old['q_knots_rad'][-1], 121)
    oldq = CubicSpline(old['q_knots_rad'],data['old_q'],axis=0)(points)
    oldxyz = CubicSpline(old['q_knots_rad'],old['geometry_knots_A'],axis=0)(points)
    v = model.evaluate(oldq); part = conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16]); part['bath_order']=order
    newxyz = mean_tree_bath_jets(chart.path,oldq,v['response'],v['response_first'],part)['geometry_A']
    mass = np.load(ROOT/'analytic_4D/native_source.npz')['masses_amu']
    error = np.array([rotational_constants(a,mass)-rotational_constants(b,mass) for a,b in zip(newxyz,oldxyz)])
    report = dict(finite_derivative_errors=errors, old_path_replay_degrees=np.degrees(points).tolist(),
        old_path_replay_ABC_errors_MHz=error.tolist(), maximum_ABC_error_MHz=abs(error).max(axis=0).tolist(),
        within_60_maximum_ABC_error_MHz=abs(error[abs(points)<=np.pi/3]).max(axis=0).tolist(),
        reference='Full-precision planar structure', new_QM=0,
        path_replay_is_independent_electronic_validation=False)
    base.save(root/'derivative_and_dense_path_audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if not k.startswith('old_path_replay')}),flush=True)
    if errors[-1]['first']>1e-6 or errors[-1]['second']>1e-4:
        raise ValueError('Analytic response derivative mismatch')


if __name__=='__main__':main()
