"""Use archived stationary-path geometries to anchor a periodic bath response.

All interpolation derivatives are model assumptions, never new electronic
observations. Original training-source jets are retained. Reflection supplies
the opposite branch. Electronic holdouts remain excluded from construction.
"""
from pathlib import Path
import json, os, sys
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0, str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.response_bath import PeriodicResponseQuadraticBath, AdditivePeriodicResponseField
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.schur_bath import conditional_quadratic_bath
from audit_one_lam_reduction import rotational_constants


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Remote scientific fit only')
    root = ROOT/'eckart_physical_mean_bath'
    out = ROOT/'relaxed_response_refinement'; out.mkdir(exist_ok=True)
    chart = base.RetainedBathInternalTreeChart.from_dict(json.loads(
        (ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()))
    path = chart.path
    original = base.PeriodicQuadraticBath.from_dict(json.loads((root/'d4_l0.4_r1e-06.json').read_text()))
    meta = json.loads((root/'coordinates.json').read_text()); order = np.array(meta['bath_order'])
    parity = np.array(meta['bath_parity'])
    source = np.load(ROOT/'global_angular_chart/moving_path_source.npz')
    old = np.load(os.environ['IA_ONE_LAM_ARCHIVE'])
    natural = np.array([path.tree.values(x) for x in old['geometry_knots_A']])
    delta = natural-path.reference_values
    for i, primitive in enumerate(path.tree.primitives):
        if primitive.kind == 'dihedral':
            delta[:, i] = np.arctan2(np.sin(delta[:, i]),np.cos(delta[:, i]))
    oq = delta[:,path.active_indices]
    permutation = np.array([np.flatnonzero(path.bath_indices == k)[0] for k in order])
    target = delta[:,order]-path.path_field.evaluate(oq)[:,permutation]
    target[np.argmin(np.linalg.norm(oq,axis=1))] = 0.
    ids = 4+permutation
    H = source['hessian_hartree'][:,ids[:,None],ids[None,:]]
    g = source['gradient_hartree'][:,ids].copy(); g -= g[0]
    source_target = -np.linalg.solve(H,g[...,None])[...,0]
    np.savez_compressed(out/'response_sources.npz',old_q=oq,old_target=target,source_target=source_target)
    train = ~source['validation']
    q = source['q'][train]; ref = original.evaluate(q, second=True)
    values = list(np.zeros_like(ref['response']))
    first = list(np.zeros_like(ref['response_first']))
    second = list(np.zeros_like(ref['response_second']))
    nodes = list(q)
    # Odd reflection changes the sign of each differentiation with respect to
    # one of the four odd active angles.
    for k in range(1, len(q)):
        nodes.append(-q[k]); values.append(np.zeros_like(ref['response'][k]))
        first.append(np.zeros_like(ref['response_first'][k]))
        second.append(np.zeros_like(ref['response_second'][k]))
    ids = np.argsort(oq[:, 3]); w = oq[ids, 3]
    oldref = original.evaluate(oq, second=True)
    residual = target - oldref['response']
    curve = CubicSpline(w, residual[ids], axis=0)
    angle_curve = CubicSpline(w, oq[ids, :3], axis=0)
    for k in range(len(oq)):
        if np.linalg.norm(oq[k]) < 1e-8:
            continue
        d1 = np.zeros_like(oldref['response_first'][k])
        d2 = np.zeros_like(oldref['response_second'][k])
        velocity = angle_curve(oq[k, 3], 1)
        acceleration = angle_curve(oq[k, 3], 2)
        d1[:, 3] = curve(oq[k, 3], 1) - d1[:, :3]@velocity
        d2[:, 3, 3] = (curve(oq[k, 3], 2) - d1[:, :3]@acceleration
            - 2*d2[:, 3, :3]@velocity
            - np.einsum('aij,i,j->a', d2[:, :3, :3], velocity, velocity))
        nodes.append(oq[k]); values.append(residual[k]); first.append(d1); second.append(d2)
    intrinsic_length = float(os.environ.get('IA_RESPONSE_INTRINSIC_LENGTH', '.15'))
    field = PeriodicShepardHermiteField(np.array(nodes), np.array(values),
        np.array(first), np.array(second), np.array([intrinsic_length]*3 + [.7]), 3)
    model = PeriodicResponseQuadraticBath(original.reference_cholesky,
        AdditivePeriodicResponseField((original.response_field, field)), original.matrix_log)
    (out/'response_hermite.json').write_text(json.dumps(model.to_dict(), indent=2)+'\n')
    # Exercise the public reader, rather than only the live in-memory object.
    model = base.PeriodicQuadraticBath.from_dict(json.loads((out/'response_hermite.json').read_text()))
    pred = model.evaluate(oq)
    part = conditional_quadratic_bath(pred['hessian'], pred['hessian_first'], [15,16]); part['bath_order'] = order
    xx = mean_tree_bath_jets(path, oq, pred['response'], pred['response_first'], part)['geometry_A']
    error = np.array([rotational_constants(a, source['masses_amu']) - rotational_constants(b, source['masses_amu'])
                      for a,b in zip(xx, old['geometry_knots_A'])])
    held = source['validation']; hv = model.evaluate(source['q'][held], derivatives=False)['response']
    original_held = original.evaluate(source['q'][held], derivatives=False)['response']
    q0 = np.zeros((1,4)); v0 = model.evaluate(q0, second=True); o0 = original.evaluate(q0, second=True)
    reflection = model.evaluate(-source['q'], derivatives=False)['response'] - model.evaluate(source['q'], derivatives=False)['response']*parity
    report = dict(old_ABC_errors_MHz=error.tolist(),
        held_change_from_original_native=(hv-original_held).tolist(),
        held_error_vs_quadratic_source_native=(hv-source_target[held]).tolist(),
        origin_first_error=float(abs(v0['response_first']-o0['response_first']).max()),
        origin_second_error=float(abs(v0['response_second']-o0['response_second']).max()),
        reflection_max_error=float(abs(reflection).max()),
        transverse_derivative_source='Original model; along archived path, derivatives of geometry interpolation',
        new_QM=0, electronic_holdouts_used=False, final_DeltaVib_ready=False)
    base.save(out/'hermite_audit.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
