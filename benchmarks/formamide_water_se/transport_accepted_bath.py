"""Transport the accepted full local model rather than refitting its forces."""
from pathlib import Path
import json, os, sys
import numpy as np
ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'): sys.path.insert(0, str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir(): sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_dvr.internal_tree import InternalTreeChart
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface
from matrix_dvr.field_pullback import pullback_scalar_jet


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'): raise RuntimeError('Remote algebraic field transport only')
    out = ROOT/'global_angular_chart'; src = ROOT/'analytic_4D'; native = np.load(src/'native_source.npz')
    physical = np.load(out/'physical_source.npz'); moving = np.load(out/'moving_path_source.npz')
    tree = InternalTreeChart((0, 2, 1, 3, 4, 5, 7, 8, 6),
        ((), (0,), (0, 2), (0, 1, 2), (2, 0, 1), (2, 0, 1), (1, 0, 2), (7, 1, 0), (7, 8, 1)))
    a = physical['active_indices']; b = physical['bath_indices']; cm = 219474.6313632
    bath = HermiteQuadraticBath.from_dict(json.loads((src/'hermite_bath_model_positions.json').read_text()))
    electronic = DampedPeriodicHermiteSurface.from_dict(json.loads((out/'damped_periodic_case9.json').read_text()))
    field = bath.evaluate(native['q'], second=True)
    change = np.load(src/'bath_source_polynomial.npz')['coordinate_rechart']; rows = []; gradients = []; hessians = []
    for k in range(13):
        natural = tree.coordinate_jet(native['geometry_A'][k])
        D = native['tangent_A_per_q'][k]@change
        DD = np.einsum('aij,ik,jl->akl', native['second_A_per_q2'][k], change, change, optimize=True)
        Jnat = natural['first']@D
        Qnat = np.einsum('iab,aj,bk->ijk', natural['second'], D, D, optimize=True)+np.einsum('ia,ajk->ijk', natural['first'], DD)
        J = np.vstack([Jnat[a], Jnat[b]-moving['exact_path_first'][k]@Jnat[a]])
        Qbath = Qnat[b]-np.einsum('ia,ajk->ijk', moving['exact_path_first'][k], Qnat[a])
        Qbath -= np.einsum('iab,aj,bk->ijk', moving['exact_path_second'][k], Jnat[a], Jnat[a], optimize=True)
        Q = np.concatenate([Qnat[a], Qbath]); inverse = np.linalg.inv(J)
        inverse_second = -np.einsum('ai,ijk,jb,kc->abc', inverse, Q, inverse, inverse, optimize=True)
        original_G = native['gradient_hartree_per_q'][k]@change*cm
        original_H = change.T@native['hessian_hartree_per_q2'][k]@change*cm
        conservation = pullback_scalar_jet(original_G, original_H, inverse, inverse_second)
        conservation_gradient = float(np.max(abs(conservation['gradient']-moving['gradient_hartree'][k]*cm)))
        conservation_hessian = float(np.max(abs(conservation['hessian']-moving['hessian_hartree'][k]*cm)))
        theta = native['theta'][k:k+1]; eye = np.eye(4, dtype=int)
        ge = np.array([electronic.evaluate(theta, e, allow_extrapolation=True)[0] for e in eye])
        he = np.array([[electronic.evaluate(theta, e+f, allow_extrapolation=True)[0] for f in eye] for e in eye])
        ja = native['theta_first'][k]; qa = native['theta_second'][k]
        old_g = np.r_[ja.T@ge, field['force'][k]]
        old_h = np.block([[ja.T@he@ja+np.einsum('i,ijk->jk', ge, qa), field['force_first'][k].T],
                          [field['force_first'][k], field['hessian'][k]]])
        model = pullback_scalar_jet(old_g, old_h, inverse, inverse_second)
        gradients.append(model['gradient']); hessians.append(model['hessian'])
        actual_g = (moving['gradient_hartree'][k, 4:]-moving['gradient_hartree'][0, 4:])*cm
        actual_h = moving['hessian_hartree'][k, 4:, 4:]*cm
        predicted = -np.linalg.solve(model['hessian'][4:, 4:], model['gradient'][4:])
        actual = -np.linalg.solve(actual_h, actual_g)
        dx = physical['tangent_A'][k][:, b]@(predicted-actual)
        rows.append(dict(id=k, heldout=bool(native['validation'][k]), full_gradient_conservation_error_cm=conservation_gradient,
            full_Hessian_conservation_error_cm=conservation_hessian, response_Cartesian_atom_max_A=float(np.linalg.norm(dx.reshape(9, 3), axis=1).max()),
            bath_minimum_eigenvalue_cm=float(np.linalg.eigvalsh(model['hessian'][4:, 4:]).min())))
    report = dict(schema='matrix.benchmark.accepted_bath_pullback.v1', rows=rows, new_QM=0, all_21_components_retained=True,
        origin_native_force_offset_treatment='Accepted old bath subtracts its source-origin transverse force; no mode deletion',
        final_DeltaVib_ready=False, scope='Exact full-jet algebraic source transport; global continuation remains separate')
    np.savez_compressed(out/'accepted_bath_transported_source.npz', gradient_cm=np.array(gradients), hessian_cm=np.array(hessians), q=moving['q'])
    (out/'accepted_bath_transport_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if max(r['full_Hessian_conservation_error_cm'] for r in rows) > 1e-4 or max(r['full_gradient_conservation_error_cm'] for r in rows) > 1e-5:
        raise ValueError('Full field pullback does not conserve source derivatives')


if __name__ == '__main__': main()
