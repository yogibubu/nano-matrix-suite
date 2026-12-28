"""Independent curvature audit of acquired, aligned HPC IRC geometries.

No electronic work and no replacement of the production SCT mass. Compare
interpolating curves and smoothing within the IRC corrector displacement.
"""
from pathlib import Path
import argparse
import json
import socket


def run(job):
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Run numerical qualification on Oracle')
    import numpy as np
    from scipy.interpolate import UnivariateSpline
    base = job/'electronic_reference/revDSD_jun_cc_pVTZ/R1_TS_1'
    ref = np.load(base/'native_anharmonic_field/field.npz')
    path = np.load(base/'same_level_IRC_HPC/accepted_finite_prefix.npz')
    bohr = .529177210903
    s = np.r_[path['signed_arc_A_sqrt_amu'], 0.]/bohr
    xyz = np.concatenate([path['xyz_A'], ref['xyz'][None]])
    order = np.argsort(s); s = s[order]
    y = (xyz[order]*np.sqrt(ref['masses'])[None, :, None]/bohr).reshape(len(s), -1)
    selected = json.loads((job/'output/revdsd_CH_path/HPC_core_tail_domain_qualification/geometry_audit.json').read_text())
    nodes = np.asarray(selected['arc_A_sqrt_amu'])/bohr
    rows = []
    for degree in (3, 4, 5):
        for rms_A in (0., .001, .003, .005):
            budget = len(s)*(rms_A/bohr)**2/y.shape[1]
            fits = [UnivariateSpline(s, col, k=degree, s=budget) for col in y.T]
            fitted = np.column_stack([f(s) for f in fits])
            d1 = np.column_stack([f(nodes, 1) for f in fits])
            d2 = np.column_stack([f(nodes, 2) for f in fits])
            speed2 = np.sum(d1*d1, axis=1)
            curvature = (d2-d1*(np.sum(d1*d2, axis=1)/speed2)[:, None])/speed2[:, None]
            error = np.linalg.norm(fitted-y, axis=1)*bohr
            rows.append(dict(degree=degree, rms_budget_A_sqrt_amu=rms_A,
                maximum_geometry_error_A_sqrt_amu=float(max(error)),
                curvature_norm_per_bohr_sqrt_amu=np.linalg.norm(curvature, axis=1).tolist(),
                speed=np.sqrt(speed2).tolist()))
    gradient_checks = []
    for folder in sorted((base/'same_level_IRC_HPC/five_hessians').glob('s*')):
        packet = np.load(folder/'hessian.npz')
        ident = json.loads((folder/'identity.json').read_text())
        arc = ident['actual_arc_A_sqrt_amu']
        i = int(np.argmin(abs(path['signed_arc_A_sqrt_amu']-arc)))
        weights = np.repeat(ref['masses'], 3)
        g = packet['gradient_cartesian'].ravel()/np.sqrt(weights)
        g0 = path['gradients_hartree_per_A'][i].ravel()/np.sqrt(weights)
        j = int(np.argmin(abs(nodes-arc/bohr)))
        curve = np.array([UnivariateSpline(s, col, k=3, s=0)(nodes[j], 1) for col in y.T])
        gradient_checks.append(dict(arc_A_sqrt_amu=arc,
            gradient_fresh_to_IRC_overlap=float(g@g0/np.linalg.norm(g)/np.linalg.norm(g0)),
            fresh_gradient_curve_tangent_overlap=float(abs(g@curve)/np.linalg.norm(g)/np.linalg.norm(curve)),
            fresh_gradient_norm=float(np.linalg.norm(g)),
            IRC_gradient_norm=float(np.linalg.norm(g0))))
    result = dict(arc_A_sqrt_amu=selected['arc_A_sqrt_amu'], gradient_checks=gradient_checks,
        derivative_curvature=selected['curvature'], rows=rows,
        new_electronic_points=0, production_mass_changed=False,
        full_molecular_rates_qualified=False)
    target = job/'output/revdsd_CH_path/HPC_geometric_curvature_audit.json'
    target.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--job', type=Path, required=True)
    run(p.parse_args().job)
