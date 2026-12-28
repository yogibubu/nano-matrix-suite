"""Compare a coupled mean-path embedding with an archived relaxed 1D path.

This audit uses geometries already acquired. It does not turn relaxed-path
energies into fixed-bath observations or change the fitted electronic field.
"""
from pathlib import Path
import json, os, sys
import numpy as np

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0, str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.schur_bath import conditional_quadratic_bath
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets


def rotational_constants(x, mass):
    r = x - np.average(x, axis=0, weights=mass)
    inertia = sum(m * ((a @ a) * np.eye(3) - np.outer(a, a))
                  for m, a in zip(mass, r))
    return 505379.009 / np.linalg.eigvalsh(inertia)


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Remote numerical audit only')
    old = np.load(os.environ['IA_ONE_LAM_ARCHIVE'])
    chart = base.RetainedBathInternalTreeChart.from_dict(json.loads(
        (ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()))
    root = ROOT/'eckart_physical_mean_bath'
    model = base.PeriodicQuadraticBath.from_dict(json.loads(
        (root/'d4_l0.4_r1e-06.json').read_text()))
    order = np.array(json.loads((root/'coordinates.json').read_text())['bath_order'])
    source = np.load(ROOT/'analytic_4D/native_source.npz')
    path = chart.path
    xyz = old['geometry_knots_A']
    natural = np.array([path.tree.values(x) for x in xyz])
    q = natural[:, path.active_indices] - path.reference_values[path.active_indices]
    q = np.arctan2(np.sin(q), np.cos(q))
    v = model.evaluate(q)
    partition = conditional_quadratic_bath(v['hessian'], v['hessian_first'], [15, 16])
    partition['bath_order'] = order
    jets = mean_tree_bath_jets(path, q, v['response'], v['response_first'], partition)
    rows = []
    mass = source['masses_amu']
    for k, (x, new) in enumerate(zip(xyz, jets['geometry_A'])):
        delta = natural[k] - jets['natural_values'][k]
        # Native coordinate types are retained so lengths and angles are never
        # combined into an uninterpretable unweighted coordinate RMS.
        oldabc = rotational_constants(x, mass)
        newabc = rotational_constants(new, mass)
        xx = x - np.average(x, axis=0, weights=mass)
        yy = new - np.average(new, axis=0, weights=mass)
        u, _, vt = np.linalg.svd((yy*mass[:, None]).T @ xx)
        fix = np.diag([1., 1., np.linalg.det(u @ vt)])
        aligned = yy @ u @ fix @ vt
        rows.append(dict(old_water_coordinate_deg=float(np.degrees(old['q_knots_rad'][k])),
            physical_active_angles_deg=np.degrees(q[k]).tolist(),
            old_ABC_MHz=oldabc.tolist(), mean_path_ABC_MHz=newabc.tolist(),
            mean_minus_old_ABC_MHz=(newabc-oldabc).tolist(),
            aligned_atom_displacements_A=np.linalg.norm(aligned-xx, axis=1).tolist(),
            native_old_minus_mean=delta.tolist()))
    report = dict(schema='matrix.benchmark.one_lam_reduction_audit.v1',
        reference='Common full-precision planar source',
        planar_source_max_abs_z_A=float(abs(source['reference_A'][:, 2]).max()),
        active_indices=path.active_indices.tolist(), bath_order=order.tolist(),
        rows=rows, new_QM=0, electronic_model_changed=False)
    out = ROOT/'one_lam_reduction_audit.json'
    base.save(out, report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
