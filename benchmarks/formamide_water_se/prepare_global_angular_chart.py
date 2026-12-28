"""Physical wide-angle chart and full E/G/H transport on the frozen Ia source."""
from pathlib import Path
import json, os, sys, itertools
import numpy as np

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
runtime = Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):
    sys.path.insert(0, str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():
        sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT/'runtime_periodic'))
from matrix_dvr.internal_tree import InternalTreeChart
from matrix_dvr.full_metric import cartesian_internal_rotation_metric
from matrix_dvr.periodic_hermite import PeriodicHermiteSurface
from matrix_dvr.rigid_covariance import restore_rigid_cartesian_covariance
from matrix_gaussian import read_gaussian_fchk, lower_to_symmetric
from matrix_smith import read_gic_definition_from_xyzin, build_eckart_constrained_gic_chart


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Remote scientific calculation only')
    source = ROOT/'analytic_4D'; out = ROOT/'global_angular_chart'; out.mkdir(exist_ok=True)
    chart = InternalTreeChart((0, 2, 1, 3, 4, 5, 7, 8, 6),
        ((), (0,), (0, 2), (0, 1, 2), (2, 0, 1), (2, 0, 1), (1, 0, 2), (7, 1, 0), (7, 8, 1)))
    active = np.array([8, 11, 5, 17]); bath = np.array([i for i in range(21) if i not in active])
    cfg = np.load(ROOT/'chart.npz'); ref = cfg['reference_A']; mass = cfg['masses_amu']
    q0 = chart.values(ref); x0 = chart.geometry(q0)
    frozen = build_eckart_constrained_gic_chart(read_gic_definition_from_xyzin(ROOT/'smith.xyzin'), ref, mass)
    old_source = np.load(source/'native_source.npz')
    plan = json.loads((ROOT/'acquisition_plan.json').read_text()); fchk = read_gaussian_fchk(ROOT/'reference.fchk')
    rot = cfg['rotation_source_to_canonical']; T = np.kron(np.eye(9), rot.T)
    origin = dict(geometry_A=ref, energy_hartree=fchk.total_energy_hartree,
        gradient_hartree_per_bohr=T@fchk.cartesian_gradient_hartree_per_bohr.reshape(-1),
        hessian_hartree_per_bohr2=T@lower_to_symmetric(fchk.cartesian_hessian_lower)@T.T,
        dipole_au=np.asarray(fchk.dipole_moment_au)@rot,
        dipole_jacobian_au_per_bohr=rot.T@np.asarray(fchk.dipole_derivatives_au_per_bohr).reshape(27, 3).T@T.T)
    items = [('origin', 'reference', origin)] + [(p['id'], p['role'], np.load(ROOT/'points'/p['id']/'source_payload.npz')) for p in plan['points']]
    fields = {}; rows = []
    for source_index, (name, role, data) in enumerate(items):
        original = np.array(data['geometry_A']); q = chart.values(original); x = chart.geometry(q)
        centered = original-original.mean(axis=0); other = x-x.mean(axis=0)
        U, _, Vt = np.linalg.svd(centered.T@other); correction = np.eye(3); correction[-1, -1] = np.linalg.det(U@Vt)
        R = U@correction@Vt; transform = np.kron(np.eye(9), R.T)
        error = float(np.max(abs(centered@R-other)))
        if error > 1e-8:
            raise ValueError('Physical chart changed source geometry: '+name)
        jets = chart.cartesian_jet(x); D = jets['tangent']; DD = jets['second']
        original_g = np.array(data['gradient_hartree_per_bohr']).reshape(-1)/.529177210903
        original_H = np.array(data['hessian_hartree_per_bohr2'])/.529177210903**2
        corrected = restore_rigid_cartesian_covariance(original, original_g, original_H, frozen.rigid_constraint_rows)
        old_D = old_source['tangent_A_per_q'][source_index]; old_DD = old_source['second_A_per_q2'][source_index]
        source_g_change = float(np.max(abs(old_D.T@(corrected['gradient']-original_g))))
        source_H_change = float(np.max(abs(old_D.T@(corrected['hessian']-original_H)@old_D+np.einsum('a,aij->ij', corrected['gradient']-original_g, old_DD))))
        if source_g_change > 1e-10 or source_H_change > 1e-10: raise ValueError('Rigid covariance correction changed frozen-chart source')
        g = transform@corrected['gradient']; H = transform@corrected['hessian']@transform.T
        natural_g = D.T@g; natural_H = D.T@H@D + np.einsum('a,aij->ij', g, DD)
        disp = q-q0
        for k, p in enumerate(chart.primitives):
            if p.kind == 'dihedral': disp[k] = np.arctan2(np.sin(disp[k]), np.cos(disp[k]))
        record = dict(coordinates=q, displacement=disp, geometry_A=x, energy_hartree=np.array(data['energy_hartree']),
            gradient_hartree=natural_g, hessian_hartree=natural_H,
            tangent_A=D, second_A=DD,
            dipole_au=np.array(data['dipole_au'])@R,
            dipole_jacobian_au=R.T@np.array(data['dipole_jacobian_au_per_bohr'])@transform.T@D/.529177210903,
            validation=np.array(role=='held_out'), reference=np.array(role=='reference'))
        for key, value in record.items(): fields.setdefault(key, []).append(value)
        rows.append(dict(id=name, role=role, rigid_geometry_error_A=error, wilson_condition=jets['wilson_condition'],
            rigid_jet_correction={k:v for k,v in corrected.items() if k not in ('gradient', 'hessian')},
            frozen_chart_gradient_change_hartree=source_g_change, frozen_chart_Hessian_change_hartree=source_H_change))
    # Exact-geometry coverage only. Electronic extrapolation remains diagnostic.
    angles = [np.linspace(-np.pi/2, np.pi/2, 9)]*3 + [np.linspace(-np.pi, np.pi, 17)]
    theta = np.array(list(itertools.product(*angles))); periodic_error = 0.; bad = 0; min_nonbond = np.inf
    minimum_pair = None; bonded = {(0, 1), (0, 2), (0, 3), (2, 4), (2, 5), (6, 7), (7, 8)}
    for offset in theta:
        q = q0.copy(); q[active] += offset; x = chart.geometry(q)
        for i in range(9):
            for j in range(i):
                if (j, i) not in bonded:
                    distance = float(np.linalg.norm(x[i]-x[j]))
                    if distance < min_nonbond: min_nonbond = distance; minimum_pair = [j, i]
        if not np.all(np.isfinite(x)): bad += 1
    for k in active:
        q = q0.copy(); q[k] += 2*np.pi
        periodic_error = max(periodic_error, float(np.max(abs(chart.geometry(q)-x0))))
    # Independent Cartesian-jet differences at three wide-angle points.
    audits = []
    for offset in (np.zeros(4), np.radians([45., -50., 40., 100.]), np.radians([-60., 55., -50., -140.])):
        q = q0.copy(); q[active] += offset; x = chart.geometry(q); jet = chart.cartesian_jet(x)
        metric = cartesian_internal_rotation_metric(x, mass, jet['tangent'].reshape(9, 3, 21), jet['second'].reshape(9, 3, 21, 21))
        for step in (2e-4, 1e-4):
            first_error = 0.; second_error = 0.
            for k in range(21):
                unit = np.eye(21)[k]*step
                plus = chart.geometry(q+unit); minus = chart.geometry(q-unit)
                first_error = max(first_error, float(np.max(abs((plus-minus).reshape(-1)/(2*step)-jet['tangent'][:, k]))))
                second_error = max(second_error, float(np.max(abs((plus-2*x+minus).reshape(-1)/step**2-jet['second'][:, k, k]))))
            audits.append(dict(active_degrees=np.degrees(offset).tolist(), step=step, first_error=first_error,
                               second_diagonal_error=second_error, minimum_metric_eigenvalue=float(np.linalg.eigvalsh(metric['covariant_metric']).min())))
    potential = PeriodicHermiteSurface.from_dict(json.loads((source/'periodic_potential.json').read_text()))
    energy = potential.evaluate(theta, allow_extrapolation=True)
    index = int(np.argmin(energy))
    report = dict(schema='matrix.benchmark.global_angular_chart.v1', chart=chart.to_dict(), source_rows=rows,
        active_indices=active.tolist(), bath_indices=bath.tolist(), new_QM=0, source_count=len(items),
        coverage_points=len(theta), active_domains_degrees=[[-90, 90]]*3+[[-180, 180]], invalid_geometries=bad,
        periodicity_error_A=periodic_error, minimum_nonbond_distance_A=float(min_nonbond), minimum_nonbond_pair_zero_based=minimum_pair,
        derivative_audits=audits, electronic_extrapolation_minimum_cm=float(energy[index]),
        electronic_extrapolation_minimum_degrees=np.degrees(theta[index]).tolist(),
        electronic_extrapolation_maximum_cm=float(energy.max()),
        qualification='Geometry/source transport only; collisions and outside-source electronic/bath behavior require physical treatment before DVR',
        transverse_field_refitted=False, final_DeltaVib_ready=False)
    parent = np.load(ROOT/'parent_cartesian_field.npz')
    original = parent['coordinates_angstrom']; aa = original-np.average(original, axis=0, weights=mass)
    bb = x0-np.average(x0, axis=0, weights=mass)
    u, _, vt = np.linalg.svd((aa*mass[:, None]).T@bb); rot = u@np.diag([1., 1., np.linalg.det(u@vt)])@vt
    if np.max(abs(aa@rot-bb)) > 1e-8: raise ValueError('Parent field reference differs')
    D = fields['tangent_A'][0]; DD = fields['second_A'][0]
    Ds = np.einsum('iam,ba->ibm', D.reshape(9, 3, 21), rot).reshape(27, 21)/.529177210903
    DDs = np.einsum('iamn,ba->ibmn', DD.reshape(9, 3, 21, 21), rot).reshape(27, 21, 21)/.529177210903
    cubic = np.einsum('abc,ai,bj,ck->ijk', parent['F3'], Ds, Ds, Ds, optimize=True)
    term = np.einsum('ab,aij,bk->ijk', parent['F2'], DDs, Ds, optimize=True)
    cubic += term+term.transpose(0, 2, 1)+term.transpose(2, 0, 1)
    report['reference_cubic_transport'] = 'Complete parent Cartesian cubic plus three Hessian/second-chart-jet contractions at the stationary-reference convention; no mode deletion'
    report['source_origin_gradient_max_cm_per_internal'] = float(np.max(abs(fields['gradient_hartree'][0]))*219474.6313632)
    np.savez_compressed(out/'physical_source.npz', **{k:np.array(v) for k,v in fields.items()},
        reference_coordinates=q0, masses_amu=mass, active_indices=active, bath_indices=bath, reference_cubic_hartree=cubic)
    (out/'chart_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if bad or periodic_error > 1e-10 or max(r['first_error'] for r in audits) > 1e-6 or max(r['second_diagonal_error'] for r in audits) > 1e-5:
        raise ValueError('Physical angular chart audit failed')


if __name__ == '__main__':
    main()
