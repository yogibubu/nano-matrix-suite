"""Frozen four-Hessian refinement of the collinear H3 ZAFF pilot.

Reconstruct the actual archived native fields, use energies/gradients for
the IRC fit, and reserve four intermediate full Hessians for the correction.
The symmetric surface needs only two unique Hessian geometries. All existing
off-path controls remain held out. No rate or APOC/CM5 certification claim.
"""
from dataclasses import fields, MISSING
from types import SimpleNamespace
import json, hashlib
from functools import lru_cache
import numpy as np
from scipy.interpolate import make_interp_spline, CubicSpline

from qualify_irc_zaff_composition import (ROOT, OUT as BASE, CM, ANG, PRIMITIVES,
    xyz, coordinate, ZeroNonbonded)
from bkmp3_collinear import BKMP3, SOURCE_SHA256, MASS_H, metric
from matrix_chem.primitive_coordinates import primitive_b_matrix, eval_primitives
from matrix_chem.primitive_force_field import PrimitiveMMForceField, PrimitiveFunctionalParameter
from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative
from matrix_architect import (NativePicField, IRCZAFFWeights, IRCZAFFBlend,
    IRCChartJet, ProtectedIRCCurve, ProtectedIRCCoefficientFunction, IRCTransverseRefinedZAFF, ReactionCoordinateJet,
    fit_irc_coefficient_curve)
from matrix_architect.asymptotic_pic import AsymptoticPicFactor, AsymptoticPicCorrection

OUT = ROOT/'docs/reports/irc_zaff_hessian_refinement_20261025'
PROTECTED = [0, 12, 24]
HESSIAN_IDS = [3, 6, 18, 21]
D = np.zeros((9, 2)); D[0, 0] = -1.; D[6, 1] = 1.


def load_fields(record, reference):
    result = []
    for item, row in zip(record['local_fields'], PROTECTED):
        q = np.asarray(item['reference_bonds_bohr'])*ANG
        defaults = {f.name: 0 for f in fields(PrimitiveMMForceField)
                    if f.default is MISSING and f.default_factory is MISSING}
        functions = tuple(PrimitiveFunctionalParameter(str(i), (i,), 'bond',
            'inverse_distance_quartic_switched', q[i], 0., 0., tuple(p.items()),
            'frozen_native_pilot', None) for i, p in enumerate(item['native_radial_parameters']))
        defaults.update(equilibrium_values=q, primitive_hessian=np.eye(2),
            diagonal_force_constants=np.ones(2), typed_force_constants=np.ones(2),
            typed_equilibrium_values=q, atomic_types=(), primitive_types=(),
            primitive_type_ids=('0', '1'), sparse_typed_hessian=np.eye(2),
            retained_couplings=(), coupling_alerts=(), torsion_fourier_parameters=(),
            functional_parameters=functions, coupling_reference_values=q)
        ff = PrimitiveMMForceField(**defaults)
        corrections = tuple(AsymptoticPicCorrection(float(c), tuple(
            AsymptoticPicFactor(i, 'inverse_distance', power) for i, power in enumerate(powers)))
            for c, powers in zip(item['native_cross_coefficients'], item['native_cross_powers']))
        offset = reference[row]-sum(p['C0'] for p in item['native_radial_parameters'])
        result.append(NativePicField(PRIMITIVES, ff, ZeroNonbonded(), corrections=corrections,
            energy_offset_hartree=offset, metadata=dict(atoms=['H']*3, model_level='ZAFF4_FUNCTIONAL_PILOT')))
    return result


class NativeReactionChart:
    def __init__(self, path_q):
        d = path_q[:, 1]-path_q[:, 0]; order = np.argsort(d)
        self.r0 = np.mean(path_q[np.argmin(abs(d))])
        u = np.sum(self.r0**2*(1/self.r0-1/path_q), axis=1)
        self.center = make_interp_spline(d[order], u[order], k=5)

    def bond_jet(self, q):
        s = q[1]-q[0]; tangent = np.array([-1., 1.])
        u = np.sum(self.r0**2*(1/self.r0-1/q))
        jac = np.array([tangent, self.r0**2/q**2-self.center(s, 1)*tangent])
        h = np.zeros((2, 2, 2))
        h[1] = np.diag(-2*self.r0**2/q**3)-self.center(s, 2)*np.outer(tangent, tangent)
        return np.array([s, u-self.center(s)]), jac, h

    def __call__(self, x):
        q = eval_primitives(PRIMITIVES, x)/ANG
        values, j, h = self.bond_jet(q)
        b = primitive_b_matrix(PRIMITIVES, x)
        primitive_h = np.zeros((2, 9, 9))
        for k, p in enumerate(PRIMITIVES):
            item = SimpleNamespace(function='R', atoms=tuple(a+1 for a in p.atoms))
            for i, l, v in analytic_basic_primitive_second_derivative(item, x).entries:
                primitive_h[k, i, l] += v*ANG
        return IRCChartJet(values, j@b, np.einsum('ai,kab,bj->kij', b, h, b)
                           +np.einsum('ki,ijl->kjl', j, primitive_h))


class NativeBondSupport:
    def __init__(self, reference, widths):
        self.reference, self.widths = np.asarray(reference), np.asarray(widths)

    def bond_jet(self, q):
        delta = (q-self.reference)/self.widths
        w = float(np.exp(-np.sum(delta**4)))
        lg = -4*delta**3/self.widths
        lh = np.diag(-12*delta**2/self.widths**2)
        return w, w*lg, w*(lh+np.outer(lg, lg))

    def __call__(self, x):
        q = eval_primitives(PRIMITIVES, x)/ANG
        w, g, h = self.bond_jet(q); b = primitive_b_matrix(PRIMITIVES, x)
        hx = b.T@h@b
        for k, p in enumerate(PRIMITIVES):
            item = SimpleNamespace(function='R', atoms=tuple(a+1 for a in p.atoms))
            for i, l, v in analytic_basic_primitive_second_derivative(item, x).entries:
                hx[i, l] += g[k]*v*ANG
        return ReactionCoordinateJet(w, b.T@g, hx)


def chart_observation(g, h, jac, coordinate_hessians):
    inv = np.linalg.inv(jac); chart_g = inv.T@g
    chart_h = None if h is None else inv.T@(h-np.einsum('i,ijk->jk', chart_g, coordinate_hessians))@inv
    return chart_g, chart_h


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    archived = json.loads((BASE/'qualification.json').read_text())
    with np.load(BASE/'controls.npz') as data:
        nodes, check, off = (data[k].copy() for k in
                            ['training_bonds_bohr', 'heldout_bonds_bohr', 'heldout_off_path_bonds_bohr'])
        reference = data['training_reference_energy_Eh'].copy()
    path_file = ROOT/'docs/reports/bkmp3_tunneling_20261024/path_fields.npz'
    with np.load(path_file) as data:
        path_q = data['HHH_coords_bohr'].copy()
    plan = dict(schema='matrix.architect.irc_hessian_refinement_plan.v1', PES_sha256=SOURCE_SHA256,
        Hessian_indices=HESSIAN_IDS, Hessian_bonds_bohr=nodes[HESSIAN_IDS].tolist(),
        full_Hessian_geometries=4, symmetry_independent_Hessian_geometries=2,
        Hessian_steps_bohr=[1e-4, 2e-4], Hessian_source='analytic PES gradient differences; not electronic jobs',
        gradients_at_existing_IRC_knots=25, validation_IRC_points=24, validation_off_path_points=48,
        path_second_derivatives='estimated from existing path gradients, not full Hessians at 25 knots',
        protected_indices=PROTECTED, transverse_native_radius_bohr=1.,
        Hessian_geometry_selection='two prescribed original nodes per branch, arc magnitudes 0.5 and 1.4',
        development_controls_excluded_from_fit=True, extra_points_if_failed=False,
        energy_gate_cm=10., baseline_archive_sha256=hashlib.sha256((BASE/'qualification.json').read_bytes()).hexdigest())
    (OUT/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    pes = BKMP3(); parents = load_fields(archived, reference)
    s = nodes[:, 1]-nodes[:, 0]
    order = np.argsort(path_q[:, 1]-path_q[:, 0])
    trace = make_interp_spline((path_q[:, 1]-path_q[:, 0])[order], path_q[order], k=5)
    chart = NativeReactionChart(path_q)
    alpha = archived['local_fields'][1]['native_radial_parameters'][0]['ALPHA']*ANG
    support = NativeBondSupport(nodes[12], np.max(abs(nodes-nodes[12]), axis=0)+1/alpha)
    plan['native_bond_support_widths_bohr'] = support.widths.tolist()
    (OUT/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    gradients = np.array([pes.jet1(q)[1] for q in nodes])
    e, e1, e2, t1 = [], [], [], []
    for value, q, g in zip(s, nodes, gradients):
        q1, q2 = trace(value, 1), trace(value, 2)
        jets = [f(xyz(q)) for f in parents]
        e.append([p.energy_hartree for p in jets])
        e1.append([p.gradient_hartree_per_bohr@D@q1 for p in jets])
        e2.append([q1@D.T@p.hessian_hartree_per_bohr2@D@q1+p.gradient_hartree_per_bohr@D@q2 for p in jets])
        t1.append(g@q1)
    smooth = np.polynomial.Polynomial([0, 0, 0, 0, 0, 126, -420, 540, -315, 70])
    prior, p1, p2 = [], [], []
    for value in s:
        left = value <= 0; span = -s[0] if left else s[-1]
        t = (value-s[0])/span if left else value/span
        direction = np.array([-1., 1., 0]) if left else np.array([0., -1., 1.])
        prior.append((np.array([1., 0, 0]) if left else np.array([0., 1., 0]))+direction*smooth(t))
        p1.append(direction*smooth.deriv()(t)/span); p2.append(direction*smooth.deriv(2)(t)/span**2)
    weights = IRCZAFFWeights.fit(s, e, reference, prior=prior, protected_indices=PROTECTED,
        parent_first=e1, parent_second=e2, reference_first=t1,
        reference_second=CubicSpline(s, t1)(s, 1), prior_first=p1, prior_second=p2,
        active_states=np.array([[v <= 0, True, v > 0] for v in s]))
    baseline = IRCZAFFBlend(parents, weights, coordinate)
    linear = []
    for q, g in zip(nodes, gradients):
        _, j, h = chart.bond_jet(q); point = baseline(xyz(q))
        residual_g, _ = chart_observation(g-D.T@point.gradient_hartree_per_bohr, None, j, h)
        linear.append([residual_g[1]/support.bond_jet(q)[0]])
    linear = np.array(linear); protected_residuals = linear[PROTECTED].copy(); linear[PROTECTED] = 0.
    B_values, first, stability, observations = {}, {}, [], []
    for i in [18, 21]:
        q = nodes[i]; coarse, fine = pes.hessian(q, 2e-4), pes.hessian(q, 1e-4)
        target_h = (4*fine-coarse)/3
        stability.append(float(np.max(abs(fine-coarse))))
        # Reflect the complete internal tensors; atom/bond exchange is exact.
        for index, H in [(i, target_h), (24-i, target_h[::-1, ::-1])]:
            z = nodes[index]; _, j, h = chart.bond_jet(z); point = baseline(xyz(z))
            g0, h0 = chart_observation(D.T@point.gradient_hartree_per_bohr,
                                      D.T@point.hessian_hartree_per_bohr2@D, j, h)
            gt, ht = chart_observation(gradients[index], H, j, h)
            w, wg, _ = support.bond_jet(z); w_chart = np.linalg.solve(j.T, wg)
            a = linear[index, 0]
            B_values[index] = [[float((ht[1, 1]-h0[1, 1]-2*w_chart[1]*a)/w)]]
            first[index] = np.array([(ht[0, 1]-h0[0, 1]-w_chart[0]*a)/w])
            observations.append(dict(index=index, Hessian_bond_Eh_bohr2=H.tolist(),
                gradient_chart=gt.tolist(), Hessian_chart=ht.tolist()))
    b_ids = sorted(PROTECTED+HESSIAN_IDS)
    quadratic_values = np.array([[[0.]] if i in PROTECTED else B_values[i] for i in b_ids])
    b_protected = [b_ids.index(i) for i in PROTECTED]
    quadratic = ProtectedIRCCurve(s[b_ids], quadratic_values, protected_indices=b_protected)
    zero = ProtectedIRCCurve(s[b_ids], np.zeros_like(quadratic_values), protected_indices=b_protected)
    gradient_curve = ProtectedIRCCurve(s, linear, protected_indices=PROTECTED)
    hessian_curve = ProtectedIRCCurve(s, linear, protected_indices=PROTECTED, first_derivatives=first)
    gradient_model = IRCTransverseRefinedZAFF(baseline, chart, gradient_curve, zero, support, transverse_radius=1.)
    refined = IRCTransverseRefinedZAFF(baseline, chart, hessian_curve, quadratic, support, transverse_radius=1.)
    # Interpolate the physical target G/K, not the rapidly varying residual
    # of the known parent. No new PES sample is needed for this construction.
    target_gradient = np.array([chart_observation(g, None, chart.bond_jet(q)[1],
        chart.bond_jet(q)[2])[0][1] for q, g in zip(nodes, gradients)])
    target_K = {row['index']: row['Hessian_chart'][1][1] for row in observations}
    for i in PROTECTED:
        _, j, h = chart.bond_jet(nodes[i]); p = baseline(xyz(nodes[i]))
        _, H = chart_observation(D.T@p.gradient_hartree_per_bohr,
                                  D.T@p.hessian_hartree_per_bohr2@D, j, h)
        target_K[i] = float(H[1, 1])
    gradient_slopes = {row['index']: np.asarray(row['Hessian_chart'][0][1]) for row in observations}
    physical_gradient_only, gradient_only_fit = fit_irc_coefficient_curve(s, target_gradient)
    physical_gradient, gradient_fit = fit_irc_coefficient_curve(s, target_gradient, first_derivatives=gradient_slopes)
    physical_K, curvature_fit = fit_irc_coefficient_curve(s[b_ids], np.array([target_K[i] for i in b_ids]))
    @lru_cache(maxsize=4096)
    def frozen_parent(value):
        q = trace(value); _, j, h = chart.bond_jet(q); p = baseline(xyz(q))
        g, H = chart_observation(D.T@p.gradient_hartree_per_bohr,
            D.T@p.hessian_hartree_per_bohr2@D, j, h)
        w, wg, _ = support.bond_jet(q); window_g = np.linalg.solve(j.T, wg)
        return g, H, w, window_g
    @lru_cache(maxsize=4096)
    def frozen_coefficients(value):
        g, H, w, window_g = frozen_parent(value)
        a = (float(physical_gradient(value))-g[1])/w
        b = (float(physical_K(value))-H[1, 1]-2*window_g[1]*a)/w
        return np.array([a]), np.array([[b]])
    protected_s = s[PROTECTED]
    a_function = ProtectedIRCCoefficientFunction(lambda v:frozen_coefficients(v)[0], (1,),
        protected_positions=protected_s, protection_radius=.1)
    b_function = ProtectedIRCCoefficientFunction(lambda v:frozen_coefficients(v)[1], (1, 1),
        protected_positions=protected_s, protection_radius=.1)
    total_model = IRCTransverseRefinedZAFF(baseline, chart, a_function, b_function, support, transverse_radius=1.)
    def gradient_only_coefficients(value):
        g, _, w, _ = frozen_parent(value)
        return np.array([(float(physical_gradient_only(value))-g[1])/w])
    gradient_only_function = ProtectedIRCCoefficientFunction(gradient_only_coefficients, (1,),
        protected_positions=protected_s, protection_radius=.1)
    total_gradient_model = IRCTransverseRefinedZAFF(baseline, chart, gradient_only_function, zero, support, transverse_radius=1.)
    expected_path = np.array([pes(q) for q in check]); expected_off = np.array([pes(q) for q in off])
    reference_path_gradients = np.array([pes.jet1(q)[1] for q in check])
    tail_nodes = np.array([row['bonds_bohr'] for row in archived['asymptotic_checks']])
    tail_reference = np.array([pes(q) for q in tail_nodes])
    def disabled_reference(*args, **kwargs):
        raise RuntimeError('reference PES disabled during frozen analytic model evaluation')
    pes.jet1 = disabled_reference
    results, arrays = {}, {}
    eig, vec = np.linalg.eigh(metric([MASS_H]*3))
    rootG = (vec*np.sqrt(eig))@vec.T; invrootG = (vec/np.sqrt(eig))@vec.T
    source_directions = []
    for label, model in [('baseline', baseline), ('residual_gradients', gradient_model),
                         ('residual_four_Hessians', refined), ('gradients', total_gradient_model),
                         ('four_Hessians', total_model)]:
        pe = CM*(np.array([model.energy(xyz(q)) for q in check])-expected_path)
        oe = CM*(np.array([model.energy(xyz(q)) for q in off])-expected_off)
        odd = (oe.reshape(-1, 2)[:, 1]-oe.reshape(-1, 2)[:, 0])/2
        even = oe.reshape(-1, 2).mean(axis=1)-pe
        directions, perpendicular, relaxation, bond_shifts = [], [], [], []
        negative_transverse_curvatures = 0
        for q, true_g in zip(check, reference_path_gradients):
            label_s = q[1]-q[0]
            tangent = invrootG@trace(label_s, 1); tangent /= np.linalg.norm(tangent)
            source_g = rootG@true_g
            model_point = model(xyz(q))
            model_g = rootG@D.T@model_point.gradient_hartree_per_bohr
            perp = model_g-tangent*(tangent@model_g)
            perpendicular.append(float(np.linalg.norm(perp)))
            directions.append(float(np.degrees(np.arctan2(np.linalg.norm(perp), abs(tangent@model_g)))))
            normal = np.array([-tangent[1], tangent[0]])
            Hmw = rootG@D.T@model_point.hessian_hartree_per_bohr2@D@rootG
            curvature = float(normal@Hmw@normal)
            if curvature <= 0:
                negative_transverse_curvatures += 1
            else:
                gn = float(normal@model_g)
                relaxation.append(.5*gn*gn/curvature*CM)
                bond_shifts.append(float(max(abs(rootG@normal*gn/curvature)))*ANG)
            if label == 'baseline':
                source_perp = source_g-tangent*(tangent@source_g)
                source_directions.append(float(np.degrees(np.arctan2(np.linalg.norm(source_perp), abs(tangent@source_g)))))
        results[label] = dict(IRC_maximum_error_cm=float(max(abs(pe))), IRC_rms_error_cm=float(np.sqrt(np.mean(pe**2))),
            off_path_maximum_error_cm=float(max(abs(oe))), off_path_rms_error_cm=float(np.sqrt(np.mean(oe**2))),
            odd_maximum_cm=float(max(abs(odd))), even_maximum_cm=float(max(abs(even))),
            maximum_gradient_path_angle_degrees=max(directions),
            RMS_gradient_path_angle_degrees=float(np.sqrt(np.mean(np.array(directions)**2))),
            maximum_mass_metric_perpendicular_gradient=max(perpendicular),
            nonpositive_transverse_curvature_points=negative_transverse_curvatures,
            maximum_local_transverse_relaxation_energy_cm=max(relaxation, default=None),
            maximum_local_transverse_bond_shift_angstrom=max(bond_shifts, default=None),
            IRC_gate_passed=bool(max(abs(pe)) <= 10), off_path_gate_passed=bool(max(abs(oe)) <= 10))
        arrays[label+'_path_errors_cm'] = pe; arrays[label+'_off_path_errors_cm'] = oe
        arrays[label+'_gradient_path_angles_degrees'] = np.array(directions)
    calibration = []
    for row in observations:
        i = row['index']; _, j, h = chart.bond_jet(nodes[i]); p = total_model(xyz(nodes[i]))
        g, H = chart_observation(D.T@p.gradient_hartree_per_bohr,
            D.T@p.hessian_hartree_per_bohr2@D, j, h)
        calibration.append(dict(index=i, transverse_gradient_error_Eh_bohr=float(g[1]-row['gradient_chart'][1]),
            transverse_Hessian_error_Eh_bohr2=float(H[1, 1]-row['Hessian_chart'][1][1]),
            mixed_Hessian_error_Eh_bohr2=float(H[0, 1]-row['Hessian_chart'][0][1])))
    point_x = xyz(check[7]); p = total_model(point_x); fdg, fdh = [], []
    for delta in np.eye(9).reshape(9, 3, 3)*1e-4*ANG:
        plus, minus = total_model(point_x+delta), total_model(point_x-delta)
        fdg.append((plus.energy_hartree-minus.energy_hartree)/2e-4)
        fdh.append((plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/2e-4)
    anchor_changes = []
    for i in PROTECTED:
        before, after = baseline(xyz(nodes[i])), total_model(xyz(nodes[i]))
        anchor_changes.append(dict(index=i, energy_change_Eh=after.energy_hartree-before.energy_hartree,
            gradient_change_Eh_bohr=float(max(abs(after.gradient_hartree_per_bohr-before.gradient_hartree_per_bohr))),
            Hessian_change_Eh_bohr2=float(np.max(abs(after.hessian_hartree_per_bohr2-before.hessian_hartree_per_bohr2)))))
    tails = CM*(np.array([total_model.energy(xyz(q)) for q in tail_nodes])-tail_reference)
    result = dict(schema='matrix.architect.irc_hessian_refinement.v1', plan=plan, results=results,
        observed_Hessian_step_differences_Eh_bohr2=stability,
        protected_gradient_coefficients_not_refitted=protected_residuals.tolist(),
        source_Hessian_observations=observations, weights=weights.to_dict(),
        coefficient_positions=s.tolist(), linear_coefficients=linear.tolist(),
        linear_first_derivatives={str(k):v.tolist() for k,v in first.items()},
        quadratic_positions=s[b_ids].tolist(), quadratic_coefficients=quadratic_values.tolist(),
        physical_gradient_targets=target_gradient.tolist(), physical_curvature_targets=[target_K[i] for i in b_ids],
        physical_gradient_slope_targets={str(k):float(v) for k,v in gradient_slopes.items()},
        physical_gradient_curve_fit=gradient_fit, physical_gradient_only_fit=gradient_only_fit,
        physical_curvature_curve_fit=curvature_fit,
        final_representation='C4 physical target G/K curves minus exact analytic parent, with protected anchors',
        protected_radius_bohr=.1, coefficient_derivative_step=1e-4,
        Hessian_calibration_checks=calibration, protected_anchor_changes=anchor_changes,
        maximum_gradient_chain_rule_error_Eh_bohr=float(max(abs(np.array(fdg)-p.gradient_hartree_per_bohr))),
        maximum_Hessian_chain_rule_error_Eh_bohr2=float(np.max(abs(np.array(fdh).T-p.hessian_hartree_per_bohr2))),
        maximum_fragment_limit_error_cm=float(max(abs(tails))),
        minimum_fitted_native_transverse_curvature_Eh_bohr2=float(min(physical_K(np.linspace(s[0], s[-1], 501)))),
        reference_PES_disabled_during_analytic_model_evaluation=True,
        maximum_source_IRC_gradient_angle_degrees=max(source_directions),
        maximum_tail_correction_Eh=float(max(abs(np.array([total_model.energy(xyz(q))-baseline.energy(xyz(q)) for q in tail_nodes])))),
        pure_transverse_cubic_and_quartic_corrections_fitted=False,
        full_molecular_ZAFF_certification=False, rate_constants_computed=False)
    np.savez_compressed(OUT/'controls.npz', check_bonds_bohr=check, off_bonds_bohr=off, **arrays)
    (OUT/'qualification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(results, indent=2))
    return result, total_model, baseline, chart


if __name__ == '__main__':
    run()
