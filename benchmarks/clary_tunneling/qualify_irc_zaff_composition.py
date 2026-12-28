"""Finite collinear H+H2 pilot of ARCHITECT's IRC/ZAFF composition.

Uses the immutable archived POTLIB surface and native ZAFF radial/cross
functions, not a Cartesian Taylor extrapolation. This is a reduced 2D
functional pilot, not an APOC/CM5 molecular ZAFF certification or rate run.
"""
from dataclasses import fields, MISSING
from math import factorial
from itertools import product
from types import SimpleNamespace
import json
import hashlib

import numpy as np
from scipy.interpolate import PchipInterpolator, make_interp_spline

from bkmp3_collinear import BKMP3, SOURCE_SHA256, SOURCE_URL, ROOT
from matrix_chem import BOHR_TO_ANGSTROM as ANG
from matrix_chem.primitive_coordinates import Primitive, primitive_b_matrix
from matrix_chem.primitive_force_field import PrimitiveMMForceField, PrimitiveFunctionalParameter
from matrix_chem.native_reference import native_reference_from_derivatives
from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative
from matrix_architect import NativePicField, IRCZAFFWeights, IRCZAFFBlend, ReactionCoordinateJet
from matrix_architect.asymptotic_pic import AsymptoticPicFactor, AsymptoticPicCorrection, asymptotic_pic_correction_design

OUT = ROOT/'docs/reports/irc_zaff_composition_20261025'
PRIMITIVES = (Primitive('bond', (0, 1)), Primitive('bond', (1, 2)))
CM = 219474.6313632


def xyz(q):
    a, b = np.asarray(q)*ANG
    return np.array([[-a, 0., 0.], [0., 0., 0.], [b, 0., 0.]])


class ZeroNonbonded:
    atomic_numbers = (1, 1, 1)

    def __call__(self, x):
        return SimpleNamespace(total_energy=0., total_gradient=np.zeros((3, 3)), total=np.zeros((9, 9)))


def coordinate(x):
    # Bond difference is a monotone label of this physical collinear IRC.
    # Derivatives are native Cartesian bohr, although input positions are A.
    b = primitive_b_matrix(PRIMITIVES, x)
    h = np.zeros((9, 9))
    for sign, p in zip([-1., 1.], PRIMITIVES):
        item = SimpleNamespace(function='R', atoms=tuple(a+1 for a in p.atoms))
        for i, j, v in analytic_basic_primitive_second_derivative(item, x).entries:
            h[i, j] += sign*v/ANG
    lengths = [np.linalg.norm(x[p.atoms[1]]-x[p.atoms[0]]) for p in PRIMITIVES]
    return ReactionCoordinateJet((lengths[1]-lengths[0])/ANG, b[1]-b[0], h*ANG**2)


def local_field(pes, q, label, depth, alpha, emin):
    """Fixed 9x9 local samples, finite quartic with native radial completion."""
    q = np.asarray(q)
    width = .10  # bohr; finite effective field, no convergent raw F4 claim
    powers = [(i, n-i) for n in range(1, 5) for i in range(n+1)]
    nodes = np.array(list(product(np.linspace(-1, 1, 9), repeat=2)))
    samples = q+width*nodes
    origin = pes(q)
    design = np.array([[a**i*b**j for i, j in powers] for a, b in nodes])
    coef = np.linalg.lstsq(design, [pes(z)-origin for z in samples], rcond=None)[0]
    gradients = pes.jet1(q)[1]
    H = pes.hessian(q, step=1e-4)
    if label == 'reactant':
        bound = pes([q[0], 30.])-emin
        energies = [bound, origin+depth-emin-bound]
    elif label == 'product':
        bound = pes([30., q[1]])-emin
        energies = [origin+depth-emin-bound, bound]
    else:
        energies = [(origin+depth-emin)/2]*2
    parameters = []
    for i in range(2):
        derivatives = [energies[i], gradients[i]/ANG, H[i, i]/ANG**2]
        for order in [3, 4]:
            power = (order, 0) if i == 0 else (0, order)
            derivatives.append(coef[powers.index(power)]*factorial(order)/(width*ANG)**order)
        p = native_reference_from_derivatives('stretch', q[i]*ANG, derivatives,
            dissociation_energy=depth, library_alpha=alpha/ANG)
        pars = [('R0', p.reference), ('ALPHA', p.alpha), ('E_INFINITY', depth)]
        pars += [(f'C{j}', c) for j, c in enumerate(p.coefficients)]
        parameters.append(PrimitiveFunctionalParameter(str(i), (i,), 'bond',
            'inverse_distance_quartic_switched', p.reference, derivatives[1], derivatives[2],
            tuple(pars), 'archived_POTLIB_finite_local_field', None))
    defaults = {f.name: 0 for f in fields(PrimitiveMMForceField)
                if f.default is MISSING and f.default_factory is MISSING}
    defaults.update(equilibrium_values=q*ANG, primitive_hessian=H/ANG**2,
        diagonal_force_constants=np.diag(H)/ANG**2, typed_force_constants=np.diag(H)/ANG**2,
        typed_equilibrium_values=q*ANG, atomic_types=(), primitive_types=(),
        primitive_type_ids=('0', '1'), sparse_typed_hessian=H/ANG**2,
        retained_couplings=(), coupling_alerts=(), torsion_fourier_parameters=(),
        functional_parameters=tuple(parameters), coupling_reference_values=q*ANG)
    ff = PrimitiveMMForceField(**defaults)
    parent = NativePicField(PRIMITIVES, ff, ZeroNonbonded(), energy_offset_hartree=emin-depth,
                           metadata=dict(atoms=['H']*3, model_level='ZAFF4_FUNCTIONAL_PILOT'))
    mixed = [(i, j) for i, j in powers if i and j]
    factors = [tuple(AsymptoticPicFactor(k, 'inverse_distance', v) for k, v in enumerate(p)) for p in mixed]
    A = np.array([asymptotic_pic_correction_design(ff, PRIMITIVES, xyz(z), factors)[0] for z in samples])
    y = np.array([pes(z)-parent.energy(xyz(z)) for z in samples])
    scale = np.linalg.norm(A, axis=0)
    coeff = np.linalg.lstsq(A/scale, y, rcond=None)[0]/scale
    corrections = tuple(AsymptoticPicCorrection(float(v), f) for v, f in zip(coeff, factors))
    result = NativePicField(PRIMITIVES, ff, ZeroNonbonded(), corrections=corrections,
                           energy_offset_hartree=emin-depth, metadata=parent.metadata)
    check = q+width*np.array(list(product(np.linspace(-.93, .93, 8), repeat=2)))
    errors = np.array([result.energy(xyz(z))-pes(z) for z in check])*CM
    return result, dict(label=label, reference_bonds_bohr=q.tolist(), training_points=81,
        independent_local_points=64, maximum_local_energy_error_cm=float(max(abs(errors))),
        finite_effective_quartic=True, native_radial_parameters=[dict(p.parameters) for p in parameters],
        native_cross_coefficients=coeff.tolist(), native_cross_powers=mixed)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = dict(schema='matrix.architect.irc_zaff_pilot_plan.v1', case='collinear H + H2',
        PES_source=SOURCE_URL, PES_sha256=SOURCE_SHA256, source_modified=False,
        local_training_grid_per_anchor=[9, 9], local_holdout_grid_per_anchor=[8, 8],
        local_half_width_bohr=.10, IRC_half_length_sqrt_amu_bohr=3.,
        IRC_training_nodes_per_branch=12, IRC_heldout_nodes_per_branch=12,
        off_path_displacements_u_bohr=[-.03, .03], energy_tolerance_cm=10.,
        adaptive_electronic_sampling=False, molecular_APOC_ZAFF_certification=False,
        rate_constants_computed=False)
    pes = BKMP3(); saddle = pes.saddle(); req, emin = pes.minimum()
    depth = pes([30., 30.])-emin
    alpha = np.sqrt(pes.hessian([req, 30.])[0, 0]/(2*depth))
    path_source = ROOT/'docs/reports/bkmp3_tunneling_20261024/path_fields.npz'
    with np.load(path_source) as saved:
        source_s, source_q = saved['HHH_arc'], saved['HHH_coords_bohr']
    path = PchipInterpolator(source_s, source_q, axis=0, extrapolate=False)
    plan.update(IRC_source=str(path_source.relative_to(ROOT)),
                IRC_source_sha256=hashlib.sha256(path_source.read_bytes()).hexdigest(),
                IRC_construction='reused physical mass-metric IRC, not reintegrated',
                weight_fit_observations='energies and first/second path derivatives at the same 25 knots',
                prior='C4-flat nonic partition between product, saddle and reactant anchors',
                active_parents='product+saddle on product branch; saddle+reactant on reactant branch',
                interpolation='local nonic Hermite, C4 joins; no new PES nodes')
    (OUT/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    arcs = np.array([.01, .05, .1, .2, .35, .5, .7, 1., 1.4, 2., 2.5, 3.])
    right = path(arcs)
    nodes = np.vstack([right[::-1], saddle, right[:, ::-1]])
    # Sort by increasing bond-difference label, independently of IRC branch name.
    nodes = nodes[np.argsort(nodes[:, 1]-nodes[:, 0])]
    s = nodes[:, 1]-nodes[:, 0]
    anchors = [0, 12, 24]
    fields_, records = zip(*(local_field(pes, nodes[i], label, depth, alpha, emin)
        for i, label in zip(anchors, ['product', 'saddle', 'reactant'])))
    e = np.array([[f.energy(xyz(z)) for f in fields_] for z in nodes])
    reference = np.array([pes(z) for z in nodes])
    prior = np.zeros_like(e); prior1 = np.zeros_like(e); prior2 = np.zeros_like(e)
    smooth = np.polynomial.Polynomial([0, 0, 0, 0, 0, 126, -420, 540, -315, 70])
    for i, value in enumerate(s):
        if value <= 0:
            span = -s[0]; t = (value-s[0])/span
            prior[i] = [1-smooth(t), smooth(t), 0]
            prior1[i] = np.array([-1., 1., 0])*smooth.deriv()(t)/span
            prior2[i] = np.array([-1., 1., 0])*smooth.deriv(2)(t)/span**2
        else:
            span = s[-1]; t = value/span
            prior[i] = [0, 1-smooth(t), smooth(t)]
            prior1[i] = np.array([0., -1., 1.])*smooth.deriv()(t)/span
            prior2[i] = np.array([0., -1., 1.])*smooth.deriv(2)(t)/span**2
    # Use derivative information already supplied by the reference PES, not
    # new interpolation points. The IRC geometries themselves are reused.
    order = np.argsort(source_q[:, 1]-source_q[:, 0])
    trace = make_interp_spline((source_q[:, 1]-source_q[:, 0])[order], source_q[order], k=5)
    e1, e2, t1, t2 = [], [], [], []
    for value, z in zip(s, nodes):
        q1, q2 = trace(value, 1), trace(value, 2)
        dx = np.zeros((3, 3)); dx[0, 0] = -q1[0]; dx[2, 0] = q1[1]
        d2x = np.zeros((3, 3)); d2x[0, 0] = -q2[0]; d2x[2, 0] = q2[1]
        jets = [f(xyz(z)) for f in fields_]
        e1.append([p.gradient_hartree_per_bohr@dx.ravel() for p in jets])
        e2.append([dx.ravel()@p.hessian_hartree_per_bohr2@dx.ravel()
                   +p.gradient_hartree_per_bohr@d2x.ravel() for p in jets])
        g = pes.jet1(z)[1]
        t1.append(g@q1); t2.append(q1@pes.hessian(z)@q1+g@q2)
    weights = IRCZAFFWeights.fit(s, e, reference, prior=prior, protected_indices=anchors,
        parent_first=e1, parent_second=e2, reference_first=t1, reference_second=t2,
        prior_first=prior1, prior_second=prior2,
        active_states=np.array([[v <= 0, True, v > 0] for v in s]))
    model = IRCZAFFBlend(fields_, weights, coordinate)
    check_arcs = (np.r_[0., arcs[:-1]]+arcs)/2
    check_right = path(check_arcs)
    check = np.vstack([check_right, check_right[:, ::-1]])
    path_error = np.array([model.energy(xyz(z))-pes(z) for z in check])*CM
    off = np.array([z+u*np.ones(2) for z in check for u in [-.03, .03]])
    off_error = np.array([model.energy(xyz(z))-pes(z) for z in off])*CM
    # Transverse displacements preserve s=r2-r1 exactly, so no transverse
    # reference datum is used in the weight fit.
    transverse_curvatures = []
    for z in check:
        direction = np.zeros((3, 3)); direction[0, 0] = -1; direction[2, 0] = 1
        h = model(xyz(z)).hessian_hartree_per_bohr2
        transverse_curvatures.append([float(direction.ravel()@h@direction.ravel()),
            float(np.ones(2)@pes.hessian(z)@np.ones(2))])
    # Native Cartesian chain rule independently verified at a held-out point.
    center = xyz(check[len(check)//3]); point = model(center); step = 1e-4
    finite_g = []; finite_h = []
    for d in np.eye(9).reshape(9, 3, 3)*step*ANG:
        plus, minus = model(center+d), model(center-d)
        finite_g.append((plus.energy_hartree-minus.energy_hartree)/(2*step))
        finite_h.append((plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step))
    dense_s = np.linspace(s[0], s[-1], 501)
    dense_w = np.array([weights(v) for v in dense_s])
    asymptotes = []
    for far in [12., 20., 30.]:
        for z in [[req, far], [far, req]]:
            asymptotes.append(dict(bonds_bohr=z, energy_error_cm=(model.energy(xyz(z))-pes(z))*CM))
    result = dict(schema='matrix.architect.irc_zaff_pilot.v1', plan=plan,
        local_fields=records, weights=weights.to_dict(),
        IRC_training_energy_error_cm=float(max(abs(np.array([model.energy(xyz(z)) for z in nodes])-reference)))*CM,
        independent_IRC_maximum_error_cm=float(max(abs(path_error))),
        independent_IRC_rms_error_cm=float(np.sqrt(np.mean(path_error**2))),
        independent_off_path_maximum_error_cm=float(max(abs(off_error))),
        independent_off_path_rms_error_cm=float(np.sqrt(np.mean(off_error**2))),
        gradient_chain_rule_maximum_error_Eh_bohr=float(max(abs(np.array(finite_g)-point.gradient_hartree_per_bohr))),
        hessian_chain_rule_maximum_error_Eh_bohr2=float(np.max(abs(np.array(finite_h).T-point.hessian_hartree_per_bohr2))),
        maximum_absolute_weight_on_501_point_mesh=float(np.max(abs(dense_w))),
        maximum_partition_unity_error=float(max(abs(dense_w.sum(axis=1)-1))),
        maximum_anchor_weight_derivative_through_order4=float(max(
            np.max(np.abs(weights.spline(s[i], nu=d))) for i in anchors for d in range(1, 5))),
        two_state_lower_EVB_admissible_knots=int(np.sum(reference <= e[:, [0, 2]].min(axis=1))),
        two_state_lower_EVB_total_knots=len(nodes),
        asymptotic_checks=asymptotes,
        IRC_energy_gate_passed=bool(max(abs(path_error)) <= 10.),
        off_path_energy_gate_passed=bool(max(abs(off_error)) <= 10.),
        transverse_data_used_in_weight_fit=False, local_four_jets_preserved_at_three_anchors=True,
        scope='3 native ZAFF functional fields; IRC-constrained blend, not lower-eigenvalue EVB; no rate claim')
    np.savez_compressed(OUT/'controls.npz', training_bonds_bohr=nodes,
        training_reference_energy_Eh=reference, training_parent_energies_Eh=e,
        heldout_bonds_bohr=check, heldout_path_errors_cm=path_error,
        heldout_reference_energy_Eh=np.array([pes(z) for z in check]),
        heldout_off_path_bonds_bohr=off, heldout_off_path_errors_cm=off_error,
        transverse_curvatures_Eh_bohr2=transverse_curvatures, dense_s=dense_s, dense_weights=dense_w)
    (OUT/'qualification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['plan', 'local_fields', 'weights', 'asymptotic_checks']}, indent=2))
    return result


if __name__ == '__main__':
    run()
