"""Screen a fast even S2 coordinate using the fixed five-point TDA dataset.

This is a conditional-frequency/adiabatic diagnostic. It does not turn the
three-coordinate constrained DVR into a four-coordinate vibronic spectrum.
All fitting and Gaussian-fiber operations use the general DVR/TRINITY owners.
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
from threadpoolctl import threadpool_limits
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_chem.primitive_coordinates import Primitive, eval_primitive, primitive_b_matrix
from matrix_dvr.analytic_fit_policy import validate_sample_plan
from matrix_dvr.periodic_fields import fit_periodic_vector_field
from matrix_dvr.full_metric import cartesian_internal_rotation_metric
from matrix_dvr.adiabatic_kinetic import adiabatic_fast_spectrum
from matrix_trinity.adiabatic_coriolis import quadratic_bath_fiber

ROOT = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')
BOHR = .529177210903
CM = 219474.6313705
AMU = 1822.888486209


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refine', action='store_true',
        help='Finite 2/4, 2/6, 2/8 family with a global positive-curvature bound')
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    validate_sample_plan(sample_count=5, sample_budget=5)
    out = ROOT/('mode23-refined-v2' if args.refine else 'mode23'); out.mkdir(exist_ok=True)
    if (out/'result.json').exists():
        print('Preserving completed diagnostic:', out, flush=True)
        return
    data = np.load(ROOT/'finite-observations.npz')
    path = np.load(ROOT/'path.npz')
    chart = np.load(ROOT/'coupled-block/chart.npz')
    source = Path(json.loads((ROOT/'request.json').read_text())['source'])
    raw = read_gaussian_fchk(source)
    masses = raw.masses_amu
    origin = chart['origin_angstrom']; delta = path['displacement_angstrom']
    normal = path['plane_normal']; reflection = np.eye(3)-2*np.outer(normal, normal)
    modes = gaussian_cartesian_modes_to_mass_weighted(raw.normal_modes, masses).reshape(27, len(masses), 3)
    even = (modes[22]+modes[22]@reflection)/2
    roots = np.sqrt(masses)[:, None]
    center = origin-np.average(origin, axis=0, weights=masses)
    rigid = np.column_stack([(roots*np.broadcast_to(a, origin.shape)).ravel() for a in np.eye(3)]
        + [(roots*np.cross(np.broadcast_to(a, origin.shape), center)).ravel() for a in np.eye(3)])
    rigid = np.linalg.svd(rigid, full_matrices=False)[0]
    vector = even.ravel()-rigid@(rigid.T@even.ravel())
    vector /= np.linalg.norm(vector)
    displacement = (vector/np.repeat(np.sqrt(masses), 3)
        /np.sqrt(2*AMU*raw.harmonic_frequencies_cm[22]/CM))*BOHR
    transforms = np.column_stack([chart['transform_angstrom'], displacement])
    D = transforms.reshape(len(masses), 3, 4)
    bath = transforms[:, 1:]/BOHR
    H = np.einsum('ia,pij,jb->pab', bath, data['hessian_hartree_per_bohr2'], bath)*CM
    g = data['gradient_hartree_per_bohr']@bath*CM
    if np.min(H[:, 2, 2]) <= 0:
        raise ValueError('Unstable observed fast direction; no curvature clipping')
    provenance = json.loads((ROOT/'inversion-cut/coordinate-provenance-v2.json').read_text())
    primitive = Primitive('dihedral', tuple(i-1 for i in provenance['atoms_1based']))
    angles = chart['angles_radian']; scale = abs(provenance['reference_displacement_radian'])
    training = np.array([True, True, True, False, True])
    # Fixed candidate family, selected on the one held-out inner observation.
    # The held-out point is a model-selection check, not independent validation.
    tails = [.35, .5, .7, 1., 1.5, 3.]
    tolerance_zpe_cm = 2.
    reference = H[2, 2, 2]
    observations = np.log(H[:, 2, 2]/reference)
    metrics = [cartesian_internal_rotation_metric(origin+t*delta, masses, D,
        np.zeros(D.shape+(4,))) for t in data['t']]
    G = np.array([m['kinetic_cm'] for m in metrics])
    omega = np.sqrt(G[:, 3, 3]*H[:, 2, 2])
    candidates = []
    fields = []
    choices = [(degree, tail) for degree in ((4, 6, 8) if args.refine else (4,)) for tail in tails]
    global_nodes = np.linspace(-np.pi, np.pi, 8193)[:, None]
    # A declared continuation prior, not validation of an unsampled PES:
    # H remains between one quarter of the smallest and four times the largest
    # measured curvature. Apply it to the log before exponentiation.
    log_limits = np.log([H[:, 2, 2].min()/4/reference, 4*H[:, 2, 2].max()/reference])
    for degree, tail in choices:
        field, audit = fit_periodic_vector_field(angles[training, None], observations[None, training, None],
            orders=[(0,)], powers=[[2], [degree]], scales=[scale], tail_lengths_radian=[tail],
            anchor_powers=[[0]], anchor_coefficients=np.zeros((1, 1)), component_parity=[1],
            relative_ridge=1e-10, derivative_weights=[1.], envelope_power=4)
        prediction = reference*np.exp(field.evaluate(angles[:, None])[:, 0])
        predicted_omega = np.sqrt(G[:, 3, 3]*prediction)
        error = .5*abs(predicted_omega[3]-omega[3])
        global_log = field.evaluate(global_nodes)[:, 0]
        shape_passed = bool(global_log.min() >= log_limits[0] and global_log.max() <= log_limits[1])
        candidates.append(dict(powers=[2, degree], tail_radian=tail, held_out_zpe_error_cm=float(error),
            global_log_curvature_range=[float(global_log.min()), float(global_log.max())],
            continuation_shape_passed=shape_passed,
            held_out_hessian_error_cm=float(abs(prediction[3]-H[3, 2, 2])),
            training_maximum_zpe_error_cm=float(np.max(.5*abs(predicted_omega[training]-omega[training]))),
            fit=audit))
        fields.append(field)
    accepted = [i for i, c in enumerate(candidates) if c['held_out_zpe_error_cm'] <= tolerance_zpe_cm
                and (not args.refine or c['continuation_shape_passed'])]
    rows = []
    for i, t in enumerate(data['t']):
        rows.append(dict(t=float(t), hessian_cm=float(H[i, 2, 2]), force_cm=float(g[i, 2]),
            frequency_cm=float(omega[i]), zero_point_cm=float(omega[i]/2),
            bilinear_with_modes4_8_cm=H[i, :2, 2].tolist()))
    report = dict(schema='matrix.pyrone.s2.mode23.v2' if args.refine else 'matrix.pyrone.s2.mode23.v1',
        host=socket.getfqdn(), new_electronic_points=0,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), parent_mode_1based=23,
        parent_frequency_cm=float(raw.harmonic_frequencies_cm[22]), even_fraction=float(np.sum(even**2)),
        observations=rows, candidates=candidates, held_out_zpe_tolerance_cm=tolerance_zpe_cm,
        selection_rule='first fixed candidate passing inner-point ZPE and declared continuation gates; not independent validation',
        continuation_log_curvature_limits=log_limits.tolist(),
        continuation_gate_scope='sampled 8193-node full angular period; a modeling prior, not electronic validation',
        fit_passed=bool(accepted),
        observed_planar_minus_minimum_zpe_cm=float((omega[2]-omega[0])/2),
        scope='fast-coordinate conditional harmonic and leading adiabatic diagnostic; no full four-dimensional spectrum',
        omitted='off-path cubic/quartic terms and nonadiabatic coupling to excited fast fibers')
    np.savez_compressed(out/'observations.npz', t=data['t'], angles_radian=angles,
        transform_angstrom=transforms, origin_angstrom=origin, masses_amu=masses,
        force_cm=g, hessian_cm=H, frequencies_cm=omega)
    if accepted:
        chosen = accepted[0]; field = fields[chosen]
        (out/'matrix-log-field.json').write_text(json.dumps(field.to_dict(), indent=2)+'\n')
        # Diagnose the resident Gaussian-fiber derivative contribution along
        # the actual path. Other derivative directions are not supplied as zeros.
        nodes = np.linspace(-3., 3., 601)
        q = np.array([np.angle(np.exp(1j*(eval_primitive(primitive, origin+t*delta)
            -provenance['planar_angle_radian']))) for t in nodes])
        qp = np.array([primitive_b_matrix([primitive], origin+t*delta)[0]@delta.ravel() for t in nodes])
        h = reference*np.exp(field.evaluate(q[:, None])[:, 0])
        dh = h*field.evaluate(q[:, None], (1,))[:, 0]*qp
        metric = [cartesian_internal_rotation_metric(origin+t*delta, masses, D,
            np.zeros(D.shape+(4,))) for t in nodes]
        kinetic = np.array([m['kinetic_cm'] for m in metric])
        dg = np.array([m['kinetic_first_cm'][3, 3, 0] for m in metric])
        partition = adiabatic_fast_spectrum(kinetic, h[:, None, None], [3])
        fiber = quadratic_bath_fiber(kinetic[:, 3:4, 3:4], h[:, None, None],
            dg[:, None, None, None], dh[:, None, None, None])
        dboc = .5*partition['retained_kinetic_cm'][:, 0, 0]*fiber['ground_derivative_metric'][:, 0, 0]
        np.savez_compressed(out/'adiabatic-path-diagnostic.npz', t=nodes, angle_radian=q,
            frequency_cm=partition['frequencies_cm'][:, 0], zero_point_cm=partition['zero_point_cm'],
            derivative_scalar_cm=dboc, retained_path_kinetic_cm=partition['retained_kinetic_cm'][:, 0, 0])
        report.update(selected_candidate=chosen, derivative_scalar_maximum_source_cm=float(dboc[abs(nodes)<=1.5].max()),
            derivative_scalar_maximum_diagnostic_domain_cm=float(dboc.max()),
            derivative_scalar_scope='path derivative only; not a full multi-coordinate Born-Huang correction')
    (out/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
