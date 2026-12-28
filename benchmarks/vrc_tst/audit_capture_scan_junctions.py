"""Read-only junction audit on the two existing acquired radial rays.

No electronic jobs, fitting or control-label selection. Compare the saved
full scalar fields with the acquired ScanCurve restriction on the same ray.
Stationary-point counts are sampled diagnostics, not global certificates.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def junction_derivative(field, xyz, frames):
    """Extract the weight-derivative term, without defining another PES."""
    from matrix_kinetics.capture_local_orientation import OrientationHermiteResidual, gram_orientation_points
    parent = field.parent; residual = parent.residual
    if not isinstance(residual, OrientationHermiteResidual):return None
    q, jac = parent.chart.jets(xyz)
    dq = np.einsum('nka,nap->nkp', frames, jac)
    op = residual._envelope.envelope_operator(q, dq)
    result = np.zeros(frames.shape[:2])
    for image in residual.symmetry_permutations:
        x = q[:, image]/residual.input_scale; dx = dq[:, :, image]/residual.input_scale
        angular, da = gram_orientation_points(q[:, image], dq[:, :, image],
            residual.input_scale, residual.projection_stop, residual.radial_extent)
        w, dw = residual.surface.partition(angular, da)
        for j, patch in enumerate(residual.surface.patches):
            active = w[:, j] > 0
            if not active.any():continue
            e, _ = patch.predict(x[active], dx[active])
            result[active] += dw[active, j]*e[:, None]
    return op[:, 0, 0, None]*result/len(residual.symmetry_permutations)


def run(previous, extended, output):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM
    source = previous/'fit_root_followed/endpoints.npz'
    data = np.load(source)
    original_model = previous/'qualification/final_scan_complete/model.json'
    extended_model = extended/'model.json'
    old = ScanCompletedPairInteraction.from_dict(json.loads(original_model.read_text()))
    new = ScanCompletedPairInteraction.from_dict(json.loads(extended_model.read_text()))
    output.mkdir(parents=True, exist_ok=True)
    seen = set(); rows = []
    def changes(values):
        signs = np.sign(values); signs = signs[signs != 0]
        return int(np.count_nonzero(signs[1:] != signs[:-1]))
    for patch in old.patches:
        members = tuple(patch.training_indices)
        if members in seen:continue
        seen.add(members)
        chart = patch.chart; record = patch.electronic.record
        radii = np.unique(np.r_[np.linspace(record['radii'][0], record['radii'][-1], 257), record['radii']])
        ref = data['xyz'][members[0]]
        o, a, p = chart.frame_atoms
        u = ref[a]-ref[o]; u = u/np.linalg.norm(u)
        v = ref[p]-ref[o]; v = v-u*(v@u); v = v/np.linalg.norm(v)
        axes = np.stack((u, v, np.cross(u, v)))
        signs = np.array(chart.reflection)
        xyz = np.repeat(ref[None], len(radii), axis=0)
        partner = list(chart.partner_atoms)
        xyz[:, partner[0]] = ref[o]+((chart.origin+radii[:, None]*chart.position_axes[:, 0])*signs)@axes
        bond = np.linalg.norm(ref[partner[1]]-ref[partner[0]])
        xyz[:, partner[1]] = xyz[:, partner[0]]+bond*(chart.direction*signs)@axes
        q = chart.features(xyz)
        if np.max(abs(q[:, 1:])) > 1e-10 or np.max(abs(q[:, 0]-radii)) > 1e-10:
            raise ValueError('audit ray differs from the original scan chart')
        velocity = np.zeros_like(ref)
        velocity[partner] = (chart.position_axes[:, 0]*signs)@axes/BOHR_ANGSTROM
        frames = np.broadcast_to(velocity.ravel(), (len(radii), 1, ref.size))
        reference_e, reference_g = patch.electronic.jets(q)
        before = old.predict_jets(xyz, frames); after = new.predict_jets(xyz, frames)
        switch_term = junction_derivative(new, xyz, frames)
        retained = np.array([int(np.argmin(abs(radii-r))) for r in record['radii']])
        report = dict(training_indices=list(members), radial_interval=[float(radii.min()), float(radii.max())],
            sample_count=len(radii), acquired_curve_derivative_sign_changes=changes(reference_g[:, 0]),
            acquired_node_radial_sign_changes=changes(np.asarray(record['radial'])),
            acquired_node_radial_derivatives=record['radial'],
            original_full_field_derivative_sign_changes=changes(before[:, 1]),
            extended_full_field_derivative_sign_changes=changes(after[:, 1]),
            original_max_energy_departure_from_curve=float(abs(before[:, 0]-reference_e).max()),
            extended_max_energy_departure_from_curve=float(abs(after[:, 0]-reference_e).max()),
            original_acquired_node_energy_error=float(abs(before[retained, 0]-reference_e[retained]).max()),
            extended_acquired_node_energy_error=float(abs(after[retained, 0]-reference_e[retained]).max()),
            sampled_diagnostic_only=True, physical_stationary_points_classified=False)
        if switch_term is not None:
            report.update(max_weight_term_radial_derivative_hartree_per_angstrom=float(abs(switch_term).max()),
                sampled_derivative_sign_flips_due_to_weight_term=int(np.count_nonzero(
                    after[:, 1]*(after[:, 1]-switch_term[:, 0]) < 0)),
                weight_term_is_a_diagnostic_decomposition_not_an_alternative_potential=True)
        index = len(rows)
        np.savez_compressed(output/f'ray{index}.npz', radii=radii, reference_energy=reference_e,
            reference_radial_derivative=reference_g[:, 0], original=before, extended=after,
            weight_derivative_term=(switch_term if switch_term is not None else np.empty((0, 1))))
        rows.append(report)
    # Exact counterexample: both local functions t and t-1 are increasing,
    # while their quintic-C2 convex blend t-s(t) has a negative middle slope.
    counterexample = dict(local_functions=['t', 't-1'], local_slopes=[1., 1.],
        switch='s(t)=6*t**5-15*t**4+10*t**3', combined='t-s(t)',
        combined_slope='1-30*t**2*(1-t)**2', midpoint_slope=-.875,
        normalized_nonnegative_weights=True, smoothness='C2 at both ends',
        stationary_points=[float(.5*(1-np.sqrt(1-4/np.sqrt(30)))),
                           float(.5*(1+np.sqrt(1-4/np.sqrt(30))))])
    result = dict(schema='matrix.vrc.saved-junction-shape-audit.v1', host=host,
        observations_sha256=sha256_file(source), original_model_sha256=sha256_file(original_model),
        extended_model_sha256=sha256_file(extended_model), driver_sha256=sha256_file(__file__),
        rays=rows, smooth_join_counterexample=counterexample,
        controls_used=False, coefficients_changed=False, new_electronic_points=0,
        new_fit_started=False, global_no_extrema_certificate=False)
    atomic_json_write(output/'audit.json', result, allow_nan=False)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'extended', 'output'):p.add_argument(name, type=Path)
    a = p.parse_args(); run(*(getattr(a, name).resolve() for name in ('previous', 'extended', 'output')))
