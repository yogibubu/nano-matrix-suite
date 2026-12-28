"""Prepare, but do not solve, a fixed-basis shape-constrained correction.

Every coefficient and constraint matrix is reviewable before approval of the
new linear-program fitting rule. Only existing QM construction jets and the
already audited analytic radial coordinates are used; controls are not labels.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(name, output_root):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM, EnvelopedHermiteResidual
    root = Path('/Users/vincenzobarone/CodexRuns/bane-hermite-covered-20261211')/name
    previous = Path('/Users/vincenzobarone/CodexRuns/bane-faithful-reference-20261211')/name
    request_path = root/'request.json'; request = json.loads(request_path.read_text())
    datafile = previous/'fit_root_followed/endpoints.npz'; data = np.load(datafile)
    if sha256_file(datafile) != request['observations_sha256']:raise ValueError('observations changed')
    held = data['held']; train = np.setdiff1d(np.arange(len(data['xyz'])), held)
    if (data['ids'][train].tolist() != request['training_ids']
            or data['ids'][held].tolist() != request['excluded_ids']):raise ValueError('roles changed')
    status = json.loads((root/'status.json').read_text()); selected = status['selected']
    cache = np.load(root/'training.npz'); q, dq = cache['q'], cache['dq']
    model_path = root/'model.json'; field = ScanCompletedPairInteraction.from_dict(json.loads(model_path.read_text()))
    audit = json.loads((root/'junction_audit/audit.json').read_text())
    if sha256_file(model_path) != audit['extended_model_sha256']:raise ValueError('audited field changed')
    lengths = np.r_[selected['radial']*request['radial_span'], np.full(q.shape[1]-1, selected['angular'])]
    basis = EnvelopedHermiteResidual(q, dq, np.zeros(len(q)*(1+dq.shape[1])), lengths, 0.,
        request['envelope_normalization'], reflection=(1.,)*q.shape[1],
        envelope_scale_angstrom=request['envelope_scale'], envelope_power=request['envelope_power'],
        envelope_indices=(0,), envelope_feature_power=-4,
        symmetry_permutations=tuple(tuple(p) for p in request['permutations']))
    K = basis.covariance(q, dq)
    validation = np.load(root/'original_validation/pair_residual_scan_monotone/validation_cartesian.npz')
    # The original validator's saved error is absolute. Bounds need the
    # signed residual; use construction predictions and construction labels.
    construction_target = np.column_stack((data['energies'][train, 0], data['derivatives'][train, 0]))
    construction_error = (validation['prediction'][train]-construction_target).ravel()
    if len(construction_error) != len(K):raise ValueError('construction-jet ordering differs')
    reference = ScanCompletedPairInteraction.from_dict(json.loads(
        (previous/'qualification/final_scan_complete/model.json').read_text()))
    B = []; rhs = []; priors = []; seen = set(); ray_index = 0
    for patch in reference.patches:
        members = tuple(patch.training_indices)
        if members in seen:continue
        seen.add(members)
        radial = np.load(root/f'junction_audit/ray{ray_index}.npz'); ray_index += 1
        radii = radial['radii']; baseline_gradient = radial['extended'][:, 1]
        chart = patch.chart; record = patch.electronic.record
        ref = data['xyz'][members[0]]; o, a, p = chart.frame_atoms
        u = ref[a]-ref[o]; u = u/np.linalg.norm(u)
        v = ref[p]-ref[o]; v = v-u*(v@u); v = v/np.linalg.norm(v)
        axes = np.stack((u, v, np.cross(u, v))); signs = np.array(chart.reflection)
        xyz = np.repeat(ref[None], len(radii), axis=0); partner = list(chart.partner_atoms)
        xyz[:, partner[0]] = ref[o]+((chart.origin+radii[:, None]*chart.position_axes[:, 0])*signs)@axes
        bond = np.linalg.norm(ref[partner[1]]-ref[partner[0]])
        xyz[:, partner[1]] = xyz[:, partner[0]]+bond*(chart.direction*signs)@axes
        velocity = np.zeros_like(ref)
        velocity[partner] = (chart.position_axes[:, 0]*signs)@axes/BOHR_ANGSTROM
        qq, jac = field.parent.chart.jets(xyz)
        dqq = np.einsum('ka,nap->nkp', velocity.reshape(1, -1), jac)
        query = basis.covariance(qq, dqq).reshape(len(radii), 2, -1)[:, 1]
        for i in range(len(record['radii'])-1):
            lo, hi = record['radii'][i:i+2]
            secant = (record['energies'][i+1]-record['energies'][i])/(hi-lo)
            left, right = record['radial'][i:i+2]
            active = (radii >= lo)&(radii <= hi)
            if secant != 0 and secant*left >= 0 and secant*right >= 0:
                sign = np.full(int(active.sum()), np.sign(secant))
                margin = np.full(int(active.sum()), 1e-8*min(abs(left), abs(right)))
                role = 'monotonicity prior from construction endpoint jets, not QM labels'
            else:
                # Preserve the reference's required turning branch, without
                # pretending its interior derivatives are QM observations.
                ref_g = radial['reference_radial_derivative'][active]
                sign = np.sign(ref_g); margin = 1e-8*abs(ref_g)
                role = 'reference-interpolant turning-branch prior; not measured interior slopes'
            B.append(sign[:, None]*query[active])
            rhs.append(margin-sign*baseline_gradient[active])
            priors.append(dict(training_indices=list(members), interval_index=i,
                interval_angstrom=[lo, hi], derivative_signs=sign.tolist(),
                positive_derivative_margins_hartree_per_angstrom=margin.tolist(),
                inequality_count=int(active.sum()), role=role))
    B = np.concatenate(B); rhs = np.concatenate(rhs)
    column_scale = np.sqrt(np.sum((K/1e-4)**2, axis=0)+np.sum((B/1e-4)**2, axis=0))
    if np.any(column_scale == 0) or not np.isfinite(column_scale).all():
        raise ValueError('unidentified or nonfinite correction column')
    output = output_root/name; output.mkdir(parents=True, exist_ok=True)
    # K*c must stay between lower and upper; B*c must exceed shape_rhs.
    lower = -1e-4-construction_error; upper = 1e-4-construction_error
    np.savez_compressed(output/'linear_shape_problem.npz', training_matrix=K, shape_matrix=B,
        training_lower=lower, training_upper=upper, shape_rhs=rhs, column_scale=column_scale)
    atomic_json_write(output/'correction_basis.json', basis.to_dict(), allow_nan=False)
    manifest = dict(schema='matrix.vrc.proposed-fixed-basis-shape-refit.v1', host=host,
        prepared=True, optimization_executed=False, authorization_required_for_new_fitting_rule=True,
        source_model_sha256=sha256_file(model_path), observations_sha256=sha256_file(datafile),
        source_request_sha256=sha256_file(request_path), driver_sha256=sha256_file(__file__),
        matrix_sha256=sha256_file(output/'linear_shape_problem.npz'),
        correction_basis_sha256=sha256_file(output/'correction_basis.json'),
        coefficient_count=K.shape[1], construction_jet_count=len(K), shape_inequality_count=len(B),
        inequalities_preserve_energy_gate=1e-4, inequalities_preserve_gradient_gate=1e-4,
        source_selected_parameters=selected, shape_priors=priors,
        objective='minimize L1 norm of column-scaled correction coefficients',
        proposed_solver='scipy.optimize.linprog', proposed_method='highs-ds',
        proposed_max_iterations=2*K.shape[1], candidate_count=1,
        data_and_held_roles_unchanged=True, control_targets_used=False, new_qm=0,
        additional_electronic_points=0, new_radial_sampling=False,
        nonpolynomial_continuum_monotonicity_certified=False,
        requirement_after_solve='unchanged full E/G and force validator plus radial extrema audit; reject unresolved shape errors')
    atomic_json_write(output/'proposal.json', manifest, allow_nan=False)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('source_selected_parameters', 'shape_priors')}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=('h2s_oh', 'syn_vinyl_alcohol_cn')); p.add_argument('output', type=Path)
    a = p.parse_args(); run(a.name, a.output.resolve())
