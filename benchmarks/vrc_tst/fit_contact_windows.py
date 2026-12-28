"""Fit two signed local capture corrections using frozen pilot poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, physical_constants

from pilot_regularity_flux_case import prepare_context, run as compare_flux, surface_points
from calibrate_archived_vrc_poses import assess, solve_maximum_flux_error
from refit_capture_shepard import radial_signs, ray_geometry


def load(path):
    return json.loads(path.read_text())


def archive_poses(ctx, samples, index):
    binding = ctx['binding']
    facets = binding.surfaces[index]
    identity = ctx['identity']
    saved = np.load(samples / f'surface_{index:02d}.npz')['flux_contributions']
    rows = []
    for rep in range(identity['replicates']):
        points = surface_points(identity, index, rep, len(facets))
        owners = np.minimum((points[:, 0]*len(facets)).astype(int), len(facets)-1)
        for k in range(len(facets)):
            indices = np.flatnonzero(owners == k)
            if not len(indices):
                continue
            center, rotation, _, exposed, *_ = ctx['engines'][0].surface_geometry(
                facets, k, points[indices, 1:], kinematics=True)
            indices = indices[exposed]
            if not len(indices):
                continue
            a = np.broadcast_to(binding.fragments[0].coordinates_angstrom,
                                (len(indices), *binding.fragments[0].coordinates_angstrom.shape))
            b = np.einsum('nij,aj->nai', rotation[exposed], binding.fragments[1].coordinates_angstrom)
            b += center[exposed, None]
            xyz = binding.original_atom_order(np.concatenate((a, b), axis=1))
            rows.append((xyz, np.full(len(indices), k), np.linalg.norm(center[exposed], axis=1),
                         saved[rep, 0, indices], saved[rep, 1, indices]))
    return tuple(np.concatenate(items) for items in zip(*rows, strict=True))


def contact_groups(ctx):
    """Classify each automatic abstraction facet by the H atom's donor."""
    candidate = ctx['candidate']
    basis = getattr(candidate, 'design_base', candidate)
    symbols = basis.electrostatic.atoms
    xyz = ctx['source']['xyz'][0]
    fragments = tuple(np.asarray(g)-1 for g in ctx['binding'].fragment_atoms)
    masses = np.asarray(ctx['request']['masses_amu'])
    com = np.zeros(len(xyz))
    for sign, fragment in zip((-1, 1), fragments, strict=True):
        com[fragment] = sign*masses[fragment]/masses[fragment].sum()
    records = {r['facet_index']: r for r in ctx['binding'].provenance['attachment_records']}
    pairs, groups = [], []
    for k in range(len(ctx['binding'].surfaces[0])):
        endpoints = records[k]['endpoints']
        if any(e['kind'] != 'ATOM' for e in endpoints):
            raise ValueError('This correction requires atomic abstraction endpoints')
        pair = [int(e['identifier'])-1 for e in endpoints]
        hydrogen, = [i for i in pair if symbols[i] == 'H']
        fragment, = [g for g in fragments if hydrogen in g]
        heavy = [i for i in fragment if symbols[i] != 'H']
        donor = min(heavy, key=lambda i: np.linalg.norm(xyz[i]-xyz[hydrogen]))
        groups.append({'O': 0, 'C': 1}[symbols[donor]])
        pairs.append(pair)
    if set(groups) != {0, 1}:
        raise ValueError('Both O-H and C-H attachment groups are required')
    return com, np.array(pairs), np.asarray(groups)


def choose_windows(poses, selected, groups):
    """Use weighted 10/50/90% radii in the strongest matching signed defect cell."""
    centers, widths, evidence = [], [], []
    for g, sign in enumerate((-1, 1)):
        candidates = []
        for t, indices in enumerate(selected):
            for i in indices:
                _, owner, radius, reference, candidate = poses[i]
                df = candidate[:, t]-reference[:, t]
                mask = groups[owner] == g
                total = reference[:, t].sum()
                score = max(0., sign*df.sum()/total)*max(0., sign*df[mask].sum()/total)
                weight = np.maximum(0., sign*df[mask])
                candidates.append((score, i, t, radius[mask], weight))
        score, i, t, radii, weight = max(candidates, key=lambda item: item[0])
        if score <= 0.:
            raise ValueError('No signed flux defect supports this window')
        keep = weight > 0
        order = np.argsort(radii[keep])
        x, w = radii[keep][order], weight[keep][order]
        q = np.interp([.1, .5, .9], np.cumsum(w)/w.sum(), x)
        centers.append(q[1])
        widths.append(max(q[1]-q[0], q[2]-q[1]))
        evidence.append(dict(surface_index=i, temperature_index=t, radius_quantiles=q.tolist()))
    return centers, widths, evidence


def extend_ch_windows(field, poses, membership, radii, temperatures):
    """Reuse the two authorized defect cells and the existing weighted quantile rule."""
    evidence = []
    centers, widths = [], []
    for radius, temperature in ((4., 500.), (5.5, 200.)):
        i, = np.flatnonzero(np.asarray(radii) == radius)
        t, = np.flatnonzero(np.asarray(temperatures) == temperature)
        _, owner, separation, ref, fit = poses[i]
        weight = np.maximum(0., fit[:, t]-ref[:, t])*(membership[owner] == 1)
        keep = weight > 0
        if not keep.any():
            raise ValueError('No positive C-H excess supports the authorized window')
        order = np.argsort(separation[keep])
        x, w = separation[keep][order], weight[keep][order]
        q = np.interp([.1, .5, .9], np.cumsum(w)/w.sum(), x)
        centers.append(q[1])
        widths.append(max(q[1]-q[0], q[2]-q[1]))
        evidence.append(dict(surface_index=int(i), temperature_index=int(t),
                             radius_quantiles=q.tolist()))
    field = type(field)(field.base, field.com_weights, field.pairs,
                        np.column_stack((field.membership, membership == 1, membership == 1)),
                        np.r_[field.centers, centers], np.r_[field.widths, widths],
                        np.r_[field.signs, 1., 1.], np.r_[field.amplitudes, 0., 0.],
                        field.contact_width)
    return field, evidence


def refresh_competing_surfaces(pilot, previous):
    """Retain the existing cells and add the neighbors of pilot competitors."""
    rows = pilot['rows']
    count = len(pilot['identity']['temperatures_kelvin'])
    if len(previous) != count:
        raise ValueError('Previous selection does not match the pilot temperatures')
    chosen = []
    for t, old in enumerate(previous):
        indices = set(old)
        for key in ('reference_flux', 'candidate_flux'):
            values = np.asarray([row[key][t] for row in rows])
            for j in np.flatnonzero(values <= 1.01*values.min()):
                indices.update(int(i) for i in (j-1, j, j+1) if 0 <= i < len(rows))
        chosen.append(sorted(indices))
    return chosen


def build_planned_windows(ctx, poses, plan, selected):
    """Build portable signed windows from declared facet sets and pilot cells."""
    from matrix_kinetics.capture_contact_window import ContactWindowInteraction

    binding = ctx['binding']
    masses = np.asarray(ctx['request']['masses_amu'])
    com = np.zeros(len(masses))
    for sign, atoms in zip((-1, 1), binding.fragment_atoms, strict=True):
        indices = np.asarray(atoms)-1
        com[indices] = sign*masses[indices]/masses[indices].sum()
    records = {r['facet_index']: r for r in binding.provenance['attachment_records']}
    pairs = []
    for k in range(len(binding.surfaces[0])):
        endpoints = records[k]['endpoints']
        if any(e['kind'] != 'ATOM' for e in endpoints):
            raise ValueError('The current window implementation requires atomic contact endpoints')
        pairs.append(tuple(sorted(int(e['identifier'])-1 for e in endpoints)))
    ids = {pair: j for j, pair in enumerate(pairs)}
    windows = plan['windows']
    membership = np.zeros((len(pairs), len(windows)))
    centers, widths, signs, evidence = [], [], [], []
    for j, window in enumerate(windows):
        sign = float(window['sign'])
        if sign not in (-1., 1.):
            raise ValueError('Window sign must be -1 or +1')
        facets = [ids[tuple(sorted(pair))] for pair in window['atom_pairs_zero_based']]
        membership[facets, j] = 1.
        t, = np.flatnonzero(np.asarray(ctx['identity']['temperatures_kelvin']) == window['temperature_kelvin'])
        i, = np.flatnonzero(np.asarray(ctx['identity']['radii_angstrom']) == window['surface_radius_angstrom'])
        if i not in selected[t]:
            raise ValueError('Window pilot cell is outside the frozen competition set')
        _, owner, radii, ref, fit = poses[i]
        weight = np.maximum(0., sign*(fit[:, t]-ref[:, t]))*np.isin(owner, facets)
        keep = weight > 0
        if not keep.any():
            raise ValueError('No signed flux discrepancy supports a planned window')
        order = np.argsort(radii[keep])
        x, w = radii[keep][order], weight[keep][order]
        q = np.interp([.1, .5, .9], np.cumsum(w)/w.sum(), x)
        centers.append(q[1])
        widths.append(max(q[1]-q[0], q[2]-q[1]))
        signs.append(sign)
        evidence.append(dict(surface_index=int(i), temperature_index=int(t), radius_quantiles=q.tolist()))
    field = ContactWindowInteraction(ctx['candidate'], com, np.asarray(pairs), membership, centers,
                                     widths, signs, np.zeros(len(windows)), plan['contact_width_angstrom'])
    return field, evidence


def fit(root, integration, *, resume=False, extend=False, refresh_from=None,
        selection_from=None, output=None, plan_path=None, pilot_power=None, pilot_prefix=None, stratified_surfaces=None, separate_channels=False,
        reuse_pilot=None, start_solution=None, qm_update=None):
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_contact_window import ContactWindowInteraction
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM

    if (pilot_power is not None or pilot_prefix is not None or stratified_surfaces or reuse_pilot
            or start_solution or separate_channels or qm_update) and not refresh_from:
        raise ValueError('Expanded pilot options require a competition refresh')
    previous = root / 'archived_ordered_minimax'
    samples = previous / 'ordered_pilot_check'
    previous_model = previous/'model.json'
    first = root / 'archived_contact_windows'
    out = root / 'archived_contact_windows_continuation' if resume else first
    if extend:
        origin = root/'archived_contact_windows_continuation'
        previous_model = origin/'model.json'
        samples = origin/'diagnostic_pilot'
        first = root/'archived_extended_ch_windows'
        out = root/'archived_extended_ch_windows_continuation' if resume else first
    if refresh_from:
        if extend or resume or not output:
            raise ValueError('Competition refresh requires its own output directory and starting model')
        out = output
        out.mkdir(parents=True, exist_ok=True)
        previous_model = refresh_from/'model.json'
        samples = reuse_pilot or out/'selection_pilot'
        if reuse_pilot:
            if pilot_prefix or not (samples/'summary.json').is_file():
                raise ValueError('Explicit pilot reuse requires a completed pilot and no prefix')
        else:
            compare_flux(root, integration, previous_model, False, samples,
                         pilot_power=pilot_power, pilot_prefix=pilot_prefix,
                         stratified_surfaces=stratified_surfaces)
        selection_from = selection_from or refresh_from/'fit.json'
    elif plan_path:
        if extend or resume or not output or not selection_from:
            raise ValueError('Window plan needs an output directory and a frozen selection file')
        plan = load(plan_path)
        previous_model = (plan_path.parent / plan['base_model']).resolve()
        out = output
        out.mkdir(parents=True, exist_ok=True)
        samples = out/'selection_pilot'
        compare_flux(root, integration, previous_model, False, samples)
    else:
        if selection_from or output:
            raise ValueError('Custom selection and output require the competition refresh mode')
        selection_from = previous/'fit.json'
    ctx = prepare_context(root, integration, previous_model, False, samples,pilot_power=pilot_power, stratified_surfaces=stratified_surfaces)
    out.mkdir(exist_ok=True)
    model = out / 'model.json'
    selected = load(selection_from)['selected_surfaces']
    pilot = load(samples/'summary.json')
    if refresh_from:
        selected = refresh_competing_surfaces(pilot, selected)
    identity = dict(pilot_identity=pilot['identity'], selected=selected, input_model=sha256_file(previous_model),
                    prior_selection_sha256=sha256_file(selection_from),
                    driver=sha256_file(__file__), extend_ch=extend, refresh_competitors=bool(refresh_from))
    if separate_channels:
        identity['objective'] = 'maximum relative error over total, C-H and O-H canonical fluxes'
    if qm_update:
        identity['qualified_qm_sha256'] = sha256_file(qm_update)
        identity['qm_update_scope'] = 'replace exact 4-angstrom pilot Boltzmann targets; preserve independent reference'
    if start_solution:
        identity['start_solution_sha256'] = sha256_file(start_solution)
    if pilot_prefix:
        identity['pilot_prefix_identity_sha256'] = sha256_file(pilot_prefix/'identity.json')
    if plan_path:
        identity['window_plan_sha256'] = sha256_file(plan_path)
    input_file = out/'inputs.json'
    if input_file.exists():
        if load(input_file) != identity:
            raise ValueError('Contact-window fit inputs changed')
    else:
        atomic_json_write(input_file, identity, allow_nan=False)
    if (out/'fit.json').exists():
        return model
    ref = ctx['reference']
    ctx_xyz = ctx['source']['xyz']
    beta = physical_constants['Hartree energy'][0]/Boltzmann/np.asarray(ctx['identity']['temperatures_kelvin'])
    channel_selected = None
    facet_groups = None
    indices = set(sum(selected, []))
    if separate_channels:
        if not stratified_surfaces:
            raise ValueError('Separate channel fit requires a stratified focus surface')
        channel_selected = [sorted(set(cells) | set(stratified_surfaces)) for cells in selected]
        indices.update(stratified_surfaces)
        _, _, facet_groups = contact_groups(ctx)
    poses = {i: archive_poses(ctx, samples, i) for i in sorted(indices)}
    qm = None
    qm_rows = None
    if qm_update:
        with np.load(qm_update) as saved_qm:
            qm = {key: saved_qm[key] for key in ('xyz', 'frames', 'observations', 'pilot_rows')}
        if len(qm['xyz']) != 10 or len(set(qm['pilot_rows'])) != 10:
            raise ValueError('The dominant pose update requires ten unique qualified electronic targets')
        focus, = np.flatnonzero(np.asarray(ctx['identity']['radii_angstrom']) == 4.)
        focus = int(focus)
        qm_rows = qm['pilot_rows']
        xyz, owners, separation, flux, candidate_flux = poses[focus]
        # Electronic calculations used a rigid rotation/translation of the exact archived pose.
        from scipy.spatial.distance import pdist
        if not all(np.allclose(pdist(a), pdist(b), atol=1e-10, rtol=0.)
                   for a, b in zip(xyz[qm_rows], qm['xyz'], strict=True)):
            raise ValueError('Qualified electronic geometries do not match the archived pilot rows')
        if not np.all(facet_groups[owners[qm_rows]] == 0):
            raise ValueError('Electronic targets must belong to the O-H contact')
        old = ref(xyz[qm_rows])
        new = qm['observations'][:, 0]
        replacement = flux.copy()
        replacement[qm_rows] *= np.exp(-(new-old)[:, None]*beta)
        relative = replacement.sum(axis=0)/flux.sum(axis=0)
        pilot['rows'][focus]['reference_flux'] = (
            np.asarray(pilot['rows'][focus]['reference_flux'])*relative).tolist()
        poses[focus] = xyz, owners, separation, replacement, candidate_flux
    if refresh_from:
        field = ctx['candidate']
        if not isinstance(field, ContactWindowInteraction):
            raise ValueError('Competition refresh needs a saved contact-window model')
        evidence = load(refresh_from/'fit.json')['windows']
    elif plan_path:
        field, evidence = build_planned_windows(ctx, poses, plan, selected)
    elif extend:
        base_windows = ctx['candidate']
        # The previous two windows each identify one of the two donor groups.
        membership = base_windows.membership.argmax(axis=1)
        field, added = extend_ch_windows(base_windows, poses, membership,
                                         ctx['identity']['radii_angstrom'], ctx['identity']['temperatures_kelvin'])
        evidence = load(origin/'fit.json')['windows'] + added
    else:
        com, pairs, membership = contact_groups(ctx)
        centers, widths, evidence = choose_windows(poses, selected, membership)
        field = ContactWindowInteraction(ctx['candidate'], com, pairs, np.eye(2)[membership],
                                         centers, widths, [-1., 1.], [0., 0.], .25)
    centers, widths = field.centers.tolist(), field.widths.tolist()
    count = len(centers)
    com = field.com_weights
    groups, cells, channel_blocks = [], [], []
    for i, (xyz, owners, _, reference, _) in poses.items():
        temps = [t for t, indices in enumerate(selected) if i in indices]
        flux = reference[:, temps]
        basis = np.column_stack((field.design_base.design_jets(xyz, gradient=False)[:, 0],
                                 field.correction_jets(xyz)[0]))
        target = ref(xyz)-field.mean_values(xyz)
        if qm is not None and i == focus:
            target[qm_rows] = qm['observations'][:, 0]-field.mean_values(xyz[qm_rows])
        if temps:
            groups.append((basis, target, flux/flux.sum(axis=0), beta[temps]))
            cells.extend((i, t) for t in temps)
        if separate_channels:
            times = [t for t, indices_t in enumerate(channel_selected) if i in indices_t]
            for group in (0, 1):
                mask = facet_groups[owners] == group
                component = reference[mask][:, times]
                if not times or np.any(component.sum(axis=0) <= 0):
                    raise ValueError('Channel flux has no sampled reference support')
                channel_blocks.append((basis[mask], target[mask], component/component.sum(axis=0), beta[times]))
    scales = np.maximum(np.linalg.norm(np.concatenate([g[0] for g in groups]), axis=0), 1e-30)
    shapes, lower, rays = [], [], []
    for curve in ctx['info']['radial_curves']:
        patches = [p for p in ref.patches if sorted(p.training_indices) == sorted(curve['reference_patch_indices'])]
        patch = min(patches, key=lambda p: float(abs(p.chart.features(
            ctx_xyz[list(p.training_indices)])[:, 1:]).max()))
        nodes = np.asarray(patch.electronic.record['radii'])
        radii = np.unique(np.r_[nodes, np.linspace(nodes[0], nodes[-1], 2049)])
        xyz, frames = ray_geometry(patch, {'xyz': ctx_xyz}, radii)
        sign, margin = radial_signs(patch, radii)
        slope = field.mean_jets(xyz, frames)[:, 1]
        jets = field.correction_jets(xyz, gradient=True)[1].reshape(len(xyz), -1, count)
        basis = np.column_stack((field.design_base.design_jets(xyz, frames)[:, 1],
                                 np.einsum('na,nap->np', frames[:, 0], jets)))
        shapes.append(sign[:, None]*basis/scales)
        lower.append(margin-sign*slope)
        rays.append((xyz, frames, sign, margin))
    index = {cell:k for k, cell in enumerate(cells)}
    ordering = []
    for t, anchor in enumerate(pilot['reference_bottleneck_indices']):
        for i in sorted(set(selected[t])-{anchor}):
            row = np.zeros(len(cells))
            row[index[i,t]] = pilot['rows'][i]['reference_flux'][t]/pilot['rows'][anchor]['reference_flux'][t]
            row[index[anchor,t]] = -1.
            ordering.append(row)
    if channel_blocks:
        ordering = np.pad(np.asarray(ordering), ((0, 0), (0, sum(len(g[-1]) for g in channel_blocks))))
        groups.extend(channel_blocks)
    initial = np.r_[field.base.coefficients.ravel(), field.amplitudes]*scales
    if start_solution:
        coeff = np.asarray(load(start_solution)['coefficients'])
        if coeff.shape != initial.shape or not np.isfinite(coeff).all() or np.any(coeff < 0):
            raise ValueError('Starting coefficients do not match the constrained basis')
        initial = coeff*scales
    prior_iterations = 0
    if resume:
        origin = load(first/'solution.json')
        initial = np.asarray(origin['coefficients'])*scales
        prior_iterations = origin['solver']['iterations']
    checkpoint = out/'checkpoint.json'
    consumed = 0
    if checkpoint.exists():
        saved = load(checkpoint)
        initial = np.asarray(saved['coefficients'])*scales
        consumed = saved['iteration']

    def save(z, record):
        atomic_json_write(checkpoint, dict(record, iteration=consumed+record['iteration'],
                                           coefficients=(z/scales).tolist()), allow_nan=False)

    solution = out/'solution.json'
    if solution.exists():
        saved = load(solution)
        coeff, solver = np.asarray(saved['coefficients']), saved['solver']
    else:
        z, solver = solve_maximum_flux_error(groups, np.concatenate(shapes), np.concatenate(lower),
                                             initial, scales, 500-prior_iterations-consumed, save, np.asarray(ordering))
        solver['iterations'] += consumed
        coeff = z/scales
        atomic_json_write(solution, dict(coefficients=coeff.tolist(), solver=solver), allow_nan=False)
    if np.any(coeff < 0):
        raise ValueError('Nonnegative amplitude constraint failed')
    field.base.coefficients = coeff[:-count].reshape(field.base.coefficients.shape)
    field.amplitudes = coeff[-count:]
    radial = []
    for xyz, frames, sign, margin in rays:
        slope = field.predict_jets(xyz, frames)[:, 1]
        radial.append(dict(minimum_slack=float((slope*sign-margin).min()),
                           sign_changes=int(np.count_nonzero(slope[:-1]*slope[1:] < 0))))

    # Check each window at its actual Cartesian joins, using rigid translation of fragment B.
    xyz = np.concatenate([p[0][::131] for p in poses.values()])
    partner = np.asarray(ctx['binding'].fragment_atoms[1])-1
    center = np.einsum('a,nac->nc', com, xyz)
    radius = np.linalg.norm(center, axis=1)
    direction = center/radius[:, None]
    joins = []
    step = 1e-5
    for j in range(count):
        for edge in (centers[j]-widths[j], centers[j]+widths[j]):
            boundary = xyz.copy()
            boundary[:, partner] += ((edge-radius)[:, None]*direction)[:, None]
            samples_cart = np.repeat(boundary[None], 3, axis=0)
            for k, sign in enumerate((-1, 0, 1)):
                samples_cart[k][:, partner] += sign*step*direction[:, None]
            terms, derivatives = field.correction_jets(samples_cart.reshape(-1, *xyz.shape[1:]), gradient=True)
            terms = terms[:, j].reshape(3, -1)*field.amplitudes[j]
            derivatives = derivatives[...,j].reshape(3, len(xyz), -1)*field.amplitudes[j]
            joins.append(dict(window=j, boundary=edge, energy_at_join=float(abs(terms[1]).max()),
                force_at_join=float(abs(derivatives[1]).max()),
                curvature_fd_at_join=float(abs((derivatives[2]-derivatives[0])*BOHR_ANGSTROM/(2*step)).max())))
    atomic_json_write(model, field.to_dict(), allow_nan=False)
    result = dict(solver=solver, prior_iterations=prior_iterations, windows=evidence, centers=centers, widths=widths,
                  amplitudes_hartree=field.amplitudes.tolist(), selected_surfaces=selected, radial_checks=radial,
                  join_checks=joins, model_sha256=sha256_file(model), new_qm=0)
    if qm is not None:
        errors = field.predict_jets(qm['xyz'], qm['frames'])-qm['observations']
        result.update(qm_points_used=len(qm_rows),
                      qm_energy_max_hartree=float(abs(errors[:, 0]).max()),
                      qm_projected_gradient_max_hartree_per_bohr=float(abs(errors[:, 1:]).max()),
                      qm_reweight_ratio=relative.tolist())
    if separate_channels:
        result.update(channel_facets=facet_groups.tolist(), channel_selected_surfaces=channel_selected)
    atomic_json_write(out/'fit.json', result, allow_nan=False)
    print(json.dumps(result), flush=True)
    return model


def assess_channels(out, fit_record):
    """Report each channel's paired independent error, including the focus radius."""
    from matrix_core import atomic_json_write

    archive = out/'independent'
    summary = load(archive/'summary.json')
    identity = summary['identity']
    facets = np.asarray(fit_record['channel_facets'])
    total = load(out/'acceptance.json')
    evaluated = {}
    rows = []
    for t, temperature in enumerate(identity['temperatures_kelvin']):
        independent_neighbors = {identity['radii_angstrom'].index(r['radius_angstrom'])
                                 for r in total['rows'][t]['neighbors']}
        cells = sorted(set(fit_record['channel_selected_surfaces'][t]) | independent_neighbors)
        for i in cells:
            if i not in evaluated:
                with np.load(archive/f'surface_{i:02d}.npz') as raw:
                    values = raw['flux_contributions']
                grouped = []
                for rep, v in enumerate(values):
                    u = surface_points(identity, i, rep, len(facets))
                    owners = np.minimum((u[:, 0]*len(facets)).astype(int), len(facets)-1)
                    grouped.append([v[:, facets[owners] == g].sum(axis=1)/len(u) for g in (0, 1)])
                evaluated[i] = np.asarray(grouped)
            for g, label in enumerate(('O-H', 'C-H')):
                r, f = evaluated[i][:, g, :, t].T
                delta = f-r
                denom = r.mean()
                if not denom > 0:
                    raise ValueError('Independent reference channel has zero sampled flux')
                relative = delta.mean()/denom
                se = delta.std(ddof=1)/np.sqrt(len(delta))/denom
                rows.append(dict(temperature_kelvin=temperature, radius_angstrom=identity['radii_angstrom'][i],
                                 channel=label, relative_difference=float(relative), paired_relative_se=float(se),
                                 bound=float(abs(relative)+2*se)))
    passed = all(row['bound'] <= .01 for row in rows)
    report = dict(passed_channel_one_percent=passed,
                  passed_total_and_channel_one_percent=passed and total['passed_one_percent'], rows=rows)
    atomic_json_write(out/'channel_acceptance.json', report, allow_nan=False)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--integration', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--extend-ch', action='store_true')
    parser.add_argument('--refresh-from', type=Path)
    parser.add_argument('--selection-from', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--window-plan', type=Path)
    parser.add_argument('--pilot-power', type=int)
    parser.add_argument('--pilot-prefix', type=Path)
    parser.add_argument('--stratify-radius', type=float)
    parser.add_argument('--stratum-power', type=int)
    parser.add_argument('--separate-channels', action='store_true')
    parser.add_argument('--reuse-pilot', type=Path)
    parser.add_argument('--start-solution', type=Path)
    parser.add_argument('--qm-update', type=Path)
    args = parser.parse_args()
    stratified = None
    if args.stratify_radius is not None or args.stratum_power is not None:
        if args.stratify_radius is None or args.stratum_power is None or args.stratum_power < 1:
            parser.error('Supply a grid radius and positive stratum power together')
        radii = load(args.integration)['radii_angstrom']
        if args.stratify_radius not in radii:
            parser.error('Stratification radius is outside the frozen grid')
        stratified = {radii.index(args.stratify_radius): args.stratum_power}
    model = fit(args.root, args.integration, resume=args.resume, extend=args.extend_ch,
                refresh_from=args.refresh_from, selection_from=args.selection_from, output=args.output,
                plan_path=args.window_plan, pilot_power=args.pilot_power, pilot_prefix=args.pilot_prefix,
                stratified_surfaces=stratified, separate_channels=args.separate_channels,
                reuse_pilot=args.reuse_pilot, start_solution=args.start_solution, qm_update=args.qm_update)
    compare_flux(args.root, args.integration, model, True, model.parent/'independent',
                 stratified_surfaces=stratified)
    fit_record = load(model.parent/'fit.json')
    assess(model.parent, selected_cells=fit_record.get('selected_surfaces'))
    if args.separate_channels:
        assess_channels(model.parent, fit_record)
