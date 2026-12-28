"""Measure diagnostic H2S + OH flux and stage QM poses that carry it."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from two_molecular_reactions import host_identity


def load(path):
    return json.loads(path.read_text())


def context(parent, case, *, extra_radii=(), require_force_identity=True):
    from matrix_chem import read_molecular_symmetry, read_oracle_sonic_contract
    from matrix_core import sha256_file
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_oracle import reaction_contacts_from_request
    from matrix_smith import read_gic_definition_from_xyzin

    coordinate = parent/'complex.xyzin'
    construction = load(parent/'construction.json')
    source = load(parent/'electronic/request.json')
    validation = load(parent/'demonstrated_scan_complete/validation.json')
    model_path = parent/'demonstrated_scan_complete/model.json'
    if (source['case_sha256'] != sha256_file(case)
            or construction['case_sha256'] != source['case_sha256']
            or construction['coordinate_file_sha256'] != sha256_file(coordinate)
            or source['excluded_count'] != validation['validation_count']
            or source['training_count'] != validation['training_count']
            or (require_force_identity and not validation['derivative_identity_checks_pass'])
            or validation['model_sha256'] != sha256_file(model_path)):
        raise ValueError('Flux diagnostic requires the original binding and a force-consistent completed PES')
    contract = read_oracle_sonic_contract(coordinate)
    contacts = reaction_contacts_from_request(contract, construction['reaction_intent'])
    radii = sorted(set([*source['radial_nodes_angstrom'], 4.5, 5., 8., 10., *extra_radii]))
    binding = compile_oracle_smith_surfaces(contract, read_gic_definition_from_xyzin(coordinate),
        construction['masses_amu'], radii, reaction_contacts=contacts, coordinate_source=coordinate,
        symmetry_operations=read_molecular_symmetry(coordinate).operations)
    model = ScanCompletedPairInteraction.from_dict(load(model_path))
    return binding, model, model_path, source, radii


def sample_surface(binding, engine, index, points):
    """Recover the native quadrature poses and automatic contact assignments."""
    facets = binding.surfaces[index]
    choice = (points[:, 0]*len(facets)).astype(int)
    indices, geometries = [], []
    for i in range(len(facets)):
        rows = np.flatnonzero(choice == i)
        if not len(rows):
            continue
        center, rotation, _, exposed = engine.surface_geometry(facets, i, points[rows, 1:])[:4]
        rows = rows[exposed]
        if not len(rows):
            continue
        a = np.broadcast_to(engine.a.coordinates_angstrom, (len(rows), *engine.a.coordinates_angstrom.shape))
        b = np.einsum('nij,aj->nai', rotation[exposed], engine.b.coordinates_angstrom)+center[exposed, None]
        indices.append(rows)
        geometries.append(binding.original_atom_order(np.concatenate((a, b), axis=1)))
    active = np.concatenate(indices)
    xyz = np.concatenate(geometries)
    owners = binding.domain_owners_cartesian(xyz, surface_index=index)
    return active, xyz, owners


def pilot(case, parent, out, *, power, seed, replicates=4, extra_radii=(), reuse_surfaces=None):
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.vrc_adaptive import canonical_flux_function
    from scipy.stats import qmc, t

    host = host_identity()
    binding, model, model_path, _, radii = context(parent, case, extra_radii=extra_radii)
    engine = binding.engine(model, potential_id=sha256_file(model_path), rotationally_invariant=True, batch_size=128)
    temperatures = [200., 300., 500.]
    if replicates < 2:
        raise ValueError('Flux uncertainty requires independent scrambles')
    channel_ids = list(dict.fromkeys(binding.domain_partition.channel_ids))
    contact_channel = np.array([channel_ids.index(channel) for channel in binding.domain_partition.channel_ids])
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(host=host, model_sha256=sha256_file(model_path), coordinate_id=binding.coordinate_id,
                    source_sha256=sha256_file(parent/'electronic/request.json'),
                    temperatures_kelvin=temperatures, radii_angstrom=radii, channel_ids=channel_ids,
                    replicates=replicates, power=power, seed=seed, diagnostic_only=True)
    request_path = out/'request.json'
    if request_path.exists() and load(request_path) != identity:
        raise ValueError('Preserve the frozen pilot request across retries')
    atomic_json_write(request_path, identity, allow_nan=False)
    saved_indices = {}
    if reuse_surfaces:
        saved = load(reuse_surfaces/'request.json')
        if any(saved[key] != value for key, value in identity.items() if key != 'radii_angstrom'):
            raise ValueError('Reuse requires the same PES and the same quadrature sequences')
        saved_indices = {radius: index for index, radius in enumerate(saved['radii_angstrom'])}
    means = []
    for i, facets in enumerate(binding.surfaces):
        checkpoint = out/f'surface_{i:02d}.npz'
        if not checkpoint.is_file() and radii[i] in saved_indices:
            former = reuse_surfaces/f'surface_{saved_indices[radii[i]]:02d}.npz'
            temporary = checkpoint.with_suffix('.partial.npz')
            shutil.copyfile(former, temporary)
            temporary.replace(checkpoint)
        if checkpoint.is_file():
            with np.load(checkpoint, allow_pickle=False) as archive:
                means.append(archive['replicate_flux'])
            continue
        evaluate = canonical_flux_function(engine, facets, temperatures)
        flux = np.zeros((replicates, len(channel_ids), len(temperatures)))
        xyz_rows, owners_rows, value_rows = [], [], []
        for rep in range(replicates):
            points = qmc.Sobol(6, scramble=True, seed=seed+rep).random_base2(power)
            contributions = evaluate(points)
            rows, xyz, owners = sample_surface(binding, engine, i, points)
            if np.any(np.delete(contributions, rows, axis=0)):
                raise ValueError('Native contribution fell outside reconstructed exposed poses')
            for channel in range(len(channel_ids)):
                flux[rep, channel] = contributions[rows[contact_channel[owners] == channel]].sum(axis=0)/len(points)
            xyz_rows.append(xyz)
            owners_rows.append(owners)
            value_rows.append(contributions[rows])
        temporary = checkpoint.with_suffix('.partial.npz')
        np.savez_compressed(temporary, xyz=np.concatenate(xyz_rows), owners=np.concatenate(owners_rows),
                            contributions=np.concatenate(value_rows), replicate_flux=flux)
        temporary.replace(checkpoint)
        means.append(flux)
        print(json.dumps(dict(surface_index=i, radius_angstrom=radii[i], flux=flux.mean(axis=0).tolist())), flush=True)
    flux = np.array(means)
    averages = flux.mean(axis=1)
    confidence = t.ppf(.975, replicates-1)*flux.std(axis=1, ddof=1)/np.sqrt(replicates)
    minima = averages.argmin(axis=0)
    report = dict(identity=identity, surface_flux=averages.tolist(), half_width_95=confidence.tolist(),
                  bottleneck_indices=minima.tolist(),
                  boundary_bottleneck=bool(np.any((minima == 0) | (minima == len(radii)-1))),
                  convergence_established=False)
    atomic_json_write(out/'summary.json', report, allow_nan=False)
    print(json.dumps(report), flush=True)


def localized_pilot(case, parent, witness, out, *, target_radii, seed):
    """Sample new orientations near high-contribution diagnostic poses."""
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.vrc_adaptive import canonical_flux_function
    from scipy.stats import qmc

    host = host_identity()
    source = load(witness/'request.json')
    binding, model, model_path, _, radii = context(parent, case, extra_radii=source['radii_angstrom'])
    if source['coordinate_id'] != binding.coordinate_id or source['model_sha256'] != sha256_file(model_path):
        raise ValueError('The diagnosed surfaces must belong to the current PES')
    engine = binding.engine(model, potential_id=sha256_file(model_path), rotationally_invariant=True, batch_size=128)
    temperatures = source['temperatures_kelvin']
    temp = temperatures.index(500.)
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(source, host=host, seed=seed, diagnostic_only=True, local_sampling=True,
                    target_radii_angstrom=list(target_radii), witness_request=sha256_file(witness/'request.json'),
                    half_width_unit_cube=.02, local_power=10)
    path = out/'request.json'
    if path.exists() and load(path) != identity:
        raise ValueError('Preserve the localized pilot across retries')
    atomic_json_write(path, identity, allow_nan=False)
    used = []
    for radius in target_radii:
        i = radii.index(radius)
        path = witness/f'surface_{i:02d}.npz'
        with np.load(path, allow_pickle=False) as archive:
            archived_xyz = archive['xyz']
            contributions = archive['contributions'][:, temp]
        distances = model.parent.chart.features(archived_xyz).min(axis=1)
        valid = np.flatnonzero(distances >= 1.3)
        if not len(valid):
            raise ValueError(f'No admissible witness on surface {radius}')
        ranking = valid[np.argsort(-contributions[valid], kind='stable')]
        winner = int(ranking[0])
        offset = 0
        for rep in range(source['replicates']):
            points = qmc.Sobol(6, scramble=True, seed=source['seed']+rep).random_base2(source['power'])
            rows, xyz, _ = sample_surface(binding, engine, i, points)
            if winner < offset+len(rows):
                index = winner-offset
                if not np.array_equal(xyz[index], archived_xyz[winner]):
                    raise ValueError('Cannot reconstruct the archived witness')
                center = points[rows[index]]
                break
            offset += len(rows)
        perturbations = qmc.Sobol(5, scramble=True, seed=seed+i).random_base2(10)
        unit = np.column_stack((np.full(len(perturbations), center[0]),
                                (center[1:]+.04*(perturbations-.5)) % 1.))
        rows, xyz, owners = sample_surface(binding, engine, i, unit)
        values = canonical_flux_function(engine, binding.surfaces[i], temperatures)(unit)[rows]
        # An archived check pose supplies the neighborhood only; never promote it to training.
        witness_features = model.parent.chart.features(archived_xyz[winner:winner+1])[0]
        safe = np.max(abs(model.parent.chart.features(xyz)-witness_features), axis=1) > 1e-8
        target = out/f'surface_{i:02d}.npz'
        temporary = target.with_suffix('.partial.npz')
        np.savez_compressed(temporary, xyz=xyz[safe], owners=owners[safe], contributions=values[safe])
        temporary.replace(target)
        used.append(dict(radius_angstrom=radius, witness_row=winner, distance_angstrom=float(distances[winner]),
                         candidate_count=int(safe.sum()), witness_archive_sha256=sha256_file(path)))
    atomic_json_write(out/'localization.json', dict(surfaces=used), allow_nan=False)
    print(json.dumps(used), flush=True)


def prepare_enrichment(case, parent, pilot_dir, out, *, focus_temperature=None, append_after=None,
                       target_radii=(), previous_pilot=None):
    """Freeze the largest per-channel contributions from the variational region."""
    from matrix_core import atomic_json_write, sha256_file
    from scipy.spatial import cKDTree

    host = host_identity()
    pilot_record = pilot_dir/('request.json' if target_radii else 'summary.json')
    summary = load(pilot_record)
    identity = summary if target_radii else summary['identity']
    if previous_pilot is not None:
        previous_identity = load(previous_pilot/'summary.json')['identity']
        paired_keys = ('coordinate_id', 'channel_ids', 'temperatures_kelvin',
                       'radii_angstrom', 'power', 'seed', 'replicates')
        if (target_radii or focus_temperature is not None
                or any(previous_identity[key] != identity[key] for key in paired_keys)
                or previous_identity['model_sha256'] == identity['model_sha256']):
            raise ValueError('Flux-change acquisition requires matching pilots on two different PESs')
    binding, model, model_path, source, radii = context(parent, case, extra_radii=identity['radii_angstrom'])
    if append_after is not None:
        added_source = load(append_after/'electronic/request.json')
        staged = load(append_after/'fit_root_followed/stage.json')
        if (added_source['jobs'][:len(source['jobs'])] != source['jobs']
                or added_source['excluded_count'] != 32
                or staged['training_count'] != added_source['training_count']
                or not (append_after/'final_stability_audit.json').is_file()):
            raise ValueError('Reuse only the staged electronic continuation of this fit')
        parent, source = append_after, added_source
    if (identity['model_sha256'] != sha256_file(model_path)
            or identity['coordinate_id'] != binding.coordinate_id
            or identity['radii_angstrom'] != radii):
        raise ValueError('The pilot does not bind to the current PES and surface grid')
    channel_ids = identity['channel_ids']
    contact_channel = np.array([channel_ids.index(channel) for channel in binding.domain_partition.channel_ids])
    minima = None if target_radii else np.asarray(summary['bottleneck_indices'])
    temperatures = identity['temperatures_kelvin']
    chosen = (range(len(temperatures)) if focus_temperature is None
              else [temperatures.index(focus_temperature)])
    targeted_indices = tuple(sorted({radii.index(radius) for radius in target_radii}))
    if targeted_indices:
        if focus_temperature is None or len(targeted_indices) != 2:
            raise ValueError('The short-range refinement requires one temperature and two surface radii')
        cells_by_channel = [set(targeted_indices) for _ in channel_ids]
    else:
        cells_by_channel = [
            {i for t in chosen for i in range(max(0, minima[channel, t]-1), min(len(radii), minima[channel, t]+2))}
            for channel in range(len(channel_ids))
        ]
    group_a, group_b = (np.array(group)-1 for group in binding.fragment_atoms)
    existing = [job for job in source['jobs'] if job['role'] != 'separated_fragment']
    coordinates = np.array([job['coordinates_angstrom'] for job in existing])
    chart = model.parent.chart
    known = chart.features(coordinates)
    permutations = model.parent.residual.symmetry_permutations or (tuple(range(known.shape[1])),)
    trees = [cKDTree(known[:, permutation]) for permutation in permutations]
    template = next(job for job in existing if job['role'] == 'training' and job['design_block'] == 'radial')
    existing_ids = {job['id'] for job in source['jobs']}
    jobs, selected, archive_hashes, previous_hashes = [], [], {}, {}
    for channel, indices in enumerate(cells_by_channel):
        candidates = [[] for _ in temperatures]
        change_candidates = [[] for _ in temperatures]
        if previous_pilot is not None:
            mean = np.asarray(summary['surface_flux'])[:, channel, :]
            half_width = np.asarray(summary['half_width_95'])[:, channel, :]
            competing = mean-half_width <= mean[minima[channel], list(chosen)] + half_width[minima[channel], list(chosen)]
            indices = indices.union(map(int, np.flatnonzero(competing.any(axis=1))))
        for i in sorted(indices):
            path = pilot_dir/f'surface_{i:02d}.npz'
            archive_hashes[str(i)] = sha256_file(path)
            with np.load(path, allow_pickle=False) as archive:
                rows = np.flatnonzero(contact_channel[archive['owners']] == channel)
                xyz = archive['xyz'][rows]
                contributions = archive['contributions'][rows]
                owners = archive['owners'][rows]
                if previous_pilot is not None:
                    prior_path = previous_pilot/f'surface_{i:02d}.npz'
                    previous_hashes[str(i)] = sha256_file(prior_path)
                    with np.load(prior_path, allow_pickle=False) as prior:
                        if (not np.array_equal(prior['xyz'], archive['xyz'])
                                or not np.array_equal(prior['owners'], archive['owners'])):
                            raise ValueError('Paired acquisition pilots must have identical poses and owners')
                        prior_contributions = prior['contributions'][rows]
            total = contributions.sum(axis=0)
            fractions = np.divide(contributions, total, out=np.zeros_like(contributions), where=total > 0)
            closest = np.linalg.norm(xyz[:, group_a, None]-xyz[:, None, group_b], axis=-1).min(axis=(1, 2))
            features = chart.features(xyz)
            duplicate = np.logical_or.reduce([tree.query(features, p=np.inf)[0] < 1e-8 for tree in trees])
            valid = np.flatnonzero((closest >= 1.3) & ~duplicate)
            matching = chosen if targeted_indices else np.flatnonzero(abs(minima[channel]-i) <= 1)
            if previous_pilot is not None:
                matching = np.flatnonzero((abs(minima[channel]-i) <= 1) | competing[i])
                prior_total = prior_contributions.sum(axis=0)
                changes = abs(contributions-prior_contributions)
                changes = np.divide(changes, prior_total, out=np.zeros_like(changes), where=prior_total > 0)
            for temp in matching:
                queues = [(candidates, fractions)]
                if previous_pilot is not None:
                    queues.append((change_candidates, changes))
                for queue, scores in queues:
                    queue[temp].extend((-float(scores[k, temp]), i, int(rows[k]), xyz[k],
                                        int(owners[k]), features[k])
                                       for k in valid if scores[k, temp] > 0.)
        if targeted_indices:
            temp, = chosen
            by_score = sorted(candidates[temp], key=lambda row: row[:3])
            ranked = [(temperatures[temp], 'cell_fraction', iter([row for row in by_score if row[1] == i]))
                      for i in targeted_indices]
        else:
            ranked = [(temperatures[i], 'cell_fraction', iter(sorted(candidates[i], key=lambda row: row[:3])))
                      for i in chosen]
            if previous_pilot is not None:
                ranked.extend((temperatures[i], 'relative_contribution_change',
                               iter(sorted(change_candidates[i], key=lambda row: row[:3]))) for i in chosen)
        accepted = []
        for _ in range(6//len(ranked)):
            for temperature, metric, ranked_cell in ranked:
                for negative, i, row, xyz, owner, feature in ranked_cell:
                    # Avoid spending two electronic points on nearly identical poses.
                    if any(np.linalg.norm(saved[list(permutation)]-feature) < .15
                           for saved in accepted for permutation in permutations):
                        continue
                    radius_id = f'{radii[i]:.12f}'.replace('.', 'p')
                    label = f'flux_{identity["seed"]}_{radius_id}_{row}'
                    if label in existing_ids:
                        continue
                    accepted.append(feature)
                    existing_ids.add(label)
                    jobs.append(dict(template, id=label, design_block='flux_selected', radial_index=i,
                                     contact_owner=owner, source_facet=owner, coordinates_angstrom=xyz.tolist()))
                    selected.append(dict(id=label, channel=channel_ids[channel], temperature_kelvin=temperature,
                                         surface_index=i, radius_angstrom=radii[i], archived_row=row,
                                         **{metric: -negative}))
                    break
                else:
                    if previous_pilot is not None:
                        raise ValueError(f'No novel {metric} point at {temperature:g} K for {channel_ids[channel]}')
        if not accepted:
            raise ValueError(f'No novel admissible high-flux poses for channel {channel_ids[channel]}')
        known = np.concatenate((known, accepted))
        trees = [cKDTree(known[:, permutation]) for permutation in permutations]
    out.mkdir(parents=True, exist_ok=True)
    for name in ('complex.xyzin', 'construction.json'):
        destination = out/name
        if not destination.exists():
            shutil.copyfile(parent/name, destination)
        if sha256_file(destination) != sha256_file(parent/name):
            raise ValueError('The molecular construction changed')
    electronic = out/'electronic'
    electronic.mkdir(exist_ok=True)
    source_path = parent/'electronic/request.json'
    request = dict(source, jobs=jobs, training_count=len(jobs), excluded_count=0, electronic_job_count=len(jobs),
                   geometric_selector='relative native VRC contributions near each channel bottleneck',
                   parent_request=str(source_path), parent_request_sha256=sha256_file(source_path))
    combined = dict(source, jobs=source['jobs']+jobs, training_count=source['training_count']+len(jobs),
                    electronic_job_count=len(source['jobs'])+len(jobs))
    evidence = dict(host=host, pilot_sha256=sha256_file(pilot_record), archive_sha256=archive_hashes,
                    model_sha256=sha256_file(model_path), new_training_points=len(jobs),
                    original_control_count=32, selected=selected, pilot_boundary_bottleneck=summary.get('boundary_bottleneck'))
    if focus_temperature is not None:
        evidence['focus_temperature_kelvin'] = focus_temperature
    if targeted_indices:
        evidence['target_radii_angstrom'] = [radii[i] for i in targeted_indices]
    if previous_pilot is not None:
        request['geometric_selector'] = 'balanced native VRC contribution and paired contribution-change ranks'
        evidence.update(previous_model_sha256=previous_identity['model_sha256'],
                        previous_pilot_sha256=sha256_file(previous_pilot/'summary.json'),
                        previous_archive_sha256=previous_hashes)
    for path, data in ((electronic/'request.json', request), (out/'expanded_design_request.json', combined),
                       (out/'enrichment.json', evidence)):
        if path.exists() and load(path) != data:
            raise ValueError('Immutable flux-guided acquisition changed')
        atomic_json_write(path, data, allow_nan=False)
    print(json.dumps(evidence), flush=True)


def overlap_wall(parent, model):
    """Set a short-range guard from the first two occupied construction distances."""
    from matrix_kinetics.capture_scan_patch import OverlapRepulsion

    cutoff = 1.3
    with np.load(parent/'fit_root_followed/endpoints.npz', allow_pickle=False) as data:
        train = np.setdiff1d(np.arange(len(data['ids'])), data['held'])
        xyz = data['xyz']
        energies = data['energies'][train, 0]
        distances = model.parent.chart.features(xyz).min(axis=1)
    if np.any(distances < cutoff):
        raise ValueError('The overlap guard must vanish on all archived observations')
    retained = distances[train]
    inner = retained.min()
    shell = np.isclose(retained, inner, atol=1e-6, rtol=0.)
    # Use one quarter of the first observed distance gap, as in the compact radial joins.
    width = (retained[~shell].min()-inner)/4.
    scale = float(np.median(energies[shell]))
    wall = OverlapRepulsion(cutoff, float(width), scale)
    return wall, dict(minimum_training_distance_angstrom=float(inner), nearest_geometry_count=int(shell.sum()),
                      minimum_control_distance_angstrom=float(distances[np.setdiff1d(np.arange(len(xyz)), train)].min()),
                      cutoff_angstrom=cutoff, width_angstrom=float(width), scale_hartree=scale)


def correct_continuation(case, parent, out, *, guard_overlap=False, freeze_wall_from=None,
                         project_pair_inversion=False):
    """Apply the authorized exterior join to a completed fit without refitting it."""
    from dataclasses import replace
    from matrix_core import sha256_file

    host = host_identity()
    _, model, old_path, _, _ = context(parent, case, require_force_identity=guard_overlap)
    corrected = replace(model, patches=tuple(replace(patch, radial_continuation='quintic-c2')
                                             for patch in model.patches))
    if project_pair_inversion:
        corrected = replace(corrected, parent=replace(corrected.parent, project_pair_inversion=True))
    overlap_evidence = None
    if guard_overlap:
        if not all(patch.radial_continuation == 'quintic-c2' for patch in model.patches):
            raise ValueError('Bind the overlap guard to the completed C2 PES')
        if freeze_wall_from is None:
            wall, overlap_evidence = overlap_wall(parent, model)
        else:
            _, reference_field, reference_path, _, _ = context(freeze_wall_from, case)
            wall = reference_field.overlap_repulsion
            if wall is None:
                raise ValueError('The reference PES has no overlap wall')
            with np.load(parent/'fit_root_followed/endpoints.npz', allow_pickle=False) as data:
                if np.any(model.parent.chart.features(data['xyz']) < wall.cutoff_angstrom):
                    raise ValueError('The frozen wall would change an acquired observation')
            overlap_evidence = dict(reference_model_sha256=sha256_file(reference_path),
                                    cutoff_angstrom=wall.cutoff_angstrom,
                                    scale_hartree=wall.scale_hartree,
                                    width_angstrom=wall.width_angstrom)
        corrected = replace(model, overlap_repulsion=wall)
    evidence = dict(host=host, original_model_sha256=sha256_file(old_path),
                    scientific_change='quintic C2 continuation of the scalar residual outside acquired radii')
    if project_pair_inversion:
        evidence['pair_projection'] = 'identity-and-global-inversion'
    if overlap_evidence is not None:
        evidence.update(scientific_change='C2 repulsive guard on interfragment overlaps only',
                        overlap_guard=overlap_evidence)
    return validate_completed_field(parent, out, corrected, evidence)


def validate_completed_field(parent, out, corrected, evidence):
    """Run the unchanged molecular validator against a completed interaction."""
    import os
    import subprocess
    import sys

    import matrix_kinetics
    from matrix_core import atomic_json_write, sha256_file

    completion = out/'demonstrated_scan_complete'
    completion.mkdir(parents=True, exist_ok=True)
    physical = parent/'original_validation_view'
    view = out/'original_validation_view'
    (view/'independent_capture').mkdir(parents=True, exist_ok=True)
    runtime = Path(matrix_kinetics.__file__).resolve().parent.parent
    files = ('complex.xyzin', 'construction.json', 'electronic', 'fit_root_followed', 'root_followed',
             'root_replay_request.json', 'final_stability_audit.json', 'demonstrated_procedure')
    bindings = [(out/name, parent/name) for name in files]
    bindings += [(view/'pair_runtime', runtime), (view/'pair_residual_scan_monotone', completion)]
    bindings += [(view/name, physical/name) for name in (
        'correct_pair_residual.py', 'complete_pair_scans.py', 'independent_capture/qm_observations.npz')]
    for link, source in bindings:
        if not source.exists():
            raise ValueError(f'Archived prerequisite missing: {source}')
        if not link.is_symlink():
            link.symlink_to(source, target_is_directory=source.is_dir())
        if link.resolve() != source.resolve():
            raise ValueError(f'Archived prerequisite changed: {link}')
    manifest = completion/'continuation.json'
    if manifest.exists() and load(manifest) != evidence:
        raise ValueError('The continuation must bind to the same parent fit')
    atomic_json_write(manifest, evidence, allow_nan=False)
    atomic_json_write(completion/'model.json', corrected.to_dict(), allow_nan=False)
    validator = view/'validate_corrected_pair.py'
    # Copy the validator rather than executing through a link: its reference directory is the file directory.
    if not validator.exists():
        shutil.copyfile(physical/validator.name, validator)
    if sha256_file(validator) != sha256_file(physical/validator.name):
        raise ValueError('The archived numerical validator changed')
    with (completion/'original_validation.log').open('w') as log:
        subprocess.run([sys.executable, str(validator)], cwd=view, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                                VECLIB_MAXIMUM_THREADS='1'), check=False)
    validated = load(completion/'validation.json')
    if not validated['derivative_identity_checks_pass'] or validated['model_sha256'] != sha256_file(completion/'model.json'):
        raise ValueError('Corrected surface did not pass the native conservative-force check')
    print(json.dumps(validated), flush=True)


def comparison_enclosure(case, parent, references, identity):
    """Bind the unmodified VRC grid to externally defined entrance basins."""
    from matrix_core import sha256_file
    from matrix_kinetics.vrc_enclosure import enclosed_capture_poses, capture_surface_encloses
    from matrix_kinetics.vrc_tst import PivotFacet

    binding, _, model_path, _, radii = context(parent, case, extra_radii=identity['radii_angstrom'])
    if (radii != identity['radii_angstrom'] or binding.coordinate_id != identity['coordinate_id']
            or sha256_file(model_path) != identity['model_sha256']):
        raise ValueError('Enclosure must use the exact archived surface binding')
    records = load(references)['complexes']
    poses = enclosed_capture_poses(binding, [record['rigid_xyz_angstrom'] for record in records])
    eligible = [i for i, surface in enumerate(binding.surfaces)
                if capture_surface_encloses(surface, poses)]
    if not eligible:
        raise ValueError('No surface encloses all supplied entrance basins')

    # Certify a lower domain boundary only for nested spherical unions.
    # A geometric exclusion below the first eligible surface is required.
    def fixed_pivots(surface, radius):
        return [(f.pivot_a_angstrom, f.pivot_b_angstrom) for f in surface
                if isinstance(f, PivotFacet) and not f.shape_a and not f.shape_b
                and f.radius_angstrom == radius]

    first_surface = binding.surfaces[0]
    pivots = fixed_pivots(first_surface, radii[0])
    first = eligible[0]
    certified = (first > 0 and bool(pivots) and len(pivots) == len(first_surface)
                 and eligible == list(range(first, len(radii)))
                 and all(len(surface) == len(pivots) and fixed_pivots(surface, radius) == pivots
                         for surface, radius in zip(binding.surfaces, radii, strict=True)))
    return dict(reference_sha256=sha256_file(references), reference_count=len(records),
                eligible_surfaces=eligible, first_eligible_radius_angstrom=radii[first],
                previous_excluded_radius_angstrom=radii[first-1] if first else None,
                lower_domain_boundary_certified=certified)


def compare_pilots(previous, current, out, *, tolerance=.01, focus_temperature=None,
                   enclosure_inputs=None, additional=None, check_guard=False):
    """Check changes on the same independent Sobol replicas for each PES."""
    from matrix_core import atomic_json_write

    host_identity()
    reports = [load(p/'summary.json') for p in (previous, current)]
    identity = [d['identity'] for d in reports]
    keys = ('coordinate_id', 'channel_ids', 'temperatures_kelvin', 'radii_angstrom', 'power', 'seed', 'replicates')
    if any(identity[0][key] != identity[1][key] for key in keys):
        raise ValueError('Paired comparisons require the exact same quadrature poses')
    folders = [(previous, current)]
    if additional is not None:
        added = [load(p/'summary.json')['identity'] for p in additional]
        if (any(added[0][key] != added[1][key] for key in keys)
                or any(old[key] != new[key] for old, new in zip(identity, added, strict=True)
                       for key in old.keys()-{'seed', 'replicates'})
                or added[0]['seed'] != identity[0]['seed'] + identity[0]['replicates']):
            raise ValueError('Additional scrambles must extend the same two independent paired samples')
        folders.append(additional)
    fields = [[], []]
    for i in range(len(identity[0]['radii_angstrom'])):
        replicates = [[], []]
        for before, after in folders:
            with (np.load(before/f'surface_{i:02d}.npz', allow_pickle=False) as older,
                  np.load(after/f'surface_{i:02d}.npz', allow_pickle=False) as newer):
                if (not np.array_equal(older['xyz'], newer['xyz'])
                        or not np.array_equal(older['owners'], newer['owners'])):
                    raise ValueError('A matched surface contains different poses or channel assignments')
                replicates[0].append(older['replicate_flux'])
                replicates[1].append(newer['replicate_flux'])
        for values, batches in zip(fields, replicates, strict=True):
            values.append(np.concatenate(batches, axis=0))
    fields = [np.asarray(surface_flux) for surface_flux in fields]
    enclosure = comparison_enclosure(*enclosure_inputs, identity[1]) if enclosure_inputs else None
    result = compare_replicate_fluxes(fields, identity[0], tolerance=tolerance, enclosure=enclosure,
                                      focus_temperature=focus_temperature, check_guard=check_guard)
    if additional is not None:
        result['paired_scrambles'] = int(fields[0].shape[1])
    atomic_json_write(out, result, allow_nan=False)
    print(json.dumps(result), flush=True)
    return result


def compare_replicate_fluxes(fields, identity, *, tolerance=.01, enclosure=None,
                             focus_temperature=None, check_guard=False):
    """Apply the paired 95% bound and the variational guard to integrated replicas."""
    from scipy.stats import t

    eligible = np.asarray(enclosure['eligible_surfaces'] if enclosure else range(len(fields[0])))
    minima = [eligible[field[eligible].mean(axis=1).argmin(axis=0)] for field in fields]
    rows = []
    for channel, label in enumerate(identity['channel_ids']):
        for temp, kelvin in enumerate(identity['temperatures_kelvin']):
            if focus_temperature is not None and focus_temperature != kelvin:
                continue
            old_index, new_index = (int(m[channel, temp]) for m in minima)
            left = fields[0][old_index, :, channel, temp]
            right = fields[1][new_index, :, channel, temp]
            base = left.mean()
            delta = right-left
            ci = t.ppf(.975, len(left)-1)/np.sqrt(len(left))
            new_flux = right.mean()
            nonzero = np.isfinite(base) and np.isfinite(new_flux) and base > 0 and new_flux > 0
            change = delta.mean()/base if nonzero else None
            error = abs(change)+ci*delta.std(ddof=1)/base if nonzero else None
            old_mc = ci*left.std(ddof=1)/base if nonzero else None
            new_mc = ci*right.std(ddof=1)/new_flux if nonzero else None
            rows.append(dict(channel=label, temperature_kelvin=kelvin, older_surface=old_index,
                             newer_surface=new_index, older_flux=float(base), newer_flux=float(new_flux),
                             relative_change=change, relative_paired_upper_bound=error,
                             relative_older_mc_half_width=old_mc, relative_newer_mc_half_width=new_mc,
                             flux_stable=bool(nonzero and error <= tolerance and max(old_mc, new_mc) <= tolerance)))
            if check_guard and nonzero:
                fixed = fields[1][old_index, :, channel, temp] - left
                fixed_bound = (abs(fixed.mean())+ci*fixed.std(ddof=1))/base
                minimum_relative_surface_flux = float(fields[1][eligible, :, channel, temp].mean(axis=1).min()/base)
                rows[-1].update(reference_surface_relative_paired_upper_bound=float(fixed_bound),
                                minimum_relative_surface_flux=minimum_relative_surface_flux,
                                guard_stable=bool(fixed_bound <= tolerance
                                                  and minimum_relative_surface_flux >= 1.-tolerance))
    ends = (eligible[0], eligible[-1])
    winners = [row[key] for row in rows for key in ('older_surface', 'newer_surface')]
    bracketed = all(index not in ends for index in winners)
    domain_resolved = (bracketed or bool(enclosure and enclosure['lower_domain_boundary_certified']
                                        and all(index < ends[-1] for index in winners)))
    result = dict(relative_tolerance=tolerance, items=rows, bracketed_minima=bracketed,
                  stable=bool(rows and domain_resolved and all(row['flux_stable'] for row in rows)
                              and (not check_guard or all(row.get('guard_stable', False) for row in rows))),
                  independent_quadrature_assessed=True)
    if enclosure:
        result.update(enclosure=enclosure, variational_domain_resolved=domain_resolved)
    return result


def __main__():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'parent', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--power', type=int, default=9)
    parser.add_argument('--seed', type=int, default=393616)
    parser.add_argument('--replicates', type=int, default=4)
    parser.add_argument('--extra-radii', type=float, nargs='+', default=[])
    parser.add_argument('--reuse-surfaces', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-from', type=Path)
    modes.add_argument('--correct-continuation', action='store_true')
    modes.add_argument('--guard-overlap', action='store_true')
    modes.add_argument('--compare-with', type=Path, help='previous paired pilot directory')
    modes.add_argument('--localize-from', type=Path, help='archived poses identifying the two neighborhoods')
    parser.add_argument('--focus-temperature', type=float)
    parser.add_argument('--target-radii', type=float, nargs=2, default=())
    parser.add_argument('--freeze-wall-from', type=Path)
    parser.add_argument('--append-after', type=Path)
    parser.add_argument('--previous-acquisition-pilot', type=Path)
    parser.add_argument('--original', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--enclosure-references', type=Path)
    parser.add_argument('--enclosure-field', type=Path)
    parser.add_argument('--project-pair-inversion', action='store_true')
    parser.add_argument('--additional-previous', type=Path)
    parser.add_argument('--additional-current', type=Path)
    parser.add_argument('--check-guard', action='store_true')
    args = parser.parse_args()
    if args.previous_acquisition_pilot and not args.prepare_from:
        parser.error('A previous acquisition pilot requires --prepare-from')
    if args.project_pair_inversion and not args.correct_continuation:
        parser.error('Pair inversion projection requires the continuation validation step')
    additional = None
    if args.additional_previous or args.additional_current:
        if not (args.compare_with and args.additional_previous and args.additional_current):
            parser.error('Additional scrambles require both members of the paired comparison')
        additional = (args.additional_previous.resolve(), args.additional_current.resolve())
    if args.check_guard and not args.compare_with:
        parser.error('Flux guard verification requires a paired comparison')
    enclosure = None
    if args.enclosure_references or args.enclosure_field:
        if not (args.compare_with and args.enclosure_references and args.enclosure_field):
            parser.error('Paired enclosure requires both reference geometries and the current field')
        enclosure = tuple(p.resolve() for p in (args.case, args.enclosure_field, args.enclosure_references))
    if args.localize_from:
        localized_pilot(args.case.resolve(), args.parent.resolve(), args.localize_from.resolve(),
                        args.output.resolve(), target_radii=args.target_radii, seed=args.seed)
    elif args.compare_with:
        compare_pilots(args.compare_with.resolve(), args.parent.resolve(), args.output.resolve(),
                       focus_temperature=args.focus_temperature, enclosure_inputs=enclosure,
                       additional=additional, check_guard=args.check_guard)
    elif args.correct_continuation or args.guard_overlap:
        correct_continuation(args.case.resolve(), args.parent.resolve(), args.output.resolve(),
                             guard_overlap=args.guard_overlap, freeze_wall_from=args.freeze_wall_from,
                             project_pair_inversion=args.project_pair_inversion)
    elif args.prepare_from:
        case, parent, out = (path.resolve() for path in (args.case, args.parent, args.output))
        staged = args.append_after.resolve() if args.append_after else None
        prepare_enrichment(case, parent, args.prepare_from.resolve(), out,
                           focus_temperature=args.focus_temperature, append_after=staged,
                           target_radii=args.target_radii,
                           previous_pilot=args.previous_acquisition_pilot.resolve()
                           if args.previous_acquisition_pilot else None)
        if args.original or args.reference:
            if not (args.original and args.reference):
                parser.error('Electronic acquisition requires both archived electronic and fit references')
            from enrich_demonstrated_h2s_scans import execute
            try:
                execute(case, staged or parent, out, args.original.resolve(), args.reference.resolve())
            except RuntimeError as err:
                if (str(err) != 'the unchanged original validator rejected the molecular fit; no procedure changed'
                        or not (out/'fit/demonstrated_scan_complete/validation.json').exists()):
                    raise
    else:
        pilot(args.case.resolve(), args.parent.resolve(), args.output.resolve(), power=args.power, seed=args.seed,
              replicates=args.replicates, extra_radii=args.extra_radii,
              reuse_surfaces=args.reuse_surfaces.resolve() if args.reuse_surfaces else None)


if __name__ == '__main__':
    __main__()
