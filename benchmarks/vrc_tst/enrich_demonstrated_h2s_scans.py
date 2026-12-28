"""One fixed radial enrichment of the demonstrated H2S + OH transfer."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from two_molecular_reactions import host_identity


def load(path):
    return json.loads(Path(path).read_text())


def prepare(case, parent, out):
    from matrix_core import atomic_json_write, sha256_file

    host = host_identity()
    source_path = parent/'electronic/request.json'
    source = load(source_path)
    validation = load(parent/'demonstrated_scan_complete/validation.json')
    if validation['sample_accuracy_pass'] or not validation['derivative_identity_checks_pass']:
        raise ValueError('This enrichment requires the demonstrated accuracy failure with valid force identities')
    training_count = source['training_count']
    if source['excluded_count'] != 32 or training_count < 392 or (training_count-392) % 16:
        raise ValueError('Expected the original controls and consecutive fixed radial batches')
    if sha256_file(case) != source['case_sha256']:
        raise ValueError('Molecular inputs differ from the original transfer')
    for path, digest in source['implementation_sha256'].items():
        if sha256_file(path) != digest:
            raise ValueError('Original electronic owner changed')
    case_record = load(case)
    if case_record['id'] != 'h2s_oh':
        raise ValueError('Only the H2S + OH enrichment is authorized')
    group_a, group_b = (np.array(g)-1 for g in load(parent/'construction.json')['fragment_atoms'])
    left, right = case_record['reference_atoms_zero_based']
    nodes = np.asarray(source['radial_nodes_angstrom'])
    used = {j['source_training_id'] for j in source['jobs']
            if j.get('design_block') == 'fixed_orientation_radial'}
    if len(used) != 2+(training_count-392)//4 or len(nodes) != 5:
        raise ValueError('The retained rays do not match the fixed five-node batches')
    prior = np.array([j['coordinates_angstrom'] for j in source['jobs'] if j['role'] != 'separated_fragment'])
    regions = sorted({j['contact_owner'] for j in source['jobs'] if j['role'] == 'training'})
    jobs, rays = [], []
    for region in regions:
        candidates = sorted((j for j in source['jobs'] if j['role'] == 'training'
            and j.get('design_block') == 'radial' and j.get('radial_index') == 0
            and j['contact_owner'] == region and j['id'] not in used), key=lambda j:j['id'])
        acquired = 0
        for anchor in candidates:
            x = np.asarray(anchor['coordinates_angstrom'])
            direction = x[right]-x[left]
            radius = np.linalg.norm(direction)
            if not np.isclose(radius, nodes[0], atol=1e-8, rtol=0.):
                raise ValueError('Original node-zero geometry changed')
            points = np.broadcast_to(x, (len(nodes), *x.shape)).copy()
            points[:, group_b] += (nodes-radius)[:, None, None]*(direction/radius)[None, None, :]
            closest = np.linalg.norm(points[:, group_a, None, :]-points[:, None, group_b, :],
                                     axis=-1).min(axis=(1, 2))
            if np.any(closest < 1.3):
                continue
            # Reuse the anchor; exclude any Cartesian duplicate of a stored or proposed point.
            if any(np.any(np.max(abs(prior-y), axis=(1, 2)) <= 1e-10) for y in points[1:]):
                continue
            rays.append(dict(region=region, anchor=anchor['id'], nodes_angstrom=nodes.tolist(),
                             minimum_pair_distances_angstrom=closest.tolist()))
            jobs.extend(dict(anchor, id=f'enriched_{anchor["id"]}_node{k}',
                             design_block='fixed_orientation_radial', radial_index=k,
                             coordinates_angstrom=y.tolist(), source_training_id=anchor['id'])
                        for k, y in enumerate(points[1:], 1))
            prior = np.concatenate((prior, points[1:]))
            acquired += 1
            if acquired == 2:
                break
        if acquired != 2:
            raise ValueError('Insufficient unused admissible anchors in a contact region')
    if len(rays) != 4 or len(jobs) != 16:
        raise ValueError('The finite enrichment must add four rays and sixteen new points')
    out.mkdir(parents=True, exist_ok=True)
    for name in ('complex.xyzin', 'construction.json'):
        target = out/name
        if not target.exists():
            shutil.copyfile(parent/name, target)
        if sha256_file(target) != sha256_file(parent/name):
            raise ValueError('Frozen molecular construction changed')
    work = out/'electronic'
    work.mkdir(exist_ok=True)
    combined = dict(source, jobs=source['jobs']+jobs, training_count=training_count+16,
                    electronic_job_count=len(source['jobs'])+16)
    request = dict(source, jobs=jobs, training_count=16, excluded_count=0, electronic_job_count=16,
                   geometric_selector='next two admissible fixed-orientation rays per contact region',
                   parent_request=str(source_path), parent_request_sha256=sha256_file(source_path))
    manifest = dict(host=host, original_training_count=392, original_control_count=32,
                    parent_training_count=training_count,
                    new_training_points=16, rays=rays, controls_unchanged=True,
                    radial_nodes_unchanged=True, automatic_budget_expansion=False)
    if training_count == 392:
        manifest.pop('parent_training_count')
    for path, record in ((work/'request.json', request), (out/'expanded_design_request.json', combined),
                         (out/'enrichment.json', manifest)):
        if path.exists() and load(path) != record:
            raise ValueError(f'Immutable enrichment changed: {path}')
        atomic_json_write(path, record, allow_nan=False)
    print(json.dumps(manifest), flush=True)


def prepare_targeted(case, parent, out):
    """Fill uncovered retained orientations using only saved training deletion errors."""
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction

    host = host_identity()
    source_path = parent/'electronic/request.json'
    source = load(source_path)
    validation = load(parent/'demonstrated_scan_complete/validation.json')
    if validation['sample_accuracy_pass'] or not validation['derivative_identity_checks_pass']:
        raise ValueError('Targeted enrichment requires a failed independent accuracy check and valid forces')
    if source['excluded_count'] != 32 or sha256_file(case) != source['case_sha256']:
        raise ValueError('Keep the original molecular inputs and 32 excluded controls')
    case_record = load(case)
    if case_record['id'] not in {'h2s_oh', 'syn_vinyl_alcohol_cn'}:
        raise ValueError('Targeted enrichment is authorized for H2S + OH and syn-vinyl alcohol + CN')
    data_path = parent/'fit_root_followed/endpoints.npz'
    with np.load(data_path, allow_pickle=False) as data:
        ids = data['ids']
        held = data['held']
        train = np.setdiff1d(np.arange(len(ids)), held)
    if len(train) != source['training_count'] or len(held) != 32:
        raise ValueError('Electronic request and staged split disagree')
    params = parent/'demonstrated_procedure'
    fit_request = load(params/'request.json')
    if (fit_request['source_sha256'] != sha256_file(data_path)
            or fit_request['training_ids'] != ids[train].tolist()
            or fit_request['control_ids'] != ids[held].tolist()):
        raise ValueError('The selected kernel does not bind to this frozen split')
    best = load(params/'parent_report.json')['selected']
    loo_path = params/(best['name']+'.npz')
    with np.load(loo_path) as saved:
        loo = np.asarray(saved['loo'])
    if loo.shape != (len(train), 6) or not np.isfinite(loo).all():
        raise ValueError('Expected training-only whole-geometry deletion residuals')
    scores = dict(zip(ids[train].tolist(), np.linalg.norm(loo/1e-4, axis=1), strict=True))
    model_path = parent/'demonstrated_scan_complete/model.json'
    fitted = ScanCompletedPairInteraction.from_dict(load(model_path))
    group_a, group_b = (np.array(g)-1 for g in load(parent/'construction.json')['fragment_atoms'])
    left, right = case_record['reference_atoms_zero_based']
    nodes = np.asarray(source['radial_nodes_angstrom'])
    if len(nodes) != 5:
        raise ValueError('Keep the original five radial nodes')
    used = {j['source_training_id'] for j in source['jobs']
            if j.get('design_block') == 'fixed_orientation_radial'}

    def normalized_distance(xyz):
        distances = []
        for patch in fitted.patches:
            q = patch.chart.features(xyz)
            lo, hi = patch.electronic.record['radii'][0], patch.electronic.record['radii'][-1]
            inside = (q[:, 0] > lo-patch.transition_width) & (q[:, 0] < hi+patch.transition_width)
            distances.append(np.where(inside, np.linalg.norm(q[:, 1:], axis=1)/patch.support, np.inf))
        return np.min(distances, axis=0)

    retained = [j for j in source['jobs'] if j['role'] == 'training']
    prior_xyz = np.array([j['coordinates_angstrom'] for j in source['jobs']
                          if j['role'] != 'separated_fragment'])
    prior_features = fitted.parent.chart.features(prior_xyz)
    permutations = fitted.parent.residual.symmetry_permutations
    if not permutations:
        permutations = (tuple(range(prior_features.shape[1])),)

    def equivalent(feature, known):
        return any(np.any(np.max(abs(known[:, permutation]-feature), axis=1) < 1e-8)
                   for permutation in permutations)

    jobs, rays = [], []
    regions = sorted({j['contact_owner'] for j in retained})
    for region in regions:
        choices = []
        for job in retained:
            if (job['contact_owner'] != region or job['id'] in used
                    or job.get('design_block') != 'radial'):
                continue
            x = np.asarray(job['coordinates_angstrom'])
            direction = x[right]-x[left]
            radius = np.linalg.norm(direction)
            match = np.flatnonzero(abs(radius-nodes)<1e-8)
            if len(match) != 1:
                raise ValueError('Native radial training anchor is not on its declared shell')
            points = np.broadcast_to(x, (len(nodes), *x.shape)).copy()
            points[:, group_b] += (nodes-radius)[:, None, None]*(direction/radius)[None, None, :]
            closest = np.linalg.norm(points[:, group_a, None, :]-points[:, None, group_b, :],
                                     axis=-1).min(axis=(1, 2))
            if np.any(closest < 1.3):
                continue
            coverage = normalized_distance(points)
            origin = int(match[0])
            if not np.isfinite(coverage[origin]) or coverage[origin] < 1.:
                continue
            new_indices = [k for k in range(len(nodes)) if k != origin]
            features = fitted.parent.chart.features(points)
            if any(equivalent(features[k], prior_features) for k in new_indices):
                continue
            rank = (scores[job['id']], float(coverage[origin]))
            choices.append((rank, job, points, new_indices, features, coverage))
        choices.sort(key=lambda item:(-item[0][0], -item[0][1], item[1]['id']))
        added = 0
        for rank, anchor, points, new_indices, features, coverage in choices:
            if any(equivalent(features[k], prior_features) for k in new_indices):
                continue
            prior_features = np.concatenate((prior_features, features[new_indices]))
            rays.append(dict(region=region, anchor=anchor['id'], reused_node=int(anchor['radial_index']),
                             training_deletion_norm=rank[0], anchor_relative_patch_distance=rank[1],
                             previously_covered_nodes=int(np.count_nonzero(coverage < 1.))))
            jobs.extend(dict(anchor, id=f'targeted_{anchor["id"]}_node{k}',
                             design_block='fixed_orientation_radial', radial_index=k,
                             coordinates_angstrom=points[k].tolist(), source_training_id=anchor['id'])
                        for k in new_indices)
            added += 1
            if added == 2:
                break
        if added != 2:
            raise ValueError(f'No two distinct uncovered rays remain for region {region}')
    if len(jobs) != 16:
        raise ValueError('This batch must add four rays and sixteen new points')
    out.mkdir(parents=True, exist_ok=True)
    for name in ('complex.xyzin', 'construction.json'):
        target = out/name
        if not target.exists():
            shutil.copyfile(parent/name, target)
        if sha256_file(target) != sha256_file(parent/name):
            raise ValueError('Frozen molecular construction changed')
    work = out/'electronic'
    work.mkdir(exist_ok=True)
    request = dict(source, jobs=jobs, training_count=16, excluded_count=0, electronic_job_count=16,
                   geometric_selector='uncovered training rays ranked by original whole-geometry deletion error',
                   parent_request=str(source_path), parent_request_sha256=sha256_file(source_path))
    combined = dict(source, jobs=source['jobs']+jobs, training_count=len(train)+16,
                    electronic_job_count=len(source['jobs'])+16)
    manifest = dict(host=host, new_training_points=16, original_control_count=32,
                    parent_training_count=len(train), rays=rays, controls_unchanged=True,
                    radial_nodes_unchanged=True, parent_model_sha256=sha256_file(model_path),
                    training_deletion_sha256=sha256_file(loo_path), automatic_budget_expansion=False)
    for path, record in ((work/'request.json', request), (out/'expanded_design_request.json', combined),
                         (out/'enrichment.json', manifest)):
        if path.exists() and load(path) != record:
            raise ValueError(f'Immutable targeted enrichment changed: {path}')
        atomic_json_write(path, record, allow_nan=False)
    print(json.dumps(manifest), flush=True)


def load_training_deletions(parent, source):
    """Read the whole-configuration deletion residuals of the frozen training set."""
    from matrix_core import sha256_file

    data_path = parent/'fit_root_followed/endpoints.npz'
    profile = parent/'demonstrated_procedure'
    request = load(profile/'request.json')
    with np.load(data_path, allow_pickle=False) as data:
        ids = data['ids']
        held = data['held']
        train = np.setdiff1d(np.arange(len(ids)), held)
        xyz = data['xyz'][train]
    if (request['source_sha256'] != sha256_file(data_path)
            or request['training_ids'] != ids[train].tolist()
            or request['control_ids'] != ids[held].tolist()
            or len(train) != source['training_count'] or len(held) != 32):
        raise ValueError('Saved fit and acquisition do not bind to the frozen training split')
    best = load(profile/'parent_report.json')['selected']
    loo_path = profile/(best['name']+'.npz')
    with np.load(loo_path, allow_pickle=False) as saved:
        loo = saved['loo']
    if loo.shape != (len(train), 6) or not np.isfinite(loo).all():
        raise ValueError('Expected training-only deletion errors for complete geometries')
    return ids[train], xyz, np.linalg.norm(loo/1e-4, axis=1), sha256_file(loo_path)


def estimate_scan_risk(xyz, norm, nodes, left, right, candidates, orientation, images):
    """Estimate each new ray's largest shell-local training deletion error."""
    from scipy.spatial.distance import cdist

    radii = np.linalg.norm(xyz[:, right]-xyz[:, left], axis=1)
    orientations = orientation(xyz)
    risk = []
    for node in nodes:
        shell = np.flatnonzero(np.isclose(radii, node, atol=1e-8, rtol=0))
        if len(shell) < 6:
            raise ValueError('Each native shell needs six training neighbours')
        vectors = images(orientations[shell])
        distance = cdist(candidates.reshape(-1, 6), vectors).reshape(len(candidates), len(shell), -1).min(axis=2)
        nearest = np.argsort(distance, axis=1, kind='stable')[:, :6]
        risk.append(norm[shell][nearest].mean(axis=1))
    return np.column_stack(risk)


def contact_scan_limits(anchors, axis, radius, group_a, group_b, reference_radii):
    """Keep the entire ray outside the original interfragment overlap boundary."""
    pair = anchors[:, None, group_b]-anchors[:, group_a, None]
    axial = np.einsum('nabi,ni->nab', pair, axis)
    perpendicular = (pair**2).sum(axis=-1)-axial**2
    intersect = perpendicular < 1.3**2
    far_edge = radius[:, None, None]-axial+np.sqrt(np.maximum(0., 1.3**2-perpendicular))
    safe = np.max(np.where(intersect, far_edge, -np.inf), axis=(1, 2))
    return np.maximum(np.minimum(radius, reference_radii), safe+1e-8)


def prepare_fresh_scans(case, parent, out, *, risk_priority=False, mixed=False, replace_failed=None):
    """Acquire all five nodes of each new, geometrically uncovered orientation."""
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction, body_pose
    from scipy.spatial import cKDTree
    from two_molecular_reactions import prepare_electronic_plan

    host = host_identity()
    source_path = parent/'electronic/request.json'
    source = load(source_path)
    validation = load(parent/'demonstrated_scan_complete/validation.json')
    if validation['sample_accuracy_pass'] or not validation['derivative_identity_checks_pass']:
        raise ValueError('Fresh scans require a failed independent accuracy check and valid forces')
    case_record = load(case)
    if (case_record['id'] != 'h2s_oh' or source['excluded_count'] != 32
            or source['case_sha256'] != sha256_file(case)):
        raise ValueError('Keep the original H2S inputs and 32 excluded controls')

    completion = parent/'demonstrated_scan_complete'
    model_path = completion/'model.json'
    bindings = load(completion/'request.json')
    model = ScanCompletedPairInteraction.from_dict(load(model_path))
    group_a, group_b = (np.array(group) for group in bindings['fragment_atoms'])
    left, right = case_record['reference_atoms_zero_based']
    if (left, right) != (bindings['frame_atoms'][0], group_b[0]):
        raise ValueError('The native body frame does not bind to the radial coordinate')
    nodes = np.asarray(source['radial_nodes_angstrom'])
    if len(nodes) != 5:
        raise ValueError('Keep the original five radial nodes')
    training = [job for job in source['jobs'] if job['role'] == 'training']
    prior = [job for job in source['jobs'] if job['role'] != 'separated_fragment']
    if len(training) != source['training_count'] or len(prior)-len(training) != 32:
        raise ValueError('Frozen electronic roles disagree with their counts')

    # Use the existing proposal generator without launching its electronic plan.
    design = out.parent/'fresh_geometry_pool'
    design.mkdir(parents=True, exist_ok=True)
    for name in ('complex.xyzin', 'construction.json'):
        for target in (out/name, design/name):
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(parent/name, target)
            if sha256_file(target) != sha256_file(parent/name):
                raise ValueError('Frozen molecular construction changed')
    prepare_electronic_plan(case, design, training_multiplier=16)
    pool_path = design/'electronic/request.json'
    pool = load(pool_path)
    if pool['radial_nodes_angstrom'] != nodes.tolist():
        raise ValueError('The geometric proposal pool changed the radial nodes')
    from matrix_architect.capture_refit import fixed_inverse_power_radii
    from scipy.spatial.distance import cdist

    proposals = sorted((job for job in pool['jobs'] if job['role'] == 'training'
                        and (job['design_block'] == 'radial'
                             or (mixed and job['design_block'] == 'contact' and job['radial_index'] == 0))),
                       key=lambda job: job['id'])
    anchors = np.asarray([job['coordinates_angstrom'] for job in proposals])
    delta = anchors[:, right]-anchors[:, left]
    radius = np.linalg.norm(delta, axis=1)
    is_contact = np.array([job['design_block'] == 'contact' for job in proposals])
    radial_index = np.array([job['radial_index'] for job in proposals])
    if not np.allclose(radius[~is_contact], nodes[radial_index[~is_contact]], rtol=0, atol=1e-8):
        raise ValueError('Native geometric proposals do not lie on their declared shells')
    axis = delta/radius[:, None]

    def orientation(xyz):
        pose = body_pose(np.asarray(xyz), tuple(bindings['frame_atoms']), tuple(group_b))
        return np.stack((pose[:, :3]/np.linalg.norm(pose[:, :3], axis=1)[:, None], pose[:, 3:]), axis=1)

    operations = np.asarray(bindings['operations'])
    retained = orientation([job['coordinates_angstrom'] for job in training])
    candidate = orientation(anchors)

    def images(values):
        return np.einsum('nva,sab->nsva', values, operations).reshape(-1, 6)

    regions = sorted({job['contact_owner'] for job in training})
    owners = np.asarray([job['contact_owner'] for job in proposals])
    grids = np.broadcast_to(nodes, (len(radius), len(nodes))).copy()
    priority = np.ones(len(candidate))
    shell_risk = np.zeros_like(grids)
    admissible_grid = np.ones(len(candidate), bool)
    if risk_priority:
        ids, training_xyz, norm, deletion_sha256 = load_training_deletions(parent, source)
        shell_risk[~is_contact] = estimate_scan_risk(training_xyz, norm, nodes, left, right,
                                                   candidate[~is_contact], orientation, images)
        priority = shell_risk.max(axis=1)
    if mixed:
        # Keep the contact design balanced with long-range acquisition.
        training_owners = {job['id']: job['contact_owner'] for job in training}
        training_radii = np.linalg.norm(training_xyz[:, right]-training_xyz[:, left], axis=1)
        contact_data = np.char.startswith(ids, 'training_contact_00_') | np.char.startswith(ids, 'fresh_training_contact_00_')
        shortest = contact_data & (training_radii < nodes[0])
        for region in regions:
            trial = np.flatnonzero(is_contact & (owners == region))
            nearby = np.flatnonzero(shortest & [training_owners[i] == region for i in ids])
            if len(nearby) == 0:
                raise ValueError('Each contact region needs short-range construction poses')
            vectors = images(orientation(training_xyz[nearby]))
            distance = cdist(candidate[trial].reshape(-1, 6), vectors)
            distance = distance.reshape(len(trial), len(nearby), -1).min(axis=2)
            nearest = nearby[np.argsort(distance, axis=1, kind='stable')[:, :6]]
            priority[trial] = norm[nearest].mean(axis=1)
            lower = contact_scan_limits(anchors[trial], axis[trial], radius[trial], group_a, group_b,
                                        np.median(training_radii[nearest], axis=1))
            for index, inner in zip(trial, lower, strict=True):
                if inner < nodes[0]:
                    grids[index] = fixed_inverse_power_radii(float(inner), float(nodes[-2]), power=4)
                else:
                    admissible_grid[index] = False

    points = np.broadcast_to(anchors[:, None], (len(anchors), len(nodes), *anchors.shape[1:])).copy()
    shifts = (grids-radius[:, None])[..., None]*axis[:, None]
    points[:, :, group_b] += shifts[:, :, None, :]
    closest = np.linalg.norm(points[:, :, group_a, None]-points[:, :, None, group_b],
                             axis=-1).min(axis=(2, 3))
    allowed = admissible_grid & np.all(closest >= 1.3, axis=1)
    trial = np.flatnonzero(allowed)
    poses = points[trial].reshape(-1, *anchors.shape[1:])
    covered = np.zeros(len(poses), bool)
    for patch in model.patches:
        q = patch.chart.features(poses)
        lo, hi = patch.electronic.record['radii'][0], patch.electronic.record['radii'][-1]
        covered |= ((q[:, 0] > lo-patch.transition_width) & (q[:, 0] < hi+patch.transition_width)
                    & (np.linalg.norm(q[:, 1:], axis=1) < patch.support))
    covered_nodes = np.zeros(len(candidate), int)
    covered_nodes[trial] = covered.reshape(-1, len(nodes)).sum(axis=1)
    # A contact scan must start outside the previous supports, even if its outer
    # part overlaps a previously fitted radial patch.
    required_uncovered = np.where(is_contact[trial], covered.reshape(-1, len(nodes))[:, 0],
                                  covered_nodes[trial] > 0)
    allowed[trial] &= ~required_uncovered

    distance = cKDTree(images(retained)).query(candidate.reshape(-1, 6))[0]
    allowed &= distance > 1e-8
    # Archived controls enter only this exact-duplicate exclusion.
    known = model.parent.chart.features(np.asarray([job['coordinates_angstrom'] for job in prior]))
    permutations = model.parent.residual.symmetry_permutations or (tuple(range(known.shape[1])),)
    trees = [cKDTree(known[:, permutation]) for permutation in permutations]
    trial = np.flatnonzero(allowed)
    trial_features = model.parent.chart.features(points[trial].reshape(-1, *anchors.shape[1:]))
    duplicates = np.logical_or.reduce([tree.query(trial_features, p=np.inf)[0] < 1e-8 for tree in trees])
    allowed[trial] &= ~duplicates.reshape(-1, len(nodes)).any(axis=1)

    if not np.any(allowed):
        raise ValueError('No fresh admissible uncovered orientation in the frozen Sobol pool')
    jobs, rays = [], []
    slots = [(contact, region) for contact in ((True, False)*3 if mixed else (False,)*6)
             for region in regions]
    reused, rejected_ray = [], None
    if replace_failed is not None:
        failed_request = load(replace_failed/'electronic/request.json')
        failed_manifest = load(replace_failed/'enrichment.json')
        if (failed_request['parent_request_sha256'] != sha256_file(source_path)
                or failed_manifest['parent_model_sha256'] != sha256_file(model_path)
                or failed_manifest['training_deletion_sha256'] != deletion_sha256):
            raise ValueError('Replacement must use the same parent and training deletion errors')
        old_results = replace_failed/'electronic/results'
        missing = [job for job in failed_request['jobs'] if not (old_results/job['id']/'result.json').is_file()]
        if len(missing) != 1 or len(failed_request['jobs']) != 60:
            raise ValueError('Only the authorized single failed node may be replaced')
        rejected_ray = missing[0]['source_training_id']
        rays = [ray for ray in failed_manifest['rays'] if ray['orientation_id'] != rejected_ray]
        discarded, = [ray for ray in failed_manifest['rays'] if ray['orientation_id'] == rejected_ray]
        reused = [job for job in failed_request['jobs'] if job['source_training_id'] != rejected_ray]
        if len(reused) != 55 or len(rays) != 11 or 'contact_training_deletion_risk' not in discarded:
            raise ValueError('Replacement must retain eleven complete scans and replace one contact scan')
        jobs.extend(reused)
        proposal_index = {job['id']: index for index, job in enumerate(proposals)}
        fixed = [proposal_index[ray['proposal_id']] for ray in rays]
        failed = proposal_index[discarded['proposal_id']]
        separation = cKDTree(images(candidate[fixed])).query(candidate.reshape(-1, 6))[0]
        distance = np.minimum(distance, separation)
        rejected_distance = cKDTree(images(candidate[failed:failed+1])).query(candidate.reshape(-1, 6))[0]
        allowed &= (distance > 1e-8) & (rejected_distance > 1e-8)
        slots = [(True, discarded['region'])]
    for contact, region in slots:
        eligible = np.flatnonzero(allowed & (owners == region) & (is_contact == contact))
        if len(eligible) == 0:
            raise ValueError(f'Fresh uncovered Sobol orientations exhausted in region {region}')
        index = eligible[np.argmax(priority[eligible]*distance[eligible])]
        proposal = proposals[index]
        ray_id = f'fresh_{proposal["id"]}'
        rays.append(dict(region=region, orientation_id=ray_id, proposal_id=proposal['id'],
                         minimum_angular_chord=float(distance[index]),
                         angular_nodes_already_covered=int(covered_nodes[index]),
                         minimum_pair_distances_angstrom=closest[index].tolist()))
        if contact:
            rays[-1].update(radial_nodes_angstrom=grids[index].tolist(),
                            contact_training_deletion_risk=float(priority[index]),
                            priority_score=float(priority[index]*distance[index]))
        elif risk_priority:
            rays[-1].update(training_deletion_risk_by_node=shell_risk[index].tolist(),
                            priority_score=float(priority[index]*distance[index]))
        jobs.extend(dict(proposal, id=f'{ray_id}_node{k}', design_block='fixed_orientation_radial',
                         source_training_id=ray_id, radial_index=k, coordinates_angstrom=xyz.tolist())
                    for k, xyz in enumerate(points[index]))
        separation = cKDTree(images(candidate[index:index+1])).query(candidate.reshape(-1, 6))[0]
        distance = np.minimum(distance, separation)
        allowed &= distance > 1e-8

    work = out/'electronic'
    work.mkdir(exist_ok=True)
    selector = 'fresh native Sobol orientations outside all C2 patches; symmetry-aware maximin spacing'
    if risk_priority:
        selector = 'fresh uncovered Sobol rays ranked by maximum shell-local training deletion risk times angular spacing'
    if mixed:
        selector = 'balanced short contact and entrance scans ranked by training deletion risk times angular spacing'
    request = dict(source, jobs=jobs, training_count=len(jobs), excluded_count=0,
                   electronic_job_count=len(jobs), geometric_selector=selector,
                   parent_request=str(source_path), parent_request_sha256=sha256_file(source_path))
    combined = dict(source, jobs=source['jobs']+jobs, training_count=len(training)+len(jobs),
                    electronic_job_count=len(source['jobs'])+len(jobs))
    manifest = dict(host=host, selector=selector, parent_training_count=len(training),
                    original_control_count=32, new_training_points=len(jobs),
                    controls_unchanged=True, radial_nodes_angstrom=nodes.tolist(),
                    rays=rays, parent_model_sha256=sha256_file(model_path),
                    geometry_pool_sha256=sha256_file(pool_path))
    if risk_priority:
        manifest['training_deletion_sha256'] = deletion_sha256
    if replace_failed is not None:
        manifest.update(replaced_orientation_id=rejected_ray, failed_request=str(replace_failed/'electronic/request.json'),
                        failed_request_sha256=sha256_file(replace_failed/'electronic/request.json'),
                        reused_electronic_points=len(reused), new_electronic_points=len(jobs)-len(reused))
        for job in reused:
            original = replace_failed/'electronic/results'/job['id']
            target = work/'results'/job['id']
            target.mkdir(parents=True, exist_ok=True)
            if load(original/'result.json')['input'] != job:
                raise ValueError('Reused electronic point does not match the authorized input')
            for name in ('input.json', 'reference.chk', 'result.json'):
                if not (target/name).exists():
                    shutil.copyfile(original/name, target/name)
                if sha256_file(target/name) != sha256_file(original/name):
                    raise ValueError('Reused electronic checkpoint changed')
    for path, record in ((work/'request.json', request), (out/'expanded_design_request.json', combined),
                         (out/'enrichment.json', manifest)):
        if path.exists() and load(path) != record:
            raise ValueError(f'Immutable fresh scan enrichment changed: {path}')
        atomic_json_write(path, record, allow_nan=False)
    print(json.dumps(manifest), flush=True)


def prepare_angular(case, parent, out):
    """Continue the original frozen Sobol prefixes across all radial and contact shells."""
    from matrix_core import atomic_json_write, sha256_file
    from two_molecular_reactions import prepare_electronic_plan

    host = host_identity()
    validation = load(parent/'demonstrated_scan_complete/validation.json')
    if validation['sample_accuracy_pass'] or not validation['derivative_identity_checks_pass']:
        raise ValueError('Angular enrichment requires the demonstrated accuracy failure')
    source_path = parent/'electronic/request.json'
    source = load(source_path)
    training_count = source['training_count']
    vinyl_alcohol = load(case)['id'] == 'syn_vinyl_alcohol_cn'
    if vinyl_alcohol:
        if source['excluded_count'] != 32 or sha256_file(case) != source['case_sha256']:
            raise ValueError('Keep the original vinyl alcohol inputs and 32 excluded controls')
        native_training = sum(job['role'] == 'training' and job.get('design_block') in ('radial', 'contact')
                              for job in source['jobs'])
        old_multiplier, remainder = divmod(native_training, 128)
        if old_multiplier < 3 or remainder:
            raise ValueError('Expected complete original Sobol blocks for vinyl alcohol')
    else:
        if source['excluded_count'] != 32 or training_count < 408 or (training_count-408) % 128:
            raise ValueError('Expected the original controls, six rays and complete Sobol prefix blocks')
        old_multiplier = (training_count-24)//128
    new_multiplier = old_multiplier+1
    design = out/'geometry_only'
    design.mkdir(parents=True, exist_ok=True)
    for name in ('complex.xyzin', 'construction.json'):
        for target in (out/name, design/name):
            if not target.exists():
                shutil.copyfile(parent/name, target)
            if sha256_file(target) != sha256_file(parent/name):
                raise ValueError('Frozen molecular construction changed')
    prepare_electronic_plan(case, design, training_multiplier=new_multiplier)
    expanded = load(design/'electronic/request.json')
    prior = {j['id']:j for j in source['jobs']}
    complete_ids = set()
    jobs = []
    for job in expanded['jobs']:
        if job['id'] in prior:
            if job != prior[job['id']]:
                raise ValueError(f'Native Sobol prefix changed: {job["id"]}')
            complete_ids.add(job['id'])
        else:
            jobs.append(job)
    remaining = [prior[k] for k in set(prior)-complete_ids]
    supplemental_types = {'fixed_orientation_radial', 'flux_selected'} if vinyl_alcohol else {'fixed_orientation_radial'}
    if (len(jobs) != 128 or any(j['role'] != 'training' for j in jobs)
            or (not vinyl_alcohol and len(remaining) != 24)
            or any(j['role'] != 'training' or j.get('design_block') not in supplemental_types for j in remaining)):
        raise ValueError('Expanded geometry set must preserve the original jobs and supplemental training geometries')
    xyz = np.array([j['coordinates_angstrom'] for j in source['jobs'] if j['role'] != 'separated_fragment'])
    for job in jobs:
        pose = np.asarray(job['coordinates_angstrom'])
        if np.any(np.max(abs(xyz-pose), axis=(1, 2)) <= 1e-10):
            raise ValueError('Native supplement contains an already acquired geometry')
        xyz = np.concatenate((xyz, pose[None]))
    work = out/'electronic'
    work.mkdir(exist_ok=True)
    common = dict(geometric_selector=f'unchanged native Sobol prefixes extended from multiplier {old_multiplier} to {new_multiplier}',
                  parent_request=str(source_path), parent_request_sha256=sha256_file(source_path))
    request = dict(source, **common, jobs=jobs, training_count=128, excluded_count=0, electronic_job_count=128)
    combined = dict(source, jobs=source['jobs']+jobs, training_count=training_count+128,
                    electronic_job_count=len(source['jobs'])+128)
    manifest = dict(host=host, selector=common['geometric_selector'], parent_training_count=training_count,
                    new_training_points=128, all_six_c2_rays_preserved=True,
                    radial_nodes_unchanged=True, controls_unchanged=True, automatic_budget_expansion=False)
    for path, record in ((work/'request.json', request), (out/'expanded_design_request.json', combined),
                         (out/'enrichment.json', manifest)):
        if path.exists() and load(path) != record:
            raise ValueError(f'Immutable enrichment changed: {path}')
        atomic_json_write(path, record, allow_nan=False)
    print(json.dumps(manifest), flush=True)


def launch(plan, authorization, log, *, runtime=None):
    """Run a native KeyMaker plan for this exact frozen batch."""
    from matrix_core import (authorize_calculation_launch, write_calculation_authorization_bundle,
                             CALCULATION_AUTHORIZATION_BUNDLE_ENV)
    receipt = authorize_calculation_launch(plan, approved_plan_sha256=plan.sha256,
        authorized_by='user: procedi con H2S + OH; se non converge si aumenta il numero di punti')
    bundle = write_calculation_authorization_bundle(authorization, plan, receipt)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    env[CALCULATION_AUTHORIZATION_BUNDLE_ENV] = str(bundle)
    if runtime:
        env['PYTHONPATH'] = str(runtime)
    with log.open('a') as stream:
        return subprocess.run(plan.command, cwd=plan.workdir, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode


def verify_original_observations(parent, target, added=16):
    """Match original configurations by stable ID after the native staging step."""
    original = np.load(parent/'fit_root_followed/endpoints.npz', allow_pickle=False)
    expanded = np.load(target/'fit_root_followed/endpoints.npz', allow_pickle=False)
    lookup = {name: i for i, name in enumerate(expanded['ids'])}
    indices = [lookup[name] for name in original['ids']]
    if len(lookup) != len(expanded['ids']) or len(lookup)-len(indices) != added:
        raise ValueError('The staged set does not match the authorized number of new configurations')
    for key in ('xyz', 'energies', 'gradients', 'frames', 'derivatives'):
        if not np.array_equal(original[key], expanded[key][indices]):
            raise ValueError(f'Original electronic observations changed during staging: {key}')
    if original['ids'][original['held']].tolist() != expanded['ids'][expanded['held']].tolist():
        raise ValueError('The original set of control geometry IDs changed')


def execute(case, parent, out, original, reference):
    from matrix_core import CalculationLaunchPlan, CalculationResources, atomic_json_write, sha256_file
    from matrix_gui.calculation_gateway import prepare_gateway_command
    from complete_molecular_supplement import assemble
    from replay_molecular_roots import prepare as prepare_roots, point
    from audit_molecular_root_stability import run as audit
    from run_approved_demonstrated_fit import run as fit

    host = host_identity()
    work = out/'electronic'
    request = load(work/'request.json')
    jobs = len(request['jobs'])
    for path, digest in request['implementation_sha256'].items():
        if sha256_file(path) != digest:
            raise ValueError('Original electronic owner changed')
    driver = Path(next(p for p in request['implementation_sha256'] if Path(p).name == 'acquire_electronic_points.py'))
    plan = prepare_gateway_command(protocol='surface.scan.v1',
        command=(sys.executable, str(driver), str(work/'request.json')), backend='original PySCF MC-PDFT E/G',
        input_path=work/'request.json', resources=CalculationResources(1,1,8.,concurrent_jobs=16 if jobs == 128 else 8),
        host=host['fqdn'], workdir=work).launch_plan
    atomic_json_write(work/'launch_plan.json', plan.to_dict(), allow_nan=False)
    runtime = Path(next(p for p in request['implementation_sha256'] if p.endswith('/mcpdft_points.py'))).parent.parent
    if launch(plan, work/'authorization.json', work/'acquisition.log', runtime=runtime):
        raise RuntimeError('Electronic acquisition stopped; the fixed request and checkpoints are preserved')
    print(f'Acquired {jobs} original-method E/G packets', flush=True)
    prepare_roots(case, out, fragment_reference_root=original, workers=16 if jobs == 128 else 8, threads=1)
    replay = CalculationLaunchPlan.from_dict(load(out/'root_replay_plan.json'))
    launch(replay, out/'root_replay_authorization.json', out/'root_replay.log')
    root_request = load(out/'root_replay_request.json')
    for job in root_request['jobs']:
        if not (out/'root_followed'/job['id']/'result.json').exists():
            point((job, str(out), root_request['host'], 1))
    audit(out)
    print('All new electronic roots and forces qualified', flush=True)
    target = out/'fit'
    assemble(case, parent, out, target, variants=('grouped',))
    verify_original_observations(parent, target, jobs)
    checkpoint = target/'fit_root_followed/grouped/physical_checkpoint.json'
    if not checkpoint.exists():
        shutil.copyfile(parent/'fit_root_followed/grouped/physical_checkpoint.json', checkpoint)
    profile = target/'demonstrated_procedure'
    profile.mkdir(exist_ok=True)
    for i in range(2):
        label = f'physical{i}_checkpoint.json'
        if not (profile/label).exists():
            shutil.copyfile(parent/'demonstrated_procedure'/label, profile/label)
    permits = reference.parent/'bane-demonstrated-procedure-20261211'
    fit(case, target, reference, permits/'methanol_verbatim/demonstrated_replay.json',
        permits/'methanol_generic_bindings/report.json')


def scan_coverage(root):
    """Report which validation geometries are inside acquired local scan support."""
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction

    data = np.load(root/'fit_root_followed/endpoints.npz', allow_pickle=False)
    fitted = ScanCompletedPairInteraction.from_dict(load(root/'demonstrated_scan_complete/model.json'))
    xyz = data['xyz'][data['held']]
    covered = np.zeros(len(xyz), dtype=bool)
    for patch in fitted.patches:
        q = patch.chart.features(xyz)
        lo, hi = patch.electronic.record['radii'][0], patch.electronic.record['radii'][-1]
        covered |= ((q[:, 0] > lo-patch.transition_width)
                    & (q[:, 0] < hi+patch.transition_width)
                    & (np.linalg.norm(q[:, 1:], axis=1) < patch.support))
    return dict(acquired_rays=len({tuple(patch.training_indices) for patch in fitted.patches}),
                controls_in_local_support=int(covered.sum()), control_count=len(covered))



def angular_rounds(case, parent, out, original, reference, max_rounds, *, targeted=False, fresh=False, risk_priority=False, mixed=False):
    """Validate each enrichment with the unchanged independent acceptance checks."""
    from matrix_core import atomic_json_write, sha256_file

    host = host_identity()
    if max_rounds < 1:
        raise ValueError('A positive finite angular batch budget is required')
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(host=host, initial_parent=str(parent),
                    initial_electronic_request_sha256=sha256_file(parent/'electronic/request.json'),
                    max_rounds=max_rounds, points_per_round=60 if fresh else 16 if targeted else 128,
                    selection=('balanced contact and entrance scans ranked by training deletion risk'
                               if mixed else 'fresh Sobol rays ranked by training deletion risk and angular spacing'
                               if risk_priority else 'fresh symmetry-aware maximin Sobol rays' if fresh else
                               'uncovered training rays ranked by native deletion errors' if targeted
                               else 'next native training Sobol prefix; no excluded data used'),
                    scan_completion='original automatic C2 completion and curve selection')
    manifest = out/'controller_inputs.json'
    if manifest.exists() and load(manifest) != identity:
        raise ValueError('Angular controller inputs or finite budget changed')
    atomic_json_write(manifest, identity, allow_nan=False)
    history = []
    for index in range(max_rounds+1):
        validation_path = parent/'demonstrated_scan_complete/validation.json'
        validation = load(validation_path)
        history.append(dict(path=str(parent), training_count=validation['training_count'],
                            control_count=validation['validation_count'],
                            energy_error=validation['validation_E'],
                            projected_gradient_error=validation['validation_G'],
                            failed_control_count=len(validation['failed_validation']),
                            sample_accuracy_pass=validation['sample_accuracy_pass'],
                            derivative_identity_checks_pass=validation['derivative_identity_checks_pass'],
                            local_support=scan_coverage(parent) if validation['derivative_identity_checks_pass'] else None))
        if not validation['derivative_identity_checks_pass']:
            status = 'derivative_check_failed'
        elif validation['sample_accuracy_pass']:
            status = 'original_independent_checks_passed'
        elif index == max_rounds:
            status = 'finite_batch_budget_exhausted'
        else:
            status = ('continuing_fresh_scans' if fresh else 'continuing_targeted_scans'
                      if targeted else 'continuing_original_sobol_prefix')
        atomic_json_write(out/'controller_status.json', dict(status=status, rounds=history), allow_nan=False)
        print(json.dumps(dict(status=status, **history[-1])), flush=True)
        if not status.startswith('continuing_'):
            return
        batch = out/f'round_{index+1:02d}'
        if fresh:
            prepare_fresh_scans(case, parent, batch, risk_priority=risk_priority, mixed=mixed)
        else:
            (prepare_targeted if targeted else prepare_angular)(case, parent, batch)
        target = batch/'fit'
        completed = target/'demonstrated_scan_complete/validation.json'
        if not completed.exists():
            try:
                execute(case, parent, batch, original, reference)
            except RuntimeError as exc:
                # The unmodified original validator returns 1 for an accuracy failure.
                if (str(exc) != 'the unchanged original validator rejected the molecular fit; no procedure changed'
                        or not completed.is_file()):
                    raise
        parent = target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case','parent','output','original','reference'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--angular', action='store_true')
    modes.add_argument('--fresh-scans', action='store_true')
    modes.add_argument('--risk-priority', action='store_true')
    modes.add_argument('--contact-and-entrance', action='store_true')
    parser.add_argument('--max-angular-rounds', type=int)
    parser.add_argument('--replace-failed-batch', type=Path)
    modes.add_argument('--targeted', action='store_true')
    args = parser.parse_args()
    case, parent, out, original, reference = (getattr(args, key).resolve()
                                                for key in ('case','parent','output','original','reference'))
    risk_priority = args.risk_priority or args.contact_and_entrance
    fresh = args.fresh_scans or risk_priority
    if args.replace_failed_batch and (not args.contact_and_entrance or args.max_angular_rounds is not None):
        parser.error('A replacement requires one contact-and-entrance batch')
    if args.max_angular_rounds is not None:
        if not (args.angular or args.targeted or fresh) or args.prepare_only:
            parser.error('Automatic rounds require an angular enrichment mode')
        angular_rounds(case, parent, out, original, reference, args.max_angular_rounds,
                       targeted=args.targeted, fresh=fresh, risk_priority=risk_priority, mixed=args.contact_and_entrance)
    else:
        if fresh:
            prepare_fresh_scans(case, parent, out, risk_priority=risk_priority, mixed=args.contact_and_entrance,
                                replace_failed=args.replace_failed_batch.resolve() if args.replace_failed_batch else None)
        else:
            operation = prepare_targeted if args.targeted else prepare_angular if args.angular else prepare
            operation(case, parent, out)
        if not args.prepare_only:
            execute(case, parent, out, original, reference)
