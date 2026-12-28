"""Approved 28-candidate multidimensional refit with existing Hermite owners.

Original atomic background, identity/inversion projection, geometric coverage
before fitting, every active construction observation in every local fit,
and the native normalized C2 partition. No broad ScanCurve extrapolation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from two_molecular_reactions import host_identity


def run(name, output_root, execute=False):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_architect.capture_pair_seed import automatic_pair_seed
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_local_radial import SignedLocalRadialCorrection
    from matrix_kinetics.capture_pes import FragmentAngularGramChart, EnvelopedHermiteResidual
    from matrix_kinetics.capture_local_orientation import OrientationHermiteResidual
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from compare_capture_orientation_blend import candidate
    reference = Path('/Users/vincenzobarone/CodexRuns/bane-faithful-reference-20261211')
    previous = reference/name
    proof = json.loads((reference/'reference/demonstrated_replay.json').read_text())
    if not proof['passed']:raise ValueError('canonical CH3OH replay must pass')
    source = previous/'fit_root_followed/endpoints.npz'
    frozen_path = previous/'faithful_transfer_request.json'
    frozen = json.loads(frozen_path.read_text()); data = np.load(source)
    held = data['held']; train = np.setdiff1d(np.arange(len(data['xyz'])), held)
    if (sha256_file(source) != frozen['observations_sha256']
            or data['ids'][train].tolist() != frozen['training_ids']
            or data['ids'][held].tolist() != frozen['control_ids']):
        raise ValueError('frozen data or roles changed')
    reports = [json.loads((previous/f'demonstrated_procedure/physical{i}.json').read_text()) for i in range(2)]
    selected_physical = min(reports, key=lambda a:a['objective'])
    physical_path = Path(selected_physical['model_file'])
    physical = MappedExpPEGaussianModel.from_dict(json.loads(physical_path.read_text()))
    # Reuse the existing projection owner with an identically zero residual.
    # Its historical basis contributes no value or derivative to this mean.
    old_signed = Path('/Users/vincenzobarone/CodexRuns/bane-local-signed-residual-20261211')/name/'local_field.json'
    saved = SignedLocalRadialCorrection.from_dict(json.loads(old_signed.read_text()))
    mean = SignedLocalRadialCorrection(physical, saved.basis, np.zeros_like(saved.coefficients))
    construction = json.loads((previous/'construction.json').read_text())
    groups = tuple(tuple(a-1 for a in g) for g in construction['fragment_atoms'])
    if saved.basis.chart.fragment_atoms != groups:raise ValueError('zero projection adapter fragment mismatch')
    case_path = Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/(name+'.json')
    case = json.loads(case_path.read_text())
    oracle = read_oracle_sonic_contract(previous/'complex.xyzin')
    smith = read_gic_definition_from_xyzin(previous/'complex.xyzin')
    _, _, _, pair_permutations = automatic_pair_seed(construction['atoms'],
        np.array(smith.reference_coordinates_angstrom), groups, oracle.primary_topology,
        construction['electronic_pivot_seeds'], [f['charge'] for f in case['fragments']],
        radial_centers='atoms', radial_form='exppe')
    chart = FragmentAngularGramChart(groups)
    q, jac = chart.jets(data['xyz'])
    dq = np.einsum('nka,nap->nkp', data['frames'][train], jac[train])
    normalization = float(np.median((1+q[train, 0]**-.5/9.)**-4))
    envelope = EnvelopedHermiteResidual(q[train], dq, np.zeros(len(train)*6),
        np.ones(q.shape[1]), 0., normalization, reflection=(1.,)*q.shape[1],
        envelope_indices=(0,), envelope_feature_power=-4)
    target = np.column_stack((data['energies'][train, 0], data['derivatives'][train, 0]))
    target -= mean.predict_jets(data['xyz'][train], data['frames'][train])
    ref = data['xyz'][train[0]]
    extent = sum(float(np.mean(np.sum((ref[list(g)]-ref[list(g)].mean(0))**2, axis=1))) for g in groups)
    output = output_root/name; output.mkdir(parents=True, exist_ok=True)
    settings = dict(schema='matrix.vrc.authorized-covered-hermite-refit.v1', host=host,
        authorization='User approved native multidimensional Hermite refit, 28 candidates per system, fixed data/controls/gates and no QM',
        observations_sha256=sha256_file(source), frozen_roles_sha256=sha256_file(frozen_path),
        physical_field_sha256=sha256_file(physical_path), physical_attempt=selected_physical['attempt'],
        physical_optimizer_converged=selected_physical['optimizer_converged'],
        driver_sha256=sha256_file(__file__), candidate_owner_sha256=sha256_file(sys.modules[candidate.__module__].__file__),
        projection_owner_sha256=sha256_file(sys.modules[SignedLocalRadialCorrection.__module__].__file__),
        training_ids=data['ids'][train].tolist(), excluded_ids=data['ids'][held].tolist(),
        permutations=chart.feature_permutations(pair_permutations), radial_span=float(np.ptp(q[train, 0])),
        radial_width_fractions=[.015, .03, .06, .12, .25, .5, 1.], angular_widths=[.15, .3, .6, 1.2],
        regularization=1e-10, kernel='gaussian', partition='compact_c2',
        projection_stop=1+sum(map(len, groups)), radial_extent=extent,
        envelope_normalization=normalization, envelope_scale=3., envelope_power=4,
        extend_geometry_coverage=True, checkpoint_local_patches=True,
        control_geometries_used=True, control_targets_used_for_selection=False,
        deletion_rule='remove every symmetry image of one complete construction configuration',
        selection='training E/G gates then native deletion RMS score',
        energy_gate=1e-4, gradient_gate=1e-4, new_qm=0)
    settings = json.loads(json.dumps(settings)); manifest = output/'request.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:raise ValueError('frozen refit changed')
    atomic_json_write(manifest, settings, allow_nan=False)
    atomic_json_write(output/'common_field.json', mean.to_dict(), allow_nan=False)
    np.savez_compressed(output/'training.npz', q=q[train], dq=dq, target=target,
        envelope=envelope.envelope_operator(q[train], dq))
    np.savez_compressed(output/'geometry.npz', q=q)
    print(json.dumps(dict(prepared=True, case=name, candidates=28, training=len(train), excluded=len(held))), flush=True)
    if not execute:return
    tasks = [(str(output), r, a) for r in settings['radial_width_fractions'] for a in settings['angular_widths']]
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(candidate, tasks))
    atomic_json_write(output/'all_candidates.json', rows, allow_nan=False)
    admissible = [a for a in rows if a['training_passed']]
    if not admissible:
        atomic_json_write(output/'status.json', dict(completed=True, passed=False,
            reason='no training-admissible candidate; excluded labels not evaluated', candidate_count=len(rows)))
        return
    selected = min(admissible, key=lambda a:a['score'])
    record = json.loads((output/f"r{selected['radial']:g}_a{selected['angular']:g}.model.json").read_text())
    field = PairResidualInteraction(mean, chart, OrientationHermiteResidual.from_dict(record))
    wrapped = ScanCompletedPairInteraction(field, ())
    atomic_json_write(output/'model.json', wrapped.to_dict(), allow_nan=False)
    view = output/'original_validation'; view.mkdir(exist_ok=True)
    final = view/'pair_residual_scan_monotone'; final.mkdir(exist_ok=True)
    shutil.copyfile(output/'model.json', final/'model.json')
    runtime = Path(__import__('matrix_kinetics').__file__).resolve().parent.parent
    if not (view/'pair_runtime').exists():(view/'pair_runtime').symlink_to(runtime)
    obs = view/'independent_capture'; obs.mkdir(exist_ok=True)
    np.savez_compressed(obs/'qm_observations.npz', xyz_angstrom=data['xyz'], frames=data['frames'],
        observations=np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0])), held=held, ids=data['ids'])
    archive = Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
    for label in ('correct_pair_residual.py', 'complete_pair_scans.py', 'validate_corrected_pair.py'):
        shutil.copyfile(archive/label, view/label)
    with (view/'validator.log').open('w') as log:
        code = subprocess.run([sys.executable, str(view/'validate_corrected_pair.py')], cwd=view,
            stdout=log, stderr=subprocess.STDOUT).returncode
    validation = json.loads((final/'validation.json').read_text())
    atomic_json_write(output/'status.json', dict(completed=True, candidate_count=len(rows), selected=selected,
        passed=code == 0, validation=validation, junction_shape_qualification_pending=True,
        released_for_vrc_or_md=False, control_targets_used_for_selection=False, new_qm=0), allow_nan=False)
    print(json.dumps(dict(case=name, selected=selected, accuracy_pass=validation['sample_accuracy_pass'],
        validation_E=validation['validation_E'], validation_G=validation['validation_G'])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=('h2s_oh', 'syn_vinyl_alcohol_cn')); p.add_argument('output', type=Path)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args(); run(a.name, a.output.resolve(), a.execute)
