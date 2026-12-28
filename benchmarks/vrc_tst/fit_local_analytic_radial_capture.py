"""Execute the explicitly approved orientation-local analytic radial fit."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from two_molecular_reactions import host_identity


def run(name, source, template_path, reference_validation, output, *, prepare_only=False):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_shared_radial import SharedRadialInteraction
    from matrix_kinetics.capture_local_orientation import gram_orientation_points
    from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction, fit_local_radial_coefficients
    from matrix_kinetics.capture_radial_linear import fit_radial_then_intermediate
    import matrix_kinetics.capture_local_radial as owner
    import matrix_kinetics.capture_radial_linear as radial_owner
    proof = json.loads(reference_validation.read_text())
    if (proof['potential_id'] != '4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6'
            or not proof['sample_accuracy_pass'] or not proof['derivative_identity_checks_pass']):
        raise ValueError('passing original methanol reference required')
    datafile = source/'fit_root_followed/endpoints.npz'; data = np.load(datafile)
    held = data['held']; train = np.setdiff1d(np.arange(len(data['xyz'])), held)
    expected = (415, 9) if name == 'h2s_oh' else (392, 32)
    if (len(train), len(held)) != expected:
        raise ValueError('frozen construction/control counts changed')
    template = PairResidualInteraction.from_dict(json.loads(template_path.read_text()))
    mapped = template.pair
    while not isinstance(mapped, MappedExpPEGaussianModel):
        if isinstance(mapped, (ScanCompletedPairInteraction, SharedRadialInteraction)):
            mapped = mapped.parent
        elif isinstance(mapped, PairResidualInteraction):
            mapped = mapped.pair
        else:
            raise ValueError('the frozen mapped physical field is required')
    chart = template.chart; groups = chart.fragment_atoms
    atom_permutations = []
    na, nb = map(len, groups)
    for p in template.residual.symmetry_permutations:
        mapping = np.arange(len(mapped.atoms))
        mapping[list(groups[0])] = np.asarray(groups[0])[np.asarray(p[1:1+na])-1]
        mapping[list(groups[1])] = np.asarray(groups[1])[np.asarray(p[1+na:1+na+nb])-1-na]
        atom_permutations.append(tuple(map(int, mapping)))
    xyz = np.ascontiguousarray(data['xyz']); frames = data['frames']
    q, jac = chart.jets(xyz); dq = np.einsum('nka,nap->nkp', frames, jac)
    extent = sum(float(np.mean(np.sum((xyz[0, list(g)]-xyz[0, list(g)].mean(0))**2, axis=1))) for g in groups)
    augmented = np.concatenate([xyz[train][:, p] for p in atom_permutations])
    aq = chart.features(augmented)
    angular, _ = gram_orientation_points(aq, np.empty((len(aq), 0, aq.shape[1])), np.ones(aq.shape[1]), 1+na+nb, extent)
    selected_indices = []
    if name == 'h2s_oh':
        previous = Path('/Users/vincenzobarone/CodexRuns/bane-h2s-local-orientation-20261211/coverage_extension/extended_parent.json')
        old = PairResidualInteraction.from_dict(json.loads(previous.read_text())).residual
        centers = old.surface.centers.copy(); widths = old.surface.widths.copy()
        for center in centers:
            distances = np.linalg.norm(angular-center, axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] > 1e-12:
                raise ValueError('saved center is not an augmented construction orientation')
            selected_indices.append(nearest)
    else:
        previous = None; selected_indices = [0]
        distance = np.linalg.norm(angular-angular[0], axis=1)
        while distance.max() > .15/2:
            i = int(np.argmax(distance)); selected_indices.append(i)
            distance = np.minimum(distance, np.linalg.norm(angular-angular[i], axis=1))
        centers = angular[selected_indices]
        distance = np.linalg.norm(angular[:, None]-centers[None], axis=2)
        widths = np.maximum(.15, np.sort(distance, axis=0)[1]*(1+1e-8))
        controls = np.concatenate([xyz[held][:, p] for p in atom_permutations])
        cq = chart.features(controls)
        ca, _ = gram_orientation_points(cq, np.empty((len(cq), 0, cq.shape[1])), np.ones(cq.shape[1]), 1+na+nb, extent)
        ratio = (np.linalg.norm(ca[:, None]-centers[None], axis=2)/widths[None]).min(1)
        widths *= max(1., 2*float(ratio.max()))
    construction = json.loads((source/'construction.json').read_text())
    contacts = {int(c['facet_index']): c for c in construction['attachment_records']}
    pivots = []
    for index in selected_indices:
        original = int(train[index % len(train)])
        endpoints = contacts[int(data['owners'][original])]['endpoints']
        if any(e['kind'] != 'ATOM' for e in endpoints):
            raise ValueError('the declared molecular examples have atomic attachment pivots')
        inverse = np.argsort(atom_permutations[index//len(train)])
        pivots.append([int(inverse[int(e['identifier'])-1]) for e in endpoints])
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(schema='matrix.vrc.authorized-local-analytic-radial-fit.v1', host=host,
        authorization='User explicitly approved the local analytic exp/4/6 protocol, 2026-12-11',
        observations_sha256=sha256_file(datafile), template_sha256=sha256_file(template_path),
        reference_validation_sha256=sha256_file(reference_validation), driver_sha256=sha256_file(__file__),
        local_owner_sha256=sha256_file(owner.__file__), radial_owner_sha256=sha256_file(radial_owner.__file__),
        construction_ids=data['ids'][train].tolist(), excluded_ids=data['ids'][held].tolist(),
        centers=centers.tolist(), widths=widths.tolist(), pivots=pivots,
        center_augmented_indices=selected_indices, atom_permutations=[list(p) for p in atom_permutations],
        gaussian_parameters_frozen=True, controls_used_as_fit_labels=False,
        controls_used_for_geometric_coverage=True, radial_form='exp-4-6', partition='gaussian',
        energy_gate=1e-4, gradient_gate=1e-4, new_qm=0,
        existing_h2s_geometry_sha256=None if previous is None else sha256_file(previous))
    manifest = output/'request.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError('frozen local analytic protocol changed')
    atomic_json_write(manifest, settings, allow_nan=False)
    if prepare_only:
        print(json.dumps(dict(prepared=True, case=name, local_centers=len(centers),
                              training_count=len(train), control_count=len(held),
                              physical_component_id=mapped.potential_id)), flush=True)
        return
    radial_report = output/'radial_report.json'
    truth = np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0]))
    if not radial_report.exists():
        lines = json.loads((source/'demonstrated_scan_complete/request.json').read_text())['training_lines']
        indices = np.unique(np.concatenate(lines))
        if np.intersect1d(indices, held).size:
            raise ValueError('excluded geometry entered the radial stage')
        positions = {int(index): i for i, index in enumerate(train)}
        checkpoint = output/'radial_checkpoint.json'
        resume = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
        def save(record):
            atomic_json_write(checkpoint, record, allow_nan=False)
        print(json.dumps(dict(stage='native_radial_exponent', case=name, local_centers=len(centers))), flush=True)
        _, report = fit_radial_then_intermediate(mapped, xyz[train], frames[train], truth[train],
            radial_indices=[positions[int(i)] for i in indices], source_roles=['qm_training']*len(train),
            checkpoint=save, resume=resume)
        atomic_json_write(radial_report, report, allow_nan=False)
    exponent = json.loads(radial_report.read_text())['exponent_per_angstrom']
    record = mapped.to_dict(); record['model']['epsilon_hartree'] = [0.]*len(record['model']['epsilon_hartree'])
    gaussian = MappedExpPEGaussianModel.from_dict(record)
    model_path = output/'local_field.json'
    if not model_path.exists():
        field = LocalAnalyticRadialInteraction(gaussian, chart, centers, widths, np.asarray(pivots),
            exponent, np.zeros((len(centers), 3)), tuple(atom_permutations), extent)
        print(json.dumps(dict(stage='joint_positive_local_coefficients', parameters=field.coefficients.size)), flush=True)
        field, report = fit_local_radial_coefficients(field, xyz[train], frames[train], truth[train],
            source_roles=['qm_training']*len(train))
        atomic_json_write(model_path, field.to_dict(), allow_nan=False)
        atomic_json_write(output/'coefficient_fit.json', report, allow_nan=False)
    field = LocalAnalyticRadialInteraction.from_dict(json.loads(model_path.read_text()))
    validate_existing(source, output)


def validate_existing(source, output):
    """Replay the original checks from saved coefficients, with no fitting."""
    host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction, SignedLocalRadialCorrection
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    source_path = source/'fit_root_followed/endpoints.npz'
    request = json.loads((output/'request.json').read_text())
    if request['observations_sha256'] != sha256_file(source_path):
        raise ValueError('frozen electronic observations changed')
    data = np.load(source_path); xyz = np.ascontiguousarray(data['xyz'])
    frames, held = data['frames'], data['held']
    truth = np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0]))
    record = json.loads((output/'local_field.json').read_text())
    cls = SignedLocalRadialCorrection if record.get('schema') == 'matrix.bane.signed_local_radial_correction.v1' else LocalAnalyticRadialInteraction
    field = cls.from_dict(record)
    chart = field.chart
    q, jac = chart.jets(xyz[:1]); directions = np.einsum('nka,nap->nkp', frames[:1], jac)
    # The original validator's empty wrappers add no numerical correction.
    # Keep one full directional block: JSON cannot preserve the feature
    # dimension of an empty (1,0,D) directions array.
    zero = EnvelopedHermiteResidual(q, directions, np.zeros(1+directions.shape[1]), np.ones(q.shape[1]),
        0., 1., reflection=(1.,)*q.shape[1], envelope_indices=(0,), envelope_feature_power=-4)
    wrapper = ScanCompletedPairInteraction(PairResidualInteraction(field, chart, zero), ())
    view = output/'original_validation_checked'; view.mkdir(exist_ok=True)
    final = view/'pair_residual_scan_monotone'; final.mkdir(exist_ok=True)
    atomic_json_write(final/'model.json', wrapper.to_dict(), allow_nan=False)
    ScanCompletedPairInteraction.from_dict(json.loads((final/'model.json').read_text()))
    runtime = Path(__import__('matrix_kinetics').__file__).resolve().parent.parent
    if not (view/'pair_runtime').exists():
        (view/'pair_runtime').symlink_to(runtime)
    obs = view/'independent_capture'; obs.mkdir(exist_ok=True)
    np.savez_compressed(obs/'qm_observations.npz', xyz_angstrom=xyz, frames=frames,
        observations=truth, held=held, ids=data['ids'])
    old = Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
    for file in ('correct_pair_residual.py', 'complete_pair_scans.py', 'validate_corrected_pair.py'):
        shutil.copyfile(old/file, view/file)
    with (view/'validation.log').open('w') as log:
        code = subprocess.run([sys.executable, str(view/'validate_corrected_pair.py')], cwd=view,
            stdout=log, stderr=subprocess.STDOUT).returncode
    report = json.loads((final/'validation.json').read_text())
    converged = json.loads((output/'coefficient_fit.json').read_text())['converged']
    atomic_json_write(output/'status.json', dict(completed=True, passed=bool(code==0 and converged),
        coefficient_solver_converged=converged, validation_exit_code=code,
        training_E=report['training_E'], training_G=report['training_G'],
        validation_E=report['validation_E'], validation_G=report['validation_G'],
        derivative_checks_pass=report['derivative_identity_checks_pass'], released_for_vrc_or_md=False), allow_nan=False)
    print((output/'status.json').read_text(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=('h2s_oh', 'syn_vinyl_alcohol_cn'))
    for name in ('source', 'template_path', 'reference_validation', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--validate-existing', action='store_true')
    a = p.parse_args()
    if a.validate_existing:
        validate_existing(a.source.resolve(), a.output.resolve())
    else:
        run(a.name, *(getattr(a, name).resolve() for name in
            ('source', 'template_path', 'reference_validation', 'output')), prepare_only=a.prepare_only)
