"""Read-only evidence for the frozen approved shared-baseline comparison."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def collect(root):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    rows = {}
    for name in ('h2s_oh', 'syn_vinyl_alcohol_cn'):
        out = root/name
        source = Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/name/'with_fixed_radial_scans'
        data = np.load(source/'fit_root_followed/endpoints.npz')
        x, frames, held = data['xyz'], data['frames'], data['held']
        train = np.setdiff1d(np.arange(len(x)), held)
        y = np.column_stack((data['energies'][:, 0], data['derivatives'][:, 0]))
        baseline = ScanCompletedPairInteraction.from_dict(json.loads((out/'baseline/model.json').read_text()))
        shared = baseline.parent.pair
        means = {'physical': shared.parent.predict_jets(x, frames), 'shared_radial': shared.predict_jets(x, frames)}
        stage = {}
        for label, prediction in means.items():
            error = prediction-y
            stage[label] = {split: dict(energy_rms=float(np.sqrt(np.mean(error[idx, 0]**2))),
                energy_max=float(abs(error[idx, 0]).max()),
                gradient_rms=float(np.sqrt(np.mean(error[idx, 1:]**2))),
                gradient_max=float(abs(error[idx, 1:]).max())) for split, idx in (('training', train), ('controls', held))}
        contributions = []
        for ref, window in zip(shared.references, shared.windows):
            a, b = ref['pivot_atoms']; radius = np.linalg.norm(x[:, b]-x[:, a], axis=1)
            delta, radial = window.correction(np.c_[radius, np.zeros(len(x))])
            lo, hi = ref['curve']['radii'][0], ref['curve']['radii'][-1]
            core = (radius >= lo)&(radius <= hi)
            active = (radius > lo-window.transition_width)&(radius < hi+window.transition_width)
            rows_by_region = {}
            for region, indices in (('interpolated', np.flatnonzero(core)),
                                    ('taper_extrapolation', np.flatnonzero(active & ~core))):
                rows_by_region[region] = dict(count=len(indices), maximum_unweighted_correction=
                    float(abs(delta[indices]).max()) if len(indices) else 0.,
                    maximum_unweighted_radial_derivative=float(abs(radial[indices, 0]).max()) if len(indices) else 0.)
            contributions.append(dict(pivot_atoms=ref['pivot_atoms'], **rows_by_region))
        result = dict(stages=stage, radial_reference_regions=contributions,
            implementation_checks=json.loads((out/'baseline/checks.json').read_text()),
            baseline_sha256=sha256_file(out/'baseline/model.json'))
        for label, path in (('pipeline', out/'pipeline_status.json'),
                            ('selection', out/'selected/selection.json'),
                            ('final_validation', out/'selected/final_scan_complete/validation.json')):
            if path.exists(): result[label] = json.loads(path.read_text())
        rows[name] = result
    runtime = root/'runtime/src'
    owners = [runtime/'matrix_kinetics'/name for name in (
        'capture_shared_radial.py', 'capture_pair_field.py', 'capture_scan_patch.py', 'capture_pes.py')]
    owners += [root/'drivers'/name for name in (
        'build_shared_radial_capture.py', 'fit_radial_angular_capture.py',
        'audit_gram_training_candidates.py', 'select_admissible_gram_capture.py',
        'complete_demonstrated_scan_fit.py', 'compare_radial_gram_capture.py')]
    atomic_json_write(root/'evidence.json', dict(host=host, new_qm_points=0, cases=rows,
        implementation_sha256={str(p.relative_to(root)): sha256_file(p) for p in owners}), allow_nan=False)
    print(json.dumps({name: row['stages'] for name, row in rows.items()}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    collect(p.parse_args().root.resolve())
