"""Diagnose capacity of every frozen native candidate; never select a field.

Controls are inspected only to determine whether the existing grid contains
any qualifying candidate. No candidate becomes an accepted scientific model.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def audit(task):
    root, saved = map(Path, task)
    from scipy.linalg import cho_factor, cho_solve
    from matrix_core import atomic_json_write
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    out = root/'capacity_audit'; path = out/saved.name
    if path.exists(): return json.loads(path.read_text())
    native = root/'native/radial_angular'
    request = json.loads((native/'request.json').read_text())
    train = np.load(native/'training.npz'); control = np.load(out/'controls.npz')
    target = train['targets'][:, 0]; q, dq = train['q'], train['dq']
    record = json.loads(saved.read_text()); best = record['best']
    training_checks = json.loads((native/'training_audit'/saved.name).read_text())
    model = EnvelopedHermiteResidual(q, dq, np.zeros(len(target)), np.array(best['lengths']),
        best['mixture'], request['envelope_normalization'], reflection=(1.,)*q.shape[1],
        envelope_indices=(0,), envelope_feature_power=-4,
        symmetry_permutations=tuple(tuple(p) for p in request['feature_permutations']))
    K = model.covariance(q, dq); scale = np.sqrt(np.maximum(np.diag(K), 1e-30))
    correlation = K/scale[:, None]/scale[None, :]
    query = model.covariance(control['q'], control['dq'])
    rows = []
    for native_row, training_row in zip(record['training_selection'], training_checks):
        if native_row['noise'] != training_row['noise']: raise ValueError('candidate audit ordering changed')
        noise = native_row['noise']
        factor = cho_factor(correlation+noise**2*np.eye(len(target)), lower=True)
        coefficient = cho_solve(factor, target/scale)/scale
        error = (query@coefficient).reshape(control['targets'].shape)+control['means']-control['targets']
        emax = float(abs(error[:, 0]).max()); gmax = float(abs(error[:, 1:]).max())
        rows.append(dict(native_row, training_pass=training_row['training_pass'],
            maximum_control_energy=emax, maximum_control_gradient=gmax,
            failed_controls=int(np.any(abs(error)>1e-4, axis=1).sum()),
            all_controls_pass=bool(max(emax, gmax)<=1e-4)))
    atomic_json_write(path, rows, allow_nan=False)
    return rows


def run(root):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    for name in ('h2s_oh', 'syn_vinyl_alcohol_cn'):
        case = root/name; out = case/'capacity_audit'; out.mkdir(exist_ok=True)
        native = case/'native/radial_angular'
        source = Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/name/'with_fixed_radial_scans/fit_root_followed/endpoints.npz'
        data = np.load(source); held = data['held']; x, f = data['xyz'][held], data['frames'][held]
        field = PairResidualInteraction.from_dict(json.loads((case/'selected/selected_parent_field.json').read_text()))
        q, jac = field.chart.jets(np.ascontiguousarray(x)); dq = np.einsum('nka,nap->nkp', f, jac)
        targets = np.column_stack((data['energies'][held, 0], data['derivatives'][held, 0]))
        np.savez_compressed(out/'controls.npz', q=q, dq=dq, targets=targets, means=field.pair.predict_jets(x, f))
        request = dict(host=host, native_request_sha256=sha256_file(native/'request.json'),
            native_arrays_sha256=sha256_file(native/'training.npz'), observation_sha256=sha256_file(source),
            diagnostic_only=True, coefficients_or_selection_changed=False, new_qm_points=0)
        manifest = out/'request.json'
        if manifest.exists() and json.loads(manifest.read_text()) != request: raise ValueError('audit bindings changed')
        atomic_json_write(manifest, request, allow_nan=False)
        files = sorted(native.glob('r*_a*_b*_m*.json'))
        if len(files) != 96: raise ValueError('complete existing grid required')
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
            rows = sum(pool.map(audit, [(str(case), str(p)) for p in files]), [])
        eligible = [r for r in rows if r['training_pass']]
        metrics = dict(candidate_count=len(rows), training_admissible_count=len(eligible),
            candidates_passing_all_controls=sum(r['all_controls_pass'] for r in rows),
            candidates_passing_training_and_controls=sum(r['all_controls_pass'] for r in eligible),
            lowest_control_maximum_error_over_admissible_candidates=min(
                max(r['maximum_control_energy'], r['maximum_control_gradient']) for r in eligible),
            fewest_failed_controls_over_admissible_candidates=min(r['failed_controls'] for r in eligible),
            diagnostic_only=True, model_selected=False, new_qm_points=0)
        atomic_json_write(out/'summary.json', dict(metrics, candidates=rows), allow_nan=False)
        print(json.dumps(dict(case=name, **metrics)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(p.parse_args().root.resolve())
