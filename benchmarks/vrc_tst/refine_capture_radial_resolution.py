"""Approved finite radial-grid extension, reusing every existing candidate.

Only radial fractions .015, .03 and .06 are added. All native covariance,
coefficient, training-admissibility and deletion-score operations are reused.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import numpy as np
from two_molecular_reactions import host_identity


def run_case(name, previous, output):
    host = host_identity()
    from scipy.linalg import cho_factor, cho_solve
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pair_fit import select_training_admissible_candidate
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    from fit_radial_angular_capture import radial_band
    from audit_gram_training_candidates import audit_candidate
    from compare_radial_gram_capture import run as validate
    source = Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/name/'with_fixed_radial_scans'
    case = source.parent.parent/(name+'.json')
    old = previous/name/'native/radial_angular'; out = output/name/'radial_angular'
    out.mkdir(parents=True, exist_ok=True)
    request = json.loads((old/'request.json').read_text())
    if request['radial_width_fractions'] != [.12, .25, .5, 1.]:
        raise ValueError('the approved original four radial resolutions are required')
    if sha256_file(source/'fit_root_followed/endpoints.npz') != request['observations_sha256']:
        raise ValueError('electronic observations changed')
    for path in [old/'training.npz', *sorted(old.glob('r*_a*_b*_m*.json'))]:
        target = out/path.name
        if target.exists() and sha256_file(target) != sha256_file(path):
            raise ValueError('preserved original candidate or arrays changed')
        if not target.exists(): shutil.copyfile(path, target)
    audit_dir = out/'training_audit'; audit_dir.mkdir(exist_ok=True)
    for path in sorted((old/'training_audit').glob('r*_a*_b*_m*.json')):
        target = audit_dir/path.name
        if target.exists() and sha256_file(target) != sha256_file(path):
            raise ValueError('preserved original training audit changed')
        if not target.exists(): shutil.copyfile(path, target)
    request['radial_width_fractions'] = [.015, .03, .06, .12, .25, .5, 1.]
    path = out/'request.json'
    if path.exists() and json.loads(path.read_text()) != request: raise ValueError('frozen extended grid changed')
    atomic_json_write(path, request, allow_nan=False)
    manifest = dict(host=host, authorization='User explicitly approved only radial fractions .015, .03, .06',
        original_request_sha256=sha256_file(old/'request.json'),
        training_arrays_sha256=sha256_file(out/'training.npz'),
        original_candidates_reused=384, new_candidates=288, new_qm_points=0,
        excluded_targets_used_for_selection=False, driver_sha256=sha256_file(__file__))
    atomic_json_write(out.parent/'extension.json', manifest, allow_nan=False)
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        list(pool.map(radial_band, [(str(out), w) for w in (.015, .03, .06)]))
    files = sorted(out.glob('r*_a*_b*_m*.json'))
    if len(files) != 168: raise ValueError('the complete authorized 672-candidate grid is required')
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = sum(pool.map(audit_candidate, [(str(out), str(p)) for p in files]), [])
    rows.sort(key=lambda r: (r['radial_width_fraction'],r['angular_width'],r['partner_width_ratio'],r['mixture'],r['noise']))
    selected = select_training_admissible_candidate(rows)
    atomic_json_write(audit_dir/'summary.json', dict(candidate_count=len(rows),
        training_qualified_count=sum(r['training_pass'] for r in rows), candidates=rows,
        excluded_targets_used=False), allow_nan=False)
    atomic_json_write(out.parent/'selection.json', dict(selected=selected, candidate_count=len(rows),
        original_candidates_reused=384, new_candidates=288, excluded_targets_used=False), allow_nan=False)
    # Selection is frozen before computing any excluded E/G prediction.
    data = np.load(out/'training.npz'); q, dq, target = data['q'],data['dq'],data['targets'][:,0]
    na, nb = request['fragment_sizes']; a = selected['angular_width']
    lengths = np.r_[selected['radial_width_fraction']*request['radial_training_span'],
        np.full(na,a), np.full(nb,a*selected['partner_width_ratio']), np.full(na*nb,a)]
    model = EnvelopedHermiteResidual(q,dq,np.zeros(len(target)),lengths,selected['mixture'],
        request['envelope_normalization'], reflection=(1.,)*q.shape[1], envelope_indices=(0,),
        envelope_feature_power=-4,symmetry_permutations=tuple(tuple(p) for p in request['feature_permutations']))
    K = model.covariance(q,dq); scale = np.sqrt(np.maximum(np.diag(K),1e-30))
    factor = cho_factor(K/scale[:,None]/scale[None,:]+selected['noise']**2*np.eye(len(target)),lower=True)
    model.coefficients = cho_solve(factor,target/scale)/scale
    error = K@model.coefficients-target
    if abs(error).max()>1e-4: raise ValueError('selected candidate failed native training replay')
    template = PairResidualInteraction.from_dict(json.loads((previous/name/'selected/selected_parent_field.json').read_text()))
    field = PairResidualInteraction(template.pair,template.chart,model)
    parent = out.parent/'selected_parent_field.json'; atomic_json_write(parent,field.to_dict(),allow_nan=False)
    print(json.dumps(dict(case=name, selected=selected, training_replay_max=float(abs(error).max()))),flush=True)
    try:
        validate(case,source,previous/name/'baseline/model.json',out.parent/'validated',
                 previous/'reference_regression/pair_residual_scan_monotone/validation.json', selected_field=parent)
        status = dict(completed=True, passed=True)
    except RuntimeError as exc:
        status = dict(completed=True, passed=False, error=str(exc))
    atomic_json_write(out.parent/'status.json',status,allow_nan=False)
    print(json.dumps(dict(case=name,**status)),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('previous',type=Path); p.add_argument('output',type=Path); a = p.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda name:run_case(name,a.previous.resolve(),a.output.resolve()),
                      ('h2s_oh','syn_vinyl_alcohol_cn')))
