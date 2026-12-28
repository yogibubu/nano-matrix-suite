"""Audit the native Gram grid against the unchanged training tolerances.

Replays saved candidates' coefficient solves only. Native deletion scores
are read unchanged. No excluded observation or new model selection is used.
"""
import argparse,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def audit_candidate(task):
    out,saved=map(Path,task)
    from scipy.linalg import cho_factor,cho_solve
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    from matrix_core import atomic_json_write
    request=json.loads((out/'request.json').read_text());record=json.loads(saved.read_text())
    target_path=out/'training_audit'/saved.name
    if target_path.exists():return json.loads(target_path.read_text())
    data=np.load(out/'training.npz');q,dq,target=data['q'],data['dq'],data['targets'][:,0]
    best=record['best'];dimension=q.shape[1]
    model=EnvelopedHermiteResidual(q,dq,np.zeros(len(target)),np.array(best['lengths']),
        best['mixture'],request['envelope_normalization'],reflection=(1.,)*dimension,
        envelope_indices=(0,),envelope_feature_power=-4,
        symmetry_permutations=tuple(tuple(p) for p in request['feature_permutations']))
    covariance=model.covariance(q,dq);scale=np.sqrt(np.maximum(np.diag(covariance),1.e-30))
    correlation=covariance/scale[:,None]/scale[None,:]
    rows=[]
    for row in record['training_selection']:
        noise=row['noise']
        factor=cho_factor(correlation+noise**2*np.eye(len(target)),lower=True)
        coefficients=cho_solve(factor,target/scale)/scale
        error=(covariance@coefficients-target).reshape(len(q),-1)
        report=dict(row,training_energy_max=float(abs(error[:,0]).max()),
            training_gradient_max=float(abs(error[:,1:]).max()),
            training_pass=bool(abs(error).max()<=1.e-4))
        if noise==best['noise']:
            report['saved_coefficients_reproduced']=bool(np.array_equal(coefficients,np.array(best['coefficients'])))
            if not np.allclose(coefficients,best['coefficients'],atol=1.e-12,rtol=1.e-12):
                raise ValueError('native saved coefficient replay differs')
        rows.append(report)
    atomic_json_write(target_path,rows,allow_nan=False)
    return rows


def run(root):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    out=root/'radial_angular';audit_dir=out/'training_audit';audit_dir.mkdir(exist_ok=True)
    request=dict(native_request_sha256=sha256_file(out/'request.json'),
        training_arrays_sha256=sha256_file(out/'training.npz'),auditor_sha256=sha256_file(__file__),
        energy_gate_hartree=1.e-4,gradient_gate_au=1.e-4,excluded_targets_used=False,
        action='diagnose native training-gate compliance; no model chosen or controls evaluated')
    saved_request=audit_dir/'request.json'
    if saved_request.exists() and json.loads(saved_request.read_text())!=request:raise ValueError('training audit inputs changed')
    atomic_json_write(saved_request,request,allow_nan=False)
    files=sorted(out.glob('r*_a*_b*_m*.json'))
    grid=json.loads((out/'request.json').read_text())
    expected=len(grid['radial_width_fractions'])*len(grid['angular_widths'])*len(grid['partner_width_ratios'])*len(grid['mixtures'])
    if len(files)!=expected:raise ValueError('complete native grid required before audit')
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        blocks=list(pool.map(audit_candidate,[(str(out),str(p)) for p in files]))
    rows=sum(blocks,[]);qualified=[row for row in rows if row['training_pass']]
    summary=dict(schema='matrix.capture.gram-training-gate-audit.v1',host=host,
        candidate_count=len(rows),training_qualified_count=len(qualified),
        best_native_score_among_training_qualified=min((r['score'] for r in qualified),default=None),
        candidates=rows,excluded_targets_used=False,production_model_selected=False)
    atomic_json_write(audit_dir/'summary.json',summary,allow_nan=False)
    print(json.dumps({k:v for k,v in summary.items() if k!='candidates'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    run(p.parse_args().root.resolve())
