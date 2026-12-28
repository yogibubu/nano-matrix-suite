"""Complete the existing finite root replay and saved-data fits on MAC-STUDIO.

No acquisition plan is expanded. Failed same-geometry jobs resume their saved
checkpoints with the unchanged native root and force criteria, at most twice.
"""
import argparse
import json
from pathlib import Path
import time
from two_molecular_reactions import host_identity


def _fit_variant(task):
    from fit_saved_molecular_field import fit
    case,root,variant=task
    for inverse in (False,True):
        fit(case,root,variant=variant,inverse=inverse)
    return variant


def finish(case, root, *, timeout=3600, fit_workers=1):
    from matrix_core import atomic_json_write, sha256_file
    from resume_molecular_root import resume
    from fit_molecular_capture import stage
    host_identity()
    request_path=root/'root_replay_request.json'
    digest=sha256_file(request_path)
    request=json.loads(request_path.read_text())
    started=time.monotonic()
    while True:
        if sha256_file(request_path)!=digest:
            raise ValueError('root request changed while awaiting its finite jobs')
        progress=json.loads((root/'root_replay_progress.json').read_text())
        if len(progress['completed'])+len(progress['failed'])==len(request['jobs']):
            break
        if time.monotonic()-started>timeout:
            raise TimeoutError('fixed root replay remains incomplete; all checkpoints retained')
        time.sleep(10)
    failures=[]
    for job in request['jobs']:
        destination=root/'root_followed'/job['id']/'result.json'
        if destination.exists():
            continue
        for attempt in range(2):
            try:
                resume(root,job['id'])
                break
            except Exception as exc:
                if attempt==1:
                    failures.append(dict(id=job['id'],error=str(exc)))
    if failures:
        atomic_json_write(root/'fit_completion.json',dict(complete=False,
            root_request_sha256=digest,root_failures=failures,new_nuclear_geometries=0))
        raise RuntimeError('fixed electronic references remain unqualified')
    stability_path=root/'final_stability_audit.json'
    stability=json.loads(stability_path.read_text())
    if (not stability['complete'] or not stability['all_final_determinants_stable']
            or stability['failures'] or len(stability['results'])!=len(request['jobs'])):
        raise ValueError('every final determinant requires its own independent stability audit')
    for row in stability['results']:
        directory=root/'root_followed'/row['id']
        if (row['inputs']['result_sha256']!=sha256_file(directory/'result.json')
                or row['inputs']['checkpoint_sha256']!=sha256_file(directory/'reference.chk')):
            raise ValueError('final determinant stability audit is stale')
    stage(case,root,root_followed=True)
    variants=('compact','grouped','double-exponential')
    if type(fit_workers) is not int or not 1<=fit_workers<=len(variants):
        raise ValueError('one to three independent physical-field fits required')
    tasks=[(case,root,v) for v in variants]
    if fit_workers==1:
        for task in tasks:_fit_variant(task)
    else:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        with ProcessPoolExecutor(max_workers=fit_workers,
                mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(_fit_variant,tasks))
    reports={}
    report_paths={}
    for variant in variants:
        for inverse in (False,True):
            key=variant+('/inverse' if inverse else '')
            path=root/'fit_root_followed'/key/'validation.json'
            reports[key]=json.loads(path.read_text());report_paths[key]=path
    # This score uses training observations alone. The fixed controls only
    # qualify the selected model; they never choose it.
    selected=min(reports,key=lambda v:reports[v]['selection']['score'])
    atomic_json_write(root/'fit_completion.json',dict(complete=True,
        root_request_sha256=digest,new_nuclear_geometries=0,
        final_stability_audit_sha256=sha256_file(stability_path),
        selected_variant=selected,selection_basis='training-only conditional residual block deletion',
        selected_fit_passes=reports[selected]['electronic_fit_passed'],
        high_level_radial_calibrated=False,production_capture_authorized=False,
        validation_sha256={v:sha256_file(report_paths[v]) for v in reports}),
        allow_nan=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path);parser.add_argument('root',type=Path)
    parser.add_argument('--timeout',type=int,default=3600)
    parser.add_argument('--fit-workers',type=int,default=1)
    args=parser.parse_args();finish(args.case.resolve(),args.root.resolve(),timeout=args.timeout,fit_workers=args.fit_workers)
