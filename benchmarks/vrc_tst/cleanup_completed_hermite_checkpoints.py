"""Remove verified redundant staging files from completed BANE fit runs.

Retain every completed candidate model/report, selected field, QM observation,
LP input and solver log. Never traverse runtime symlinks when removing caches.
Only the exact historical superseded LP draft is eligible for input removal.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from two_molecular_reactions import host_identity


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def bytes_in(path):
    if path.is_file():return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink())


def cleanup(output, execute=False):
    host = host_identity()
    base = Path('/Users/vincenzobarone/CodexRuns')
    root = base/'bane-hermite-covered-20261211'
    commands = subprocess.check_output(['ps', '-axo', 'command='], text=True).splitlines()
    prefixes = ('drivers/refit_covered_capture_hermite.py ', 'drivers/solve_capture_shape_refit.py ')
    if any(row.startswith('/Users/vincenzobarone/.venvs/matrix/bin/python '+prefix)
           for row in commands for prefix in prefixes):
        raise RuntimeError('preserve staging while a related fit/LP is active')
    plan = []
    for name in ('h2s_oh', 'syn_vinyl_alcohol_cn'):
        case = root/name
        summary = json.loads((case/'all_candidates.json').read_text())
        if len(summary) != 28:raise ValueError('not all approved candidates completed')
        request_sha = sha(case/'request.json')
        for row in summary:
            label = f"r{row['radial']:g}_a{row['angular']:g}"
            directory = case/'patches'/label
            if not directory.exists():continue
            if directory.is_symlink() or directory.resolve().parent != (case/'patches').resolve():
                raise ValueError('unsafe staging-directory binding')
            model_path = case/(label+'.model.json'); report_path = case/(label+'.json')
            model = json.loads(model_path.read_text())
            if json.loads(report_path.read_text()) != row:raise ValueError('aggregate candidate report changed')
            patches = model['surface']['patches']
            if len(patches) != row['patch_count']:raise ValueError('aggregate patch count differs')
            files = sorted(directory.glob('*.json'))
            if len(files) != len(patches):raise ValueError('staging/aggregate count differs')
            records = []
            for j, patch in enumerate(patches):
                path = directory/f'{j:04d}.json'
                cached = json.loads(path.read_text())
                if cached['request_sha256'] != request_sha or cached['patch'] != patch:
                    raise ValueError('staging coefficients are not preserved in the aggregate model')
                records.append(dict(name=path.name, bytes=path.stat().st_size, sha256=sha(path)))
            plan.append(dict(path=str(directory), kind='completed local-patch staging',
                bytes=sum(r['bytes'] for r in records), files=records,
                preserved_model=str(model_path), preserved_model_sha256=sha(model_path),
                preserved_report=str(report_path), preserved_report_sha256=sha(report_path),
                coefficients_verified_identical=True))
    # Compiler and test caches are regenerable and contain no scientific state.
    for run in sorted(base.glob('bane-*')):
        if not run.is_dir() or run.is_symlink():continue
        for parent, directories, files in os.walk(run, followlinks=False):
            for name in list(directories):
                path = Path(parent)/name
                if name in ('__pycache__', '.pytest_cache'):
                    directories.remove(name)
                    if not path.is_symlink():
                        plan.append(dict(path=str(path), kind='regenerable cache', bytes=bytes_in(path)))
    # This draft was explicitly superseded before any optimization. Preserve
    # its manifest while discarding its unusable matrix and duplicate basis.
    old = base/'bane-shape-constrained-prepared-20261211'
    current = base/'bane-shape-constrained-prepared-20261211-v2'
    for name in ('h2s_oh', 'syn_vinyl_alcohol_cn'):
        a = json.loads((old/name/'proposal.json').read_text())
        b = json.loads((current/name/'proposal.json').read_text())
        for key in ('source_model_sha256', 'observations_sha256'):
            if a[key] != b[key]:raise ValueError('draft and current source differ')
        for label, digest in (('linear_shape_problem.npz', 'matrix_sha256'),
                              ('correction_basis.json', 'correction_basis_sha256')):
            path = old/name/label
            if not path.exists():continue
            if path.is_symlink() or sha(path) != a[digest]:raise ValueError('superseded draft changed')
            plan.append(dict(path=str(path), kind='superseded unused LP draft', bytes=path.stat().st_size,
                sha256=a[digest], preserved_manifest=str(old/name/'proposal.json'),
                preserved_current_problem=str(current/name/'linear_shape_problem.npz')))
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/'cleanup_manifest.json'
    if manifest.exists():raise FileExistsError('preserve the existing cleanup manifest')
    report = dict(schema='matrix.vrc.authorized-completed-fit-cleanup.v1', host=host,
        authorization='User requested removal of unnecessary files on Mac Studio',
        execute=execute, planned_logical_bytes=sum(item['bytes'] for item in plan),
        entries=plan, scientific_coefficients_preserved=True, qm_data_preserved=True,
        current_lp_inputs_preserved=True, deletion_complete=False)
    manifest.write_text(json.dumps(report, indent=2)+'\n')
    if execute:
        for entry in plan:
            path = Path(entry['path'])
            if not path.is_relative_to(base) or path.is_symlink():raise ValueError('unsafe deletion target')
            if path.is_dir():shutil.rmtree(path)
            else:path.unlink()
        report['deletion_complete'] = True
        manifest.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'entries'}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path); p.add_argument('--execute', action='store_true')
    a = p.parse_args(); cleanup(a.output.resolve(), a.execute)
