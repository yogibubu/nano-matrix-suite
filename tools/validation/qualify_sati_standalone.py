"""Qualify a built SATI archive without parent-checkout imports or online installs."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time


def digest(path):
    return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()


def audit_installed(root):
    names=['sati','matrix_trinity','matrix_smith','matrix_gf','matrix_zaff','matrix_dvr',
           'matrix_vpt2_vci','matrix_gaussian','matrix_orca','matrix_apoc']
    paths={name:str(Path(importlib.import_module(name).__file__).resolve()) for name in names}
    if not all(Path(path).is_relative_to(root/'isolated') for path in paths.values()):
        raise RuntimeError('A scientific import escaped the isolated installed environment')
    modules=['vibronic_targeted','vibronic_window_selection','vibronic_assignment_report',
             'vibronic_operator_adaptive','vibronic_observables','vibronic_optical',
             'vibronic_ti','vibronic_ti_adaptive','vibronic_checkpoint','vibronic_workflow']
    records={}
    for name in modules:
        installed=Path(importlib.import_module('matrix_trinity.'+name).__file__).resolve()
        source=root/'source/packages/matrix-trinity/src/matrix_trinity'/(name+'.py')
        records[name]=dict(installed_path=str(installed),sha256=digest(installed),
                           matches_exported_source=digest(installed)==digest(source))
    if not all(row['matches_exported_source'] for row in records.values()):
        raise RuntimeError('Installed latest extension sources differ from the exported revision')
    return dict(installed_module_paths=paths,extension_source_audit=records,
                user_site_enabled=__import__('site').ENABLE_USER_SITE)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--expected-host',required=True);p.add_argument('--lapack-flag',action='append')
    p.add_argument('--audit-installed',action='store_true');a=p.parse_args();root=a.root.resolve()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity differs from the explicit expected host')
    if a.audit_installed:
        print(json.dumps(audit_installed(root),indent=2));return
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONNOUSERSITE='1')
    for name in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV'):env.pop(name,None)
    source=root/'source';python=root/'isolated/bin/python';logs=root/'qualification-logs';logs.mkdir(exist_ok=True)
    cwd=root/'verification-work';cwd.mkdir(exist_ok=True)
    def run(command,log,extra_env=None):
        start=time.perf_counter()
        with (logs/log).open('w') as stream:
            subprocess.run(list(map(str,command)),cwd=cwd,env=env|(extra_env or {}),stdout=stream,stderr=subprocess.STDOUT,check=True)
        return time.perf_counter()-start
    if not python.exists():run([sys.executable,'-m','venv',root/'isolated'],'venv.log')
    install_seconds=run([python,root/'install.py'],'offline-install.log')
    executable=root/'bin/sati-harmonic';executable.parent.mkdir(exist_ok=True)
    command=[python,'-m','sati','build-native',executable]
    command.extend('--lapack-flag='+flag for flag in a.lapack_flag or ['-lopenblas'])
    compile_seconds=run(command,'native-build.json')
    script=Path(__file__).resolve()
    run([python,script,root,'--expected-host',a.expected_host,'--audit-installed'],'installed-source-audit.json')
    audit=json.loads((logs/'installed-source-audit.json').read_text())
    run([python,'-m','pip','check'],'pip-check.log')
    tests_seconds=run([python,'-m','pytest','--import-mode=importlib','-q',source/'tests'],'regressions.log',
                      dict(MATRIX_VIBRONIC_EXECUTABLE=str(executable)))
    passed=re.search(r'(\d+) passed',(logs/'regressions.log').read_text())
    if passed is None:raise RuntimeError('Scientific regression pass count not found')
    extension_seconds=run([python,source/'benchmarks/vibronic_targeted_ti/qualify_extensions.py',executable,
        root/'extension-qualification.json'],'extension-checks.log')
    extension=json.loads((root/'extension-qualification.json').read_text())
    result_dir=root/'results/targeted-ti'
    example=[python,source/'examples/trinity/targeted_ti/run.py','--executable',executable,'--output',result_dir]
    example_seconds=run(example,'targeted-example.log')
    first=json.loads((result_dir/'result.json').read_text())
    import numpy as np
    with np.load(result_dir/'transitions.npz') as z:first_columns={key:z[key] for key in z.files}
    resume_seconds=run(example,'targeted-resume.log')
    resumed=json.loads((result_dir/'result.json').read_text())
    with np.load(result_dir/'transitions.npz') as z:
        same=all(np.array_equal(values,z[key]) for key,values in first_columns.items())
    resume_ok=bool(same and resumed['diagnostics']['checkpoint_resumed']
        and resumed['diagnostics']['evaluated_transitions']==first['diagnostics']['evaluated_transitions'])
    esalc_seconds=run([python,'-m','sati','run-esalc',source/'examples/trinity/esalc_vibronic/request.json',
        root/'results/esalc.json'],'esalc-example.log')
    manifest=json.loads((root/'source-manifest.json').read_text())
    record=dict(schema='sati.standalone.window_qualification.v1',host=socket.getfqdn(),
        scientific_revision=manifest['scientific_revision'],component_count=len(manifest['components']),
        wheel_count=len(list((root/'wheels').glob('*.whl'))),offline_install=True,
        source_tree_PYTHONPATH_used=False,isolated_environment=True,**audit,
        tests_passed=int(passed.group(1)),extension_checks_passed=sum(v is True for k,v in extension.items() if k!='passed'),
        example_passed=first['passed'],resume_identical_columns=resume_ok,
        example_transitions=first['diagnostics']['evaluated_transitions'],
        example_targeted_selection=first['diagnostics']['targeted_selection'],
        dependency_check=(logs/'pip-check.log').read_text().strip(),
        wall_seconds=dict(offline_install=install_seconds,native_build=compile_seconds,regressions=tests_seconds,
            extension_checks=extension_seconds,targeted_example=example_seconds,targeted_resume=resume_seconds,esalc_example=esalc_seconds),
        passed=bool(extension['passed'] and first['passed'] and resumed['passed'] and resume_ok and int(passed.group(1))>=165))
    (root/'qualification.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(json.dumps(record,indent=2),flush=True)
    if not record['passed']:raise RuntimeError('Standalone qualification did not pass')


if __name__=='__main__':main()
