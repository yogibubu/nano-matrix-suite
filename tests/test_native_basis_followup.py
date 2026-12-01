"""A completed source and free scientific slots are required for refinements."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'benchmarks').exists():ROOT=ROOT.parent
SOURCE=ROOT/'benchmarks/sati_4pyrone_composite/run_native_basis_followup.py'
if not SOURCE.exists():SOURCE=Path(__file__).with_name('run_native_basis_followup.py')
SPEC=importlib.util.spec_from_file_location('native_basis_followup',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize('states,ready',[
    ([],False),(['completed','pending'],False),(['completed','running'],False),
    (['completed','failed'],True),(['completed','completed'],True)])
def test_inclusion_dependency_requires_all_jobs_to_finish(tmp_path,states,ready):
    path=tmp_path/'progress.json'
    path.write_text(json.dumps(dict(jobs=[dict(status=s) for s in states])))
    assert MODULE.dependency_ready(path) is ready


def test_request_is_bound_to_exact_completed_source(tmp_path):
    source=tmp_path/'mode-convergence-fast/S0-mode21';source.mkdir(parents=True)
    raw=json.dumps(dict(completed=True,state='S0',extra_mode_1based=21,
                        extra_occupation_caps=[1,2])).encode()
    (source/'result.json').write_bytes(raw)
    request=dict(jobs=[dict(source_name='S0-mode21',source_result_sha256=hashlib.sha256(raw).hexdigest())])
    jobs=MODULE.verified_requests(tmp_path,request)
    assert jobs[0]['maximum_extra_quanta']==3
    assert jobs[0]['name']=='S0-mode21-cap03'
    (source/'result.json').write_bytes(raw+b' ')
    with pytest.raises(ValueError,match='changed'):MODULE.verified_requests(tmp_path,request)


def test_worker_budget_counts_live_pids_once_and_ignores_reused_pids(tmp_path):
    proc=tmp_path/'proc'
    for pid,command in [(11,b'python run_native_mode_increment.py'),
                        (12,b'python run_native_basis_refinement.py'),(13,b'other task')]:
        folder=proc/str(pid);folder.mkdir(parents=True);(folder/'cmdline').write_bytes(command)
    for name,pids in [('mode-convergence',[11,13]),('mode-convergence-fast',[11,12,99])]:
        folder=tmp_path/name;folder.mkdir()
        (folder/'queue-progress.json').write_text(json.dumps(dict(
            jobs=[dict(status='running',pid=pid) for pid in pids])))
    assert MODULE.active_scientific_workers(tmp_path,proc)==2
