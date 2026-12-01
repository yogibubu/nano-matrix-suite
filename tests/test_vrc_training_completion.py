"""A training supplement must not change the finite acquisition or its controls."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def supplement(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'benchmarks/vrc_tst/reduce_electronic_completion.py'
    spec = importlib.util.spec_from_file_location('vrc_completion_reducer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    folder = tmp_path / 'original'
    folder.mkdir()
    base = dict(id='mc_dimer_00', operation='mcpdft-endpoints', basis='cc-pVDZ',
                charge=0, multiplicity=2, active_orbitals=1, active_electrons=1,
                ontop_functional='tBP86', grids_level=4, atoms=['O', 'H'], role='training')
    request = dict(jobs=[base, dict(base, id='mc_dimer_12', role='excluded')])
    (folder / 'request.json').write_text(json.dumps(request))
    extra_folder = tmp_path / 'supplement'
    extra_folder.mkdir()
    source = extra_folder / 'request.json'
    extra = dict(parent_request_sha256=hashlib.sha256((folder / 'request.json').read_bytes()).hexdigest(),
                 jobs=[dict(base, id='mc_attractive_00', role='training_completion')])
    source.write_text(json.dumps(extra))
    plan = SimpleNamespace(input_path=str(source),
        input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), sha256='approved-supplement')
    monkeypatch.setattr('matrix_core.calculation_launch.read_calculation_authorization_bundle',
                        lambda path: (plan, object()))
    return module, folder, request, source, extra, plan


def test_supplement_retains_original_controls_and_result_locations(supplement):
    module, folder, request, source, extra, plan = supplement
    jobs, roots, provenance = module._training_completion(folder, request, [source])
    assert jobs[:2] == request['jobs']
    assert jobs[1]['role'] == 'excluded'
    assert jobs[2]['role'] == 'training_completion'
    assert roots['mc_dimer_12'] == folder / 'results'
    assert roots['mc_attractive_00'] == source.parent / 'results'
    assert provenance[0]['plan_sha256'] == plan.sha256


@pytest.mark.parametrize('change', ['method', 'role', 'duplicate', 'parent', 'authorization'])
def test_invalid_supplement_is_rejected_before_reading_results(supplement, change):
    module, folder, request, source, extra, plan = supplement
    if change == 'method':
        extra['jobs'][0]['basis'] = 'different-basis'
    elif change == 'role':
        extra['jobs'][0]['role'] = 'excluded'
    elif change == 'duplicate':
        extra['jobs'][0]['id'] = 'mc_dimer_12'
    elif change == 'parent':
        extra['parent_request_sha256'] = 'different-parent'
    source.write_text(json.dumps(extra))
    if change != 'authorization':
        plan.input_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    else:
        plan.input_sha256 = 'different-authorized-input'
    with pytest.raises(ValueError, match='supplement'):
        module._training_completion(folder, request, [source])
