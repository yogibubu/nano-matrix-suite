"""A previously excluded E/G observation changes role only by explicit consent."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def role_request(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'benchmarks/vrc_tst/append_reused_capture_points.py'
    spec = importlib.util.spec_from_file_location('saved_capture_roles', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    request = dict(validation_only=True, jobs=[dict(id='minus'), dict(id='plus')])
    source = tmp_path / 'request.json'
    source.write_text(json.dumps(request))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    plan = SimpleNamespace(input_path=str(source), input_sha256=digest)
    approval = dict(schema='matrix.saved-observation-role-authorization.v1',
                    source_request_sha256=digest, authorized_by='explicit user approval',
                    promoted_training_ids=['minus'])
    return module, plan, source, request, approval


def test_only_explicitly_approved_saved_point_is_promoted(role_request):
    module, plan, source, request, approval = role_request
    assert module.approved_promotions(plan, source, request, approval) == ['minus']
    assert request['validation_only']
    assert request['jobs'] == [dict(id='minus'), dict(id='plus')]


def test_explicit_validation_only_reduction_promotes_no_points(role_request):
    module, plan, source, request, approval = role_request
    approval.update(validation_only=True, promoted_training_ids=[])
    assert module.approved_promotions(plan, source, request, approval) == []


def test_validation_only_mode_cannot_hide_a_training_promotion(role_request):
    module, plan, source, request, approval = role_request
    approval['validation_only'] = True
    with pytest.raises(ValueError, match='authorization'):
        module.approved_promotions(plan, source, request, approval)


@pytest.mark.parametrize('change', ['user', 'source', 'plan', 'unknown', 'duplicate', 'empty'])
def test_absent_or_mismatched_authorization_cannot_change_roles(role_request, change):
    module, plan, source, request, approval = role_request
    if change == 'user':
        approval.pop('authorized_by')
    elif change == 'source':
        source.write_text(source.read_text() + '\n')
    elif change == 'plan':
        plan.input_sha256 = 'different-acquisition'
    elif change == 'unknown':
        approval['promoted_training_ids'] = ['unacquired']
    elif change == 'duplicate':
        approval['promoted_training_ids'] = ['minus', 'minus']
    else:
        approval['promoted_training_ids'] = []
    with pytest.raises(ValueError, match='authorization'):
        module.approved_promotions(plan, source, request, approval)
