import numpy as np
import pytest

from matrix_architect.adaptive_validation import (
    plan_validation_transfer, validation_transfer_receipt, run_validation_transfer,
)


def plan(errors=None, budget=2, minima=None):
    if errors is None:
        errors = np.array([[0., 0.], [0., 3.e-4], [2.e-4, 0.], [0., 0.]])
    return plan_validation_transfer(['train', 'a', 'b', 'c'], errors,
        ['a', 'b', 'c'], strata={'a': ['inner'], 'b': ['outer'], 'c': ['outer']},
        minimum_counts=minima or {'__total__': 2, 'inner': 1, 'outer': 1},
        maximum_transfers=budget)


def test_coverage_blocks_largest_failure_without_discarding_it():
    p = plan()
    assert p['promoted_ids'] == ['b']
    assert p['coverage_blocked_ids'] == ['a']
    assert p['remaining_validation_ids'] == ['a', 'c']
    assert p['failed_remaining_ids'] == ['a']
    assert p['requires_refit'] and not p['capture_authorized']
    assert not p['observation_gates_pass']


def test_pass_requires_training_and_validation():
    error = np.zeros((4, 2))
    assert plan(error)['observation_gates_pass']
    error[0, 1] = 1.1e-4
    p = plan(error)
    assert not p['observation_gates_pass'] and not p['training_pass']


def test_transfer_ranking_uses_both_energy_and_gradient():
    p = plan(minima={'__total__': 1, 'inner': 1, 'outer': 1})
    assert p['scores']['a'] == pytest.approx(3.)
    assert p['scores']['b'] == pytest.approx(2.)


def test_no_unbudgeted_promotion_or_capture():
    p = plan(budget=0)
    assert p['promoted_ids'] == [] and not p['requires_refit']
    assert not p['observation_gates_pass'] and not p['capture_authorized']


def test_missing_coverage_and_nonfinite_errors_rejected():
    with pytest.raises(ValueError, match='every coverage'):
        plan(minima={'__total__': 2, 'inner': 1})
    with pytest.raises(ValueError, match='initial validation'):
        plan(minima={'__total__': 4, 'inner': 1, 'outer': 1})
    with pytest.raises(ValueError, match='finite absolute'):
        plan(np.full((4, 2), np.nan))


def test_receipt_binds_model_data_and_authorization():
    p = plan()
    a = validation_transfer_receipt(p, model_sha256='a'*64,
        observations_sha256='b'*64, authorization='Approved finite role transfer')
    b = validation_transfer_receipt(p, model_sha256='c'*64,
        observations_sha256='b'*64, authorization='Approved finite role transfer')
    assert a['receipt_sha256'] != b['receipt_sha256']
    assert a['plan']['promoted_ids'] == ['b']
    with pytest.raises(ValueError, match='authorization'):
        validation_transfer_receipt(p, model_sha256='a'*64,
            observations_sha256='b'*64, authorization='')


def test_keymaker_request_binds_sources_and_never_overwrites(tmp_path, monkeypatch):
    import hashlib, json, socket
    monkeypatch.setattr(socket, 'getfqdn', lambda: 'declared-compute-host')
    model = tmp_path/'model.json'; model.write_text('{}')
    data = tmp_path/'observations.npz'
    np.savez(data, ids=['train', 'a', 'b', 'c'], observations=np.zeros((4, 2)),
             predictions=[[0,0],[0,3e-4],[2e-4,0],[0,0]])
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    request = dict(schema='matrix.architect.adaptive_validation_request.v1',
        compute_host='declared-compute-host', model=model.name, observations=data.name,
        input_sha256=dict(model=digest(model), observations=digest(data)),
        validation_ids=['a','b','c'], strata={'a':['inner'],'b':['outer'],'c':['outer']},
        minimum_counts={'__total__':2,'inner':1,'outer':1}, maximum_transfers=2,
        authorization='User approved the finite revision', output='receipt.json')
    path=tmp_path/'request.json'; path.write_text(json.dumps(request))
    result=run_validation_transfer(path)
    assert result['plan']['promoted_ids'] == ['b']
    with pytest.raises(FileExistsError):
        run_validation_transfer(path)
    model.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='input changed'):
        run_validation_transfer(path)
