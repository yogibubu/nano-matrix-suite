from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('checkpoint_policy',
    Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks/cascade_checkpoint_policy.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


def checkpoint():
    summary = [{'unresolved_energy_fraction': .52, 'resolved_photons': 2.3}]
    report = dict(status='time-budget-partial-source', identity='fixed',
                  starting_sources=842, final_sources=842, summary=summary)
    verified = dict(verified=True, identity='fixed', verified_sources=842,
                    summary=deepcopy(summary))
    return report, verified


def test_unchanged_partial_column_defers_full_replay():
    assert not policy.requires_full_replay(*checkpoint(), True)


@pytest.mark.parametrize('change', ['new-column', 'new-model', 'changed-summary',
                                  'final', 'unverified', 'changed-source'])
def test_changed_or_final_cascade_requires_full_replay(change):
    report, verified = checkpoint()
    if change == 'new-column': report['final_sources'] += 1
    if change == 'new-model': report['identity'] = 'different'
    if change == 'changed-summary': report['summary'][0]['resolved_photons'] += .1
    if change == 'final': report['status'] = 'target-reached'
    if change == 'unverified': verified['verified'] = False
    assert policy.requires_full_replay(report, verified, change != 'changed-source')


def test_source_fingerprint_detects_replacement_and_added_columns(tmp_path):
    (tmp_path/'source_000001.npz').write_bytes(b'old')
    first = policy.source_fingerprint(tmp_path)
    (tmp_path/'source_000001.pending.npz').write_bytes(b'incomplete')
    assert policy.source_fingerprint(tmp_path) == first
    (tmp_path/'source_000001.npz').write_bytes(b'new')
    second = policy.source_fingerprint(tmp_path)
    assert second != first
    (tmp_path/'source_000002.npz').write_bytes(b'other')
    assert policy.source_fingerprint(tmp_path) != second
