"""A completed E/G file alone must not qualify an unstable reference."""
import hashlib
import importlib.util
from pathlib import Path
import pytest


def owner():
    path=Path(__file__).resolve().parents[1]/'benchmarks/vrc_tst/reduce_electronic_completion.py'
    spec=importlib.util.spec_from_file_location('reference_stability_reduction',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_unstable_record_is_rejected(tmp_path):
    record={'result':{'reference_internal_stability':{'internally_stable':False}}}
    with pytest.raises(ValueError,match='unstable'):
        owner()._qualify_internal_reference(record,tmp_path/'result.json',[])


def test_legacy_audit_is_bound_to_checkpoint_content(tmp_path):
    checkpoint=tmp_path/'reference.chk'
    checkpoint.write_bytes(b'immutable electronic reference')
    audit={'source_checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
           'stable_within_declared_symmetry':True}
    reduce=owner()._qualify_internal_reference
    assert reduce({'result':{}},tmp_path/'result.json',[audit])['internally_stable']
    checkpoint.write_bytes(b'different electronic reference')
    with pytest.raises(ValueError,match='immutable'):
        reduce({'result':{}},tmp_path/'result.json',[audit])


def test_repaired_native_reference_supersedes_old_failed_audit(tmp_path):
    record={'result':{'reference_internal_stability':{'internally_stable':True}}}
    result=owner()._qualify_internal_reference(record,tmp_path/'result.json',
        [{'stable_within_declared_symmetry':False}])
    assert result['source']=='endpoint acquisition'
