"""A user-approved frozen restart cannot authorize any other Gaussian input."""
import hashlib
from pathlib import Path
import pytest
from matrix_gaussian.jobs import validate_gaussian_input_route_policy
from matrix_gaussian.route_policy import GaussianRoutePolicyError,create_gaussian_route_override


def test_frozen_exception_binds_full_input_path_original_and_checkpoint(tmp_path,monkeypatch):
    import matrix_gaussian.route_policy as policy
    source=tmp_path/'original.gjf';checkpoint=tmp_path/'original.chk';inp=tmp_path/'restart.gjf'
    source.write_text('#p HF/STO-3G NoSymm\n\noriginal\n\n0 1\nH 0 0 0\nH 0 0 .7\n\n')
    checkpoint.write_bytes(b'preserved checkpoint')
    text=f'%OldChk={checkpoint}\n'+source.read_text();inp.write_text(text)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    spec=dict(input_path=str(inp.resolve()),input_sha256=sha(inp),source_input_path=str(source),
        source_input_sha256=sha(source),source_checkpoint_path=str(checkpoint),source_checkpoint_sha256=sha(checkpoint),allowed_rules=['nosymm'])
    real=policy._loaded_policy();payload=dict(real,frozen_restart_exceptions=[spec]);monkeypatch.setattr(policy,'_loaded_policy',lambda:payload)
    assert validate_gaussian_input_route_policy(inp)==('#p HF/STO-3G NoSymm',)
    other=tmp_path/'other.gjf';other.write_text(text)
    with pytest.raises(GaussianRoutePolicyError,match='permanently forbidden'):validate_gaussian_input_route_policy(other)
    inp.write_text(text+' ')
    with pytest.raises(GaussianRoutePolicyError,match='fingerprint'):validate_gaussian_input_route_policy(inp)
    inp.write_text(text);checkpoint.write_bytes(b'changed checkpoint')
    with pytest.raises(GaussianRoutePolicyError,match='fingerprint'):validate_gaussian_input_route_policy(inp)
    with pytest.raises(GaussianRoutePolicyError,match='permanently forbidden'):
        create_gaussian_route_override('#p HF/STO-3G NoSymm',allow_nosymm=True,reason='not a frozen restart')
