import hashlib
import json
import socket
import pytest
from matrix_trinity.relaxed_dvr_path_workflow import prepare_relaxed_dvr_path,_source,_write


def test_host_and_source_identity_gates_precede_acquisition(tmp_path):
    with pytest.raises(RuntimeError,match='authorized compute host'):
        prepare_relaxed_dvr_path(dict(schema='matrix.trinity.relaxed_dvr_path_request.v1',authorized_host='another-host'))
    p=tmp_path/'source';p.write_text('frozen')
    record=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    assert _source(record)==p
    p.write_text('modified')
    with pytest.raises(ValueError,match='fingerprint mismatch'):_source(record)


def test_standard_owner_serializes_numerical_qualification_records(tmp_path):
    import numpy as np
    p=tmp_path/'record.json';_write(p,dict(direction=np.array([0.,1.]),error=np.float64(1e-12)))
    assert json.loads(p.read_text())==dict(direction=[0.,1.],error=1e-12)
