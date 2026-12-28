"""Verify KeyMaker delegates metal-field preparation without launching QM."""
import json
from pathlib import Path
import pytest


def test_metal_request_delegates_to_the_registered_owner(tmp_path, monkeypatch):
    from matrix_gui.keymaker_cli import run
    import matrix_architect.metal_protocol as owner
    request = tmp_path / 'request.json'
    request.write_text('{}')
    calls=[]
    def prepare(path):
        calls.append(Path(path))
        return {'schema':'matrix.keymaker.metal_cluster_adsorption_plan.v1',
                'electronic_refinement':{'authorized':False,'launch':False}}
    monkeypatch.setattr(owner,'run_metal_cluster_adsorption_request',prepare)
    output=tmp_path/'plan.json'
    assert run(['--zaff-metal-cluster-adsorption',str(request),
                '--zaff-metal-cluster-adsorption-output',str(output)])==0
    assert calls==[request]
    result=json.loads(output.read_text())
    assert result['electronic_refinement']=={'authorized':False,'launch':False}
    assert len(result['keymaker_protocol_sha256'])==64


def test_metal_request_rejects_an_unversioned_document():
    from matrix_architect.metal_protocol import run_metal_cluster_adsorption_request
    with pytest.raises(ValueError,match='versioned'):
        run_metal_cluster_adsorption_request({})
