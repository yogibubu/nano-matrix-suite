"""Executable owner/KEYMAKER gates for positive native SAM kernels."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from matrix_numerics import compute_hosts
from matrix_architect.positive_transverse_protocol import run_positive_transverse_protocol,POSITIONS


def request(tmp_path,monkeypatch,*,bad_modes=False,negative=False):
    monkeypatch.setenv("MATRIX_ORACLE_COMPUTE_HOST", "oracle.example.invalid")
    monkeypatch.setattr(compute_hosts.platform, "system", lambda: "Linux")
    monkeypatch.setattr(compute_hosts.socket, "getfqdn", lambda: "oracle.example.invalid")
    xyz=np.array([[[0.,0.,0.],[1.4+s*.2,0.,0.],[0.,1.4-s*.2,0.],[0.,0.,1.]] for s in POSITIONS])
    kernels=np.repeat(np.eye(4)[None]*.01,6,axis=0)
    if negative:kernels[0,0,0]=-.01
    archive=tmp_path/'source.npz'
    np.savez(archive,positions=POSITIONS,geometries=xyz,kernels=kernels,masses=np.ones(4),
        symbols=np.array(['H']*4),sam_modes=np.array([2,3,4,5]),lam_modes=np.array([2 if bad_modes else 1]))
    definition=tmp_path/'frozen.xyzin';definition.write_text('frozen source coordinate artifact\n')
    record=lambda p:dict(path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    r=dict(schema='matrix.architect.positive_transverse_request.v1',compute_host='oracle.example.invalid',
        observations=record(archive),coordinate_definition=record(definition),breaking_bond=[0,1],forming_bond=[0,2],
        output_directory='fit',kernel_coordinate_convention='common_TS_oscillator_scaled_native_SAM')
    p=tmp_path/'request.json';p.write_text(json.dumps(r));return p


def test_kernel_is_not_molecular_promotion(tmp_path,monkeypatch):
    p=request(tmp_path,monkeypatch);r=run_positive_transverse_protocol(p)
    assert r['kernel_fit_qualified']
    assert not r['scalar_potential_qualified'] and not r['molecular_rates_qualified']
    assert r['source_off_TS_Hessians']==5 and r['new_source_observations']==0
    assert len(r['pending_gates'])==8
    assert run_positive_transverse_protocol(p)['model_sha256']==r['model_sha256']


@pytest.mark.parametrize('kind',['bad_modes','negative'])
def test_no_curvature_or_partition_repair(tmp_path,monkeypatch,kind):
    p=request(tmp_path,monkeypatch,**{kind:True})
    with pytest.raises(ValueError):run_positive_transverse_protocol(p)


def test_exact_input_identity(tmp_path,monkeypatch):
    p=request(tmp_path,monkeypatch);(tmp_path/'frozen.xyzin').write_text('changed')
    with pytest.raises(ValueError,match='SHA256'):run_positive_transverse_protocol(p)


def test_laptop_cannot_execute(tmp_path,monkeypatch):
    p=request(tmp_path,monkeypatch)
    monkeypatch.setattr(compute_hosts.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(compute_hosts.subprocess, "check_output",
        lambda args, **kwargs: "MacBook Pro" if args[0] == "scutil" else "Mac15,7")
    with pytest.raises(RuntimeError, match="compute host"):
        run_positive_transverse_protocol(p)


def test_registered_owner():
    from matrix_core import load_keymaker_protocol_library
    p=load_keymaker_protocol_library().resolve_action('prediction_assignment','architect.positive_transverse_response')
    assert (p.owner_api,p.action)==('matrix_architect.positive_transverse_protocol','run_positive_transverse_protocol')
    from matrix_gui.keymaker_cli import build_parser
    assert build_parser().parse_args(['--zaff-positive-transverse','request.json']).zaff_positive_transverse==Path('request.json')
