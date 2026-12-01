from __future__ import annotations

from matrix_oracle import dependency_status, layer_contract, remote_qm_manifest
from matrix_oracle.cache import cache_key, read_cached, write_cached
from matrix_oracle.validation import validate_analysis_report, validate_artifact
import pytest
from matrix_oracle.minimal import minimal_capabilities
from matrix_oracle.remote import probe_remote_qm
from matrix_oracle.validation import validate_xyzin_output

def test_maintenance_contracts_and_validator(tmp_path):
    assert layer_contract()["schema"] == "matrix.oracle.layers.v1"
    assert remote_qm_manifest("oracle")["host"] == "oracle"
    assert dependency_status()["schema"] == "matrix.oracle.dependencies.v1"
    assert validate_artifact({"schema": "matrix.oracle.demo.v1"})["valid"]
    assert not validate_analysis_report({"schema": "matrix.oracle.analysis.v2"})["valid"]
    key = cache_key("water.xyz", "reference")
    write_cached(tmp_path, key, {"value": 1})
    assert read_cached(tmp_path, key) == {"value": 1}

@pytest.mark.parametrize("machine", ("x86_64", "aarch64", "arm64"))
def test_multi_host_capability_shape(monkeypatch, machine):
    monkeypatch.setattr("platform.machine", lambda: machine)
    assert minimal_capabilities()["machine"] == machine

def test_fault_injection_boundaries(tmp_path):
    broken = tmp_path / "broken.xyzin"; broken.write_text("1\nH\n", encoding="utf-8")
    assert not validate_xyzin_output(broken)["valid"]
    with pytest.raises(ValueError): probe_remote_qm("bad host; rm -rf /")
