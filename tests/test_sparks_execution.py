"""Compute-host checks must reject the laptop despite network aliases."""
import pytest
from matrix_numerics import compute_hosts
from matrix_sparks import execution


def test_oracle_identity(monkeypatch):
    monkeypatch.delenv("MATRIX_ORACLE_COMPUTE_HOST", raising=False)
    monkeypatch.setattr(compute_hosts.platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(compute_hosts.socket, 'getfqdn', lambda: 'oracle.example.invalid')
    with pytest.raises(RuntimeError):
        execution.require_compute_host()
    monkeypatch.setenv("MATRIX_ORACLE_COMPUTE_HOST", "oracle.example.invalid")
    assert execution.require_compute_host() == 'oracle.example.invalid'


def test_studio_dhcp_name(monkeypatch):
    monkeypatch.setattr(compute_hosts.socket, 'getfqdn', lambda: 'mac-studio.example.invalid')
    monkeypatch.setattr(compute_hosts.platform, 'system', lambda: 'Darwin')
    monkeypatch.setattr(compute_hosts.subprocess, 'check_output',
        lambda args, **kw: 'Mac Studio' if args[0]=='scutil' else 'Mac15,14')
    assert 'Mac15,14' in execution.require_compute_host()


@pytest.mark.parametrize('name,model', [('MacBook Pro', 'Mac15,14'), ('Mac Studio', 'Mac15,7')])
def test_name_and_hardware_are_both_required(monkeypatch,name,model):
    monkeypatch.setattr(compute_hosts.socket, 'getfqdn', lambda: 'mac-studio.example.invalid')
    monkeypatch.setattr(compute_hosts.platform, 'system', lambda: 'Darwin')
    monkeypatch.setattr(compute_hosts.subprocess, 'check_output',
        lambda args, **kw: name if args[0]=='scutil' else model)
    with pytest.raises(RuntimeError): execution.require_compute_host()
