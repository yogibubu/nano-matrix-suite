"""Candidate rate checkpoints must follow the acquired scalar-field identity."""
import importlib
import json
from pathlib import Path


def owner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
    return importlib.import_module('qualify_ethane_native_response')


def test_rate_cache_identity_and_missing_checkpoint(tmp_path,monkeypatch):
    read=owner(monkeypatch).cached_rates;p=tmp_path/'rates.json'
    assert read(p,expected_source_identity='current') is None
    p.write_text(json.dumps(dict(potential_source_sha256='current',rates=[[1.]])))
    assert read(p,expected_source_identity='current')['rates']==[[1.]]
    assert read(p,expected_source_identity='different') is None


def test_unversioned_candidate_cannot_be_reused(tmp_path,monkeypatch):
    p=tmp_path/'rates.json';p.write_text(json.dumps(dict(rates=[[1.]])))
    assert owner(monkeypatch).cached_rates(p,expected_source_identity='current') is None


def test_original_pes_cache_is_independent_of_resident_scalar(tmp_path,monkeypatch):
    p=tmp_path/'rates.json';p.write_text(json.dumps(dict(rates=[[1.]])))
    assert owner(monkeypatch).cached_rates(p)['rates']==[[1.]]
