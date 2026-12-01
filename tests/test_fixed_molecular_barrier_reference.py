import importlib.util
import json
from pathlib import Path
import pytest


@pytest.fixture
def owner():
    path=Path(__file__).resolve().parents[1]/'benchmarks/master_equation/molecular_barrier_controls.py'
    spec=importlib.util.spec_from_file_location('fixed_barrier_owner',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_original_reference_is_unchanged(owner,monkeypatch):
    monkeypatch.delenv('MATRIX_BARRIER_REFERENCE_JSON',raising=False)
    value=owner.reference()
    assert value['spin_free_adjusted_barriers_kj_mol']['CH']==pytest.approx(5.740)
    assert value['spin_free_adjusted_barriers_kj_mol']['OH']==pytest.approx(17.051)


def test_explicit_unfitted_reference_preserves_SO_and_excludes_ZPE(owner,tmp_path,monkeypatch):
    value=dict(schema='matrix.kinetics.fixed_barrier_reference.v1',
        spin_free_adjusted_barriers_kj_mol={'CH':6.23584027230994,'OH':15.501},
        published_ZPE_used=False,empirical_increase_kj_mol=0.,OH_ground_SO_shift_kj_mol=-.460)
    path=tmp_path/'reference.json';path.write_text(json.dumps(value))
    monkeypatch.setenv('MATRIX_BARRIER_REFERENCE_JSON',str(path))
    result=owner.reference()
    assert result['spin_free_adjusted_barriers_kj_mol']==value['spin_free_adjusted_barriers_kj_mol']
    assert len(result['reference_source_sha256'])==64
    value['published_ZPE_used']=True;path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='exclude published ZPE'):owner.reference()


def test_wrong_reactant_origin_is_rejected(owner,tmp_path,monkeypatch):
    value=dict(schema='matrix.kinetics.fixed_barrier_reference.v1',
        spin_free_adjusted_barriers_kj_mol={'CH':6.23584,'OH':15.501},
        published_ZPE_used=False,empirical_increase_kj_mol=0.,OH_ground_SO_shift_kj_mol=-.833)
    path=tmp_path/'reference.json';path.write_text(json.dumps(value))
    monkeypatch.setenv('MATRIX_BARRIER_REFERENCE_JSON',str(path))
    with pytest.raises(ValueError,match='unchanged OH spin-orbit'):owner.reference()
