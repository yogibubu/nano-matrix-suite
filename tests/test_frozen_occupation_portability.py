import importlib,json
from pathlib import Path
import numpy as np
import pytest
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy


@pytest.fixture
def packet(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
    owner=importlib.import_module('qualify_adiabatic_lam_sam_oracle')
    monkeypatch.setattr(owner.coupled,'OUT',tmp_path)
    states=np.array([[0,0],[1,0],[0,1],[2,0],[1,1],[0,2]])
    model=HDCPolynomialEnergy(1000.,np.array([200.,300.]),np.array([[-1.,.3],[.3,-2.]]))
    weights=np.ones((8,len(states)))
    np.savez(tmp_path/'frozen_WL_measure.npz',states=states,weights=weights)
    meta=dict(fingerprint='original',converged=True,measurement_complete=True)
    (tmp_path/'frozen_WL_measure.json').write_text(json.dumps(meta))
    (tmp_path/'author_wagner').mkdir()
    np.savez(tmp_path/'author_wagner/wagner_request.npz',A=model.energies(states))
    return owner,tmp_path,states,model,weights


def test_portability_accepts_roundoff_preserving_original_weights_and_hash(packet):
    owner,path,states,model,weights=packet
    shifted=HDCPolynomialEnergy(model.zero_point_cm+1e-12,model.fundamentals_cm,model.x_matrix_cm)
    observed,metadata=owner.portable_frozen_measure(shifted,states,2,path)
    np.testing.assert_array_equal(observed,weights)
    assert metadata['fingerprint']=='original'
    assert json.loads((path/'frozen_WL_measure.json').read_text())['fingerprint']=='original'


def test_portability_rejects_a_physically_changed_polynomial(packet):
    owner,path,states,model,_=packet
    changed=HDCPolynomialEnergy(model.zero_point_cm,model.fundamentals_cm+.001,model.x_matrix_cm)
    with pytest.raises(ValueError,match='roundoff'):
        owner.portable_frozen_measure(changed,states,2,path)


def test_portability_requires_identical_occupations_and_converged_measure(packet):
    owner,path,states,model,_=packet
    with pytest.raises(ValueError,match='identical'):
        owner.portable_frozen_measure(model,states[::-1],2,path)
    meta=json.loads((path/'frozen_WL_measure.json').read_text());meta['converged']=False
    (path/'frozen_WL_measure.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='qualified'):
        owner.portable_frozen_measure(model,states,2,path)
