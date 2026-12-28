import numpy as np
import pytest
from matrix_pyscf.reference_state import retain_response_orbitals


def frame():
    return dict(source_sha256='a'*64,coefficients=np.eye(3),
        orbital_energies=np.array([-.8,.2,.2]),occupations=np.array([2.,0.,0.]),
        symmetry_labels=np.array([0,1,1]))


def test_restore_preserves_degenerate_orbital_frame(tmp_path):
    inputs=frame();path=tmp_path/'orbitals.npz'
    saved=retain_response_orbitals(path,**inputs)
    rotated=inputs.copy();rotation=np.array([[1.,0,0],[0,0,1.],[0,-1.,0]])
    rotated['coefficients']=rotated['coefficients']@rotation
    restored=retain_response_orbitals(path,**rotated)
    np.testing.assert_array_equal(restored['coefficients'],inputs['coefficients'])
    assert restored['reference_sha256']==saved['reference_sha256']
    assert not restored['legacy_requires_qualification']
    with pytest.raises(ValueError,match='different electronic'):
        retain_response_orbitals(path,source_sha256='b'*64)


def test_mutated_checkpoint_is_rejected(tmp_path):
    path=tmp_path/'orbitals.npz';retain_response_orbitals(path,**frame())
    with np.load(path) as data:values=dict(data)
    values['coefficients'][0,0]=-1.
    np.savez(path,**values)
    with pytest.raises(ValueError,match='have changed'):
        retain_response_orbitals(path,source_sha256='a'*64)


def test_legacy_requires_explicit_residual_qualification(tmp_path):
    path=tmp_path/'orbitals.npz';f=frame()
    np.savez(path,coefficients=f['coefficients'],energies=f['orbital_energies'],
        occupations=f['occupations'],irreps=f['symmetry_labels'],fchk_sha256=f['source_sha256'])
    with pytest.raises(ValueError,match='explicit response qualification'):
        retain_response_orbitals(path,source_sha256=f['source_sha256'])
    legacy=retain_response_orbitals(path,source_sha256=f['source_sha256'],allow_legacy=True)
    assert legacy['legacy_requires_qualification']
