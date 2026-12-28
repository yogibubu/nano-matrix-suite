"""Streamed masks equal dense property exclusions, without changing references."""
import io
import numpy as np
import pytest
from property_reference_mask import streamed_contacts,prepare_mask,load_mask
from requalify_cascade import result_from_reference
from matrix_trinity.gvpt2_spectroscopy import _direct_polyad_exclusions


@pytest.mark.parametrize('fortran',[False,True])
def test_streamed_and_dense_exclusions_are_identical(tmp_path,fortran):
    h=np.array([[10.,.2,0.],[.2,20.,1e-12],[0.,1e-12,30.]],order='F' if fortran else 'C')
    states=np.array([[0,0],[1,0],[0,1],[2,0]])
    path=tmp_path/'reference.npz';np.savez(path,states=states,frequencies_cm=[1000.,2000.],block_count=1,
        indices_0=[1,2,3],h_0=h,explicit_resonance_pairs=[[0,3]])
    original=path.read_bytes()
    with np.load(path) as ref:before=_direct_polyad_exclusions(result_from_reference(ref))
    contacts=prepare_mask(tmp_path)
    np.testing.assert_array_equal(contacts,np.array([[0,3],[1,2],[2,1],[3,0]]))
    with np.load(path) as ref:
        prepared=result_from_reference(ref);assert prepared.blocks==()
        assert _direct_polyad_exclusions(prepared)==before
    assert path.read_bytes()==original
    np.testing.assert_array_equal(prepare_mask(tmp_path),contacts)
    # Tiny buffers force the streaming path across row/column boundaries.
    stream=io.BytesIO();np.save(stream,h);stream.seek(0)
    pp=np.concatenate(list(streamed_contacts(stream,np.array([1,2,3]),buffer_bytes=24)))
    assert {tuple(p) for p in pp}=={(1,2),(2,1)}


def test_changed_reference_and_changed_contact_file_are_rejected(tmp_path):
    path=tmp_path/'reference.npz';np.savez(path,states=[[0],[1]],block_count=0,explicit_resonance_pairs=[[0,1]])
    prepare_mask(tmp_path);target=tmp_path/'property_mask/contacts.npy';saved=target.read_bytes();target.write_bytes(b'changed')
    with pytest.raises(ValueError,match='contacts changed'):load_mask(path)
    target.write_bytes(saved);np.savez(path,states=[[0],[1],[2]],block_count=0)
    with pytest.raises(ValueError,match='another reference'):load_mask(path)


def test_nonreciprocal_hamiltonian_is_not_silently_symmetrized(tmp_path):
    np.savez(tmp_path/'reference.npz',states=[[0],[1]],block_count=1,indices_0=[0,1],h_0=[[0.,.1],[0.,1.]])
    with pytest.raises(ValueError,match='Nonreciprocal'):prepare_mask(tmp_path)
