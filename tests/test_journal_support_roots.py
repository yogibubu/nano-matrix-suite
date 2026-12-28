"""Unused auxiliary occupations must not seed further automatic enlargements."""
import numpy as np
import pytest
from journal_support_roots import journal_roots


def test_roots_are_used_endpoints_and_cold_controls_not_auxiliary_states(tmp_path):
    source=np.array([[0,0],[1,0],[0,1],[2,0],[3,0]])
    states=np.r_[source,[[4,0],[5,0],[6,0],[0,4]]];folder=tmp_path/'bare_parts';folder.mkdir()
    np.savez(folder/'part_00000000.npz',identity='source',pairs=[[1,3]])
    roots,paths,rows=journal_roots(states,source,'source',tmp_path)
    np.testing.assert_array_equal(roots,source[:4]);assert rows==1 and len(paths)==1
    assert not any(np.array_equal(s,[6,0]) for s in roots)


def test_wrong_identity_and_changed_prefix_cannot_restrict_roots(tmp_path):
    states=np.array([[0],[1],[2]]);folder=tmp_path/'bare_parts';folder.mkdir()
    np.savez(folder/'part_00000000.npz',identity='wrong',pairs=[[0,1]])
    with pytest.raises(ValueError,match='identity'):journal_roots(states,states,'right',tmp_path)
    with pytest.raises(AssertionError):journal_roots(states,states[::-1],'wrong',tmp_path)
