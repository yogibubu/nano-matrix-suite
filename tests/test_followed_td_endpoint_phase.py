import numpy as np
import pytest
from matrix_apoc.state import StateFingerprint
from matrix_gaussian import td_tracking as owner


def test_endpoint_phase_does_not_replace_a_locally_followed_state(monkeypatch):
    monkeypatch.setattr(owner,'_aligned_ao_pair',lambda *args:(np.eye(2),np.eye(2),np.eye(2),np.eye(2)))
    ref=StateFingerprint(1,np.array([1.,0.,0.,0.]),owner.REPRESENTATION,source='left')
    endpoint=StateFingerprint(1,np.array([-.12,0.,0.,np.sqrt(1-.12**2)]),owner.REPRESENTATION,source='right')
    path=dict(state_tracking='APOC',state_assignment_continuous=True,state_assignment_ambiguous=False,
        state_overlap=.99,state_tracking_overlap_threshold=.70,selected_electronic_state=1)
    result=owner.phase_of_followed_td_endpoint(ref,endpoint,path_qualification=path)
    assert result['phase']==-1 and result['endpoint_overlap']==pytest.approx(.12)
    assert result['assignment_changed'] is False
    assert result['local_path_threshold']==.70
    path['state_assignment_continuous']=False
    with pytest.raises(ValueError,match='locally qualified'):
        owner.phase_of_followed_td_endpoint(ref,endpoint,path_qualification=path)
