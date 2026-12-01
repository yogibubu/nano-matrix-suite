import numpy as np
import pytest
from matrix_trinity.common_mode_vci import CommonVCIStates
from matrix_trinity import common_vci_lines, common_vci_nonradiative_rate
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR


def states(energy, vectors):
    z=np.zeros_like(vectors,dtype=complex)
    return CommonVCIStates(np.arange(len(vectors))[:,None],np.asarray(energy),
        (vectors,z,z),'same-DVR-coordinate',{})


def test_same_finite_common_vci_lines_feed_ti_and_td():
    a=states([50.],np.array([[1.],[0.],[0.]]))
    theta=.3
    u=np.array([[np.cos(theta),-np.sin(theta),0.],[np.sin(theta),np.cos(theta),0.],[0.,0.,1.]])
    b=states([60.,140.,220.],u)
    args=dict(electronic_gap_cm=-90.,coupling_hartree=[1e-5],gaussian_sigma_cm=10.)
    ti=common_vci_nonradiative_rate(a,b,**args)
    td=common_vci_nonradiative_rate(a,b,**args,method='TD',times_fs=np.arange(16385)*.25)
    expected=GOLDEN_RULE_FACTOR*1e-10*np.sin(theta)**2/(10*np.sqrt(2*np.pi))
    assert ti['rate_s_1'] == pytest.approx(expected,rel=1e-12)
    assert td['rate_s_1'] == pytest.approx(ti['rate_s_1'],rel=1e-10)
    assert not ti['diagnostics']['Duschinsky_overlap_used']
    assert common_vci_lines(a,b,electronic_gap_cm=-90.)['strengths'].sum() == pytest.approx(1.)
    with pytest.raises(ValueError,match='sum to one'):
        common_vci_lines(a,b,electronic_gap_cm=-90.,initial_populations=[.8])
    with pytest.raises(MemoryError):
        common_vci_nonradiative_rate(a,b,**args,method='TD',times_fs=np.arange(17)*.25,maximum_workspace_bytes=1)
