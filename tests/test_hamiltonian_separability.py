"""Exact separability includes metric terms and never drops a weak connector."""
import numpy as np
from matrix_trinity.gvpt2_spectroscopy import _hamiltonian_mode_components,_separable_fundamental


def test_potential_and_metric_terms_define_distinct_components():
    cubic=np.zeros((5,)*3);quartic=np.zeros((5,)*4)
    metric1=np.zeros_like(cubic);metric2=np.zeros_like(quartic)
    cubic[0,1,1]=.2;metric2[2,2,3,3]=.1
    labels=_hamiltonian_mode_components(cubic,quartic,metric1,metric2)
    assert labels[0]==labels[1] and labels[2]==labels[3]
    assert len(set(labels))==3


def test_arbitrarily_weak_connector_prevents_spectator_reduction():
    cubic=np.zeros((3,)*3);quartic=np.zeros((3,)*4)
    quartic[0,1,2,2]=np.nextafter(0.,1.)
    labels=_hamiltonian_mode_components(cubic,quartic,np.zeros_like(cubic),np.zeros_like(quartic))
    assert len(set(labels))==1
    assert _separable_fundamental([2,0,0],[2,1,0],labels) is None


def test_only_ground_active_component_with_unchanged_spectators_is_cold():
    labels=np.array([0,1,1])
    assert _separable_fundamental([4,0,0],[4,0,1],labels)==(2,False)
    assert _separable_fundamental([4,0,1],[4,0,0],labels)==(2,True)
    assert _separable_fundamental([4,1,0],[4,1,1],labels) is None
    assert _separable_fundamental([4,0,0],[3,0,1],labels) is None
