"""Model-space masks retain explicit zero elements and exact direct contacts."""
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_trinity.gvpt2_spectroscopy import _direct_polyad_exclusions


def test_zero_explicit_contacts_threshold_and_nontransitive_masks():
    states=((0,0),(1,0),(0,1),(2,0))
    h=np.array([[1.,1.1e-12,0.],[1.1e-12,2.,1e-12],[0.,1e-12,3.]])
    r=SimpleNamespace(states=states,direct_resonance_states=[(states[0],states[3])],blocks=[dict(indices=[1,2,3],hamiltonian_cm=h)])
    actual=_direct_polyad_exclusions(r)
    assert actual=={states[0]:frozenset((states[0],states[3])),states[1]:frozenset((states[1],states[2])),states[2]:frozenset((states[1],states[2])),states[3]:frozenset((states[0],states[3]))}
    assert states[0] not in actual[states[1]]


def test_duplicate_explicit_edges_and_block_edges_are_idempotent():
    states=((0,),(1,),(2,))
    pair=(states[0],states[1])
    r=SimpleNamespace(states=states,direct_resonance_states=[pair,pair,pair[::-1]],blocks=[dict(indices=[0,1],hamiltonian_cm=np.ones((2,2)),direct_resonance_states=[pair])])
    assert _direct_polyad_exclusions(r)=={states[0]:frozenset(states[:2]),states[1]:frozenset(states[:2]),states[2]:frozenset((states[2],))}
    r.direct_resonance_states=[(states[0],(3,))]
    with pytest.raises(ValueError,match='absent state'):_direct_polyad_exclusions(r)
