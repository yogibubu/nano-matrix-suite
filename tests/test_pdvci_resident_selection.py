import numpy as np
import pytest
from matrix_pdvci.selection import solve_dressed_selected_vci,DressedSelectionSettings


def test_resident_selection_keeps_disconnected_external_states_perturbative():
    h=np.array([[0.,.3,0.],[.3,10.,0.],[0.,0.,100.]])
    d=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,.2]])
    r=solve_dressed_selected_vci(h,((0,),(1,),(2,)),((0,),),selection_properties=(d,),
        settings=DressedSelectionSettings(roots=1,promotion_batch=1,maximum_variational_size=2))
    assert r.converged and set(r.variational_indices)=={0,1}
    np.testing.assert_allclose(r.energies_cm,[5-np.sqrt(25+.09)],atol=1e-13)


def test_resident_selection_stops_at_cap_and_rejects_incompatible_properties():
    h=np.array([[0.,.3,.1],[.3,10.,.2],[.1,.2,30.]])
    r=solve_dressed_selected_vci(h,((0,),(1,),(2,)),((0,),),
        settings=DressedSelectionSettings(roots=1,maximum_variational_size=1))
    assert not r.converged and r.variational_indices==(0,)
    with pytest.raises(ValueError):solve_dressed_selected_vci(h,((0,),(1,),(2,)),((0,),),selection_properties=(np.eye(2),))
    with pytest.raises(ValueError):DressedSelectionSettings(maximum_variational_size=True).validate()


def test_unsafe_resonance_cannot_expand_past_selection_cap():
    with pytest.raises(RuntimeError,match='Resonant products'):
        solve_dressed_selected_vci(np.array([[0.,8.],[8.,10.]]),((0,),(1,)),((0,),),
            settings=DressedSelectionSettings(roots=1,maximum_variational_size=1))
