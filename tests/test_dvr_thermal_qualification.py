import numpy as np
import pytest
from matrix_trinity.dvr_thermal_qualification import qualify_promoted_coordinate_sequence


def field(n):
    h=np.diag(np.arange(n)*500.)
    return dict(initial=dict(dvr_hamiltonian_cm=h),
        final=dict(dvr_hamiltonian_cm=h+25000*np.eye(n)),
        optical=dict(dvr_dipoles_au=np.array([[np.eye(n),np.zeros((n,n)),np.zeros((n,n))]])),
        dvr_audit=dict(retained_count=n))


def test_promoted_axis_thermal_trace_matches_one_exact_vertical_line():
    grid=np.arange(24500.,25501.,5.)
    result=qualify_promoted_coordinate_sequence([field(4),field(8)],grid,
        relative_tolerance=1.e-5,relative_l1_tolerance=1.e-10,
        maximum_steps=64,checkpoint_steps=4)
    assert result['status']=='PASS'
    expected=np.exp(-.5*((grid-25000)/50)**2)/(np.sqrt(2*np.pi)*50)
    np.testing.assert_allclose(result['profiles'][-1],expected,atol=2.e-12)
    assert result['records'][-1]['thermal']['all_initial_levels_retained']
    assert result['new_electronic_solves']==0


def test_single_basis_cannot_claim_convergence():
    with pytest.raises(ValueError):
        qualify_promoted_coordinate_sequence([field(4)],[24900.,25000.,25100.])
