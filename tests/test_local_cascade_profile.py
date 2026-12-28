"""Localized broadening retains the full Gaussian result to floating precision."""
import numpy as np
import pytest
from replay_verified_cascade import profile


def test_local_sorted_profile_matches_dense_nonuniform_grid_and_boundary_tails():
    rng=np.random.default_rng(7281)
    grid=np.r_[np.linspace(0.,1000.,1001),np.linspace(1001.,2000.,517)]
    gaps=np.r_[rng.uniform(-100.,2100.,700),-50.,2049.,0.,2000.]
    weights=rng.random((2,len(gaps)));weights[:,::13]=0.
    sigma=10./np.sqrt(8*np.log(2))
    dense=weights@(np.exp(-.5*((gaps[:,None]-grid[None,:])/sigma)**2)/(sigma*np.sqrt(2*np.pi)))
    np.testing.assert_allclose(profile(gaps,weights,grid),dense,atol=5e-15,rtol=2e-14)


def test_all_zero_lines_and_empty_inventory_have_zero_profiles():
    grid=np.arange(10.)
    np.testing.assert_array_equal(profile(np.array([3.]),np.zeros((2,1)),grid),np.zeros((2,10)))
    np.testing.assert_array_equal(profile(np.array([]),np.zeros((2,0)),grid),np.zeros((2,10)))
    with pytest.raises(ValueError,match='increasing'):
        profile(np.array([]),np.zeros((2,0)),grid[::-1])
