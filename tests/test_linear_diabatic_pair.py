"""A fixed diabatic lambda is not a constant adiabatic derivative coupling."""
import numpy as np
import pytest
from matrix_dvr.even_spectral_pair import fit_even_spectral_pair
from matrix_dvr.linear_diabatic_pair import LinearDiabaticPair


def test_linear_reconstruction_preserves_adiabatic_energies_without_double_counting():
    q=np.linspace(-1.,1.,17);coupling=70.
    diagonal=np.column_stack([400*q*q,1000.+700*q*q])
    original=np.zeros((len(q),2,2));original[:,0,0]=diagonal[:,0];original[:,1,1]=diagonal[:,1]
    original[:,0,1]=original[:,1,0]=coupling*q
    pair,origin=fit_even_spectral_pair(q,np.linalg.eigvalsh(original),degree=8)
    model=LinearDiabaticPair(pair,np.array([origin,origin]),coupling)
    dense=np.linspace(-1.,1.,101);matrix=model.evaluate(dense)
    np.testing.assert_allclose(np.linalg.eigvalsh(matrix),pair.evaluate(dense)+origin,atol=1e-10)
    np.testing.assert_allclose(matrix[:,0,1],coupling*dense,atol=0)
    np.testing.assert_allclose(matrix[:,0,0],400*dense*dense,atol=.003)
    assert model.qualify()['derivative_coupling_assumed_constant'] is False


def test_composite_energy_order_reversal_preserves_state_identities():
    q=np.linspace(-1.,1.,17);pair,origin=fit_even_spectral_pair(q,
        np.column_stack([400*q*q,1000.+700*q*q]),degree=6)
    model=LinearDiabaticPair(pair,np.array([2000.,0.]),50.)
    atzero=model.evaluate([0.])[0]
    np.testing.assert_allclose(np.diag(atzero),[2000.,1000.],atol=1e-9)
    np.testing.assert_allclose(model.evaluate([-.4])[0],np.diag([1.,-1.])@model.evaluate([.4])[0]@np.diag([1.,-1.]),atol=1e-10)
    with pytest.raises(ValueError,match='complete DVR domain'):
        LinearDiabaticPair(pair,np.array([0.,0.]),1000.).qualify()
    with pytest.raises(ValueError,match='cannot cross'):
        LinearDiabaticPair(pair,np.array([1100.,0.]),10.).qualify()
