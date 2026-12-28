import numpy as np
import pytest
from matrix_gfn2.response_embedding import TDAPoleResponse
from matrix_gfn2.optical_residue_scaling import EnergySeparatedDipoleScaling
from matrix_gfn2.sf_tda import HARTREE_TO_EV


def test_identity_and_causal_static_polarizability_use_the_same_residues():
    poles=TDAPoleResponse(np.array([2.,4.,6.])/HARTREE_TO_EV,
                          [[1.,.2,0.],[0.,1.,.3],[.2,0.,1.]])
    identity=EnergySeparatedDipoleScaling().apply(poles)
    np.testing.assert_array_equal(identity.energies_hartree,poles.energies_hartree)
    np.testing.assert_array_equal(identity.transition_dipoles_au,poles.transition_dipoles_au)
    model=EnergySeparatedDipoleScaling(4.,.6,4.2,.4)
    corrected=model.apply(poles)
    np.testing.assert_allclose(corrected.oscillator_strengths,
                               model.weights(poles.energies_hartree)*poles.oscillator_strengths)
    # At zero frequency the isotropic response is sum(f_n/E_n^2).
    expected=np.sum(corrected.oscillator_strengths/corrected.energies_hartree**2)
    actual=np.trace(corrected.polarizability(0.,1e-10)).real/3
    np.testing.assert_allclose(actual,expected,rtol=1e-13)
    assert corrected.oscillator_strengths.min()>0


def test_energy_derivatives_and_asymptotic_limits():
    model=EnergySeparatedDipoleScaling(4.,.6,4.2,.4)
    energy=np.array([3.9,4.2,4.5])/HARTREE_TO_EV
    weight,first,second=model.weight_derivatives(energy)
    step=1e-7
    np.testing.assert_allclose(first,(model.weights(energy+step)-model.weights(energy-step))/(2*step),rtol=1e-8)
    np.testing.assert_allclose(second,(model.weight_derivatives(energy+step)[1]-model.weight_derivatives(energy-step)[1])/(2*step),rtol=1e-8,atol=1e-8)
    assert np.all(weight>0)
    np.testing.assert_allclose(model.weights(np.array([0.,100.])/HARTREE_TO_EV),[4.,.6],atol=1e-8)
    with pytest.raises(ValueError):EnergySeparatedDipoleScaling(-1.,1.)


def test_unequal_amplitudes_require_an_explicit_physical_center():
    with pytest.raises(ValueError,match='explicit crossover'):
        EnergySeparatedDipoleScaling(2.,.5)
    constant=EnergySeparatedDipoleScaling(2.,2.)
    weight,first,second=constant.weight_derivatives(np.array([.1,.2]))
    np.testing.assert_array_equal(weight,[2.,2.])
    np.testing.assert_array_equal(first,[0.,0.])
    np.testing.assert_array_equal(second,[0.,0.])
