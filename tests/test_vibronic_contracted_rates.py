import numpy as np
import pytest
from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct
from matrix_trinity.vibronic_contracted_rates import ContractedSpectatorObservable
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import FiniteVibrationalStates
from matrix_trinity.vibronic_spectral_cache import PreparedGaussianSpectrum
from matrix_trinity.vibronic_independent_modes import EnergyCorrectedSpectatorObservable,harmonic_mode_states
from matrix_trinity.vibronic_independent_modes import qualify_independent_ladders


def fixture():
    f=np.array([100.,120.,140.])
    model=HarmonicVibronicModel(f,f,np.eye(3),np.array([.3,.2,.1]),0.,np.zeros(3),np.zeros((3,3)))
    initial=FiniteVibrationalStates(np.zeros((1,3),int),np.array([180.]),np.ones((1,1)),f,{})
    basis=np.arange(2)[:,None];vectors=np.diag([1.,1j])
    product=ContractedModeProduct(np.array([50.,150.]),vectors,np.array([60.,180.]),400.)
    spectrum=PreparedGaussianSpectrum(np.array([110.,210.,230.,330.]),np.eye(4),None,'test-exact-product',{})
    obs=ContractedSpectatorObservable(model,initial,basis,[0],basis,[1],vectors,product,spectrum,.02j,
        kind='absorption',gaussian_sigma_cm=21.,maximum_workspace_bytes=2**20)
    return obs,basis,vectors


def test_contracted_packet_keeps_complex_phases_and_matches_direct_overlap():
    obs,basis,vectors=fixture();rows=np.array([[0],[1],[2]])
    doorway=obs.conditional_doorways(rows)
    again=obs.conditional_doorways(rows)
    assert again['source_hartree'] is doorway['source_hartree']
    assert not again['source_hartree'].flags.writeable
    assert obs.diagnostics['conditional_packet_cache_hits']==1
    for column,row in enumerate(rows):
        overlap=obs.kernel.evaluate(obs.spectator_modes,row)@obs.initial.eigenvectors[:,0]
        modal=vectors.conj().T@overlap.reshape(2,2)
        packet=obs.coupling_hartree*obs.product.project(modal.reshape(-1,1))[:,0]
        np.testing.assert_allclose(doorway['source_hartree'][:,column],packet,atol=2e-17)
    expected=obs.prepared_spectrum.evaluate(doorway['source_hartree'],
        doorway['initial_energy_cm']-doorway['spectator_energies_cm'],sigma_cm=obs.sigma,
        tolerance_per_strength=1e-18,workers=1)['densities_per_cm']
    np.testing.assert_allclose(obs.anharmonic(rows),expected,atol=1e-20)
    np.testing.assert_allclose(obs.anharmonic(rows),expected,atol=1e-20)
    with pytest.raises(ValueError):obs.conditional_doorways(np.array([[-1]]))


def test_harmonic_ladder_adapter_reproduces_contracted_observable():
    obs,_,_=fixture();rows=np.array([[0],[1],[2]])
    adapter=EnergyCorrectedSpectatorObservable(obs,[harmonic_mode_states(140.,maximum_quanta=4)],initial_energy_shift_cm=0.)
    np.testing.assert_allclose(adapter.anharmonic(rows),obs.anharmonic(rows),rtol=2e-14,atol=1e-20)
    assert adapter.diagnostics['one_dimensional_overlap_corrections_included'] is False


def test_independent_ladder_prefix_handles_phase_and_row_order():
    from dataclasses import replace
    left=harmonic_mode_states(140.,maximum_quanta=3)
    expanded=harmonic_mode_states(140.,maximum_quanta=5)
    order=np.array([3,1,0,5,4,2]);vectors=expanded.eigenvectors[order].astype(complex)
    vectors*=np.exp(1j*np.arange(6))[None,:]
    energies=expanded.energies_cm.copy();energies[3]+=.1
    right=replace(expanded,basis=expanded.basis[order],eigenvectors=vectors,energies_cm=energies)
    result=qualify_independent_ladders([left],[right],[3],energy_tolerance_cm=.01,minimum_fidelity=.9999)
    assert result['maximum_qualified_occupations'].tolist()==[2]
    np.testing.assert_allclose(result['modes'][0]['fidelities'],1.,atol=1e-15)
    with pytest.raises(ValueError):
        qualify_independent_ladders([left],[right],[4],energy_tolerance_cm=.01,minimum_fidelity=.9999)
