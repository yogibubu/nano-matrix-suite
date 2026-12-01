import numpy as np
import pytest
from scipy.linalg import eigh

from matrix_trinity.vibronic_independent_modes import (
    solve_independent_native_modes,independent_mode_energies,EnergyCorrectedSpectatorObservable,harmonic_mode_states,
)
from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import FiniteVibrationalStates
from matrix_trinity.vibronic_sparse import SparseSpectatorObservable
from matrix_trinity.vibronic_spectral_cache import PreparedGaussianSpectrum


def test_independent_slices_preserve_origin_order_and_wavefunctions():
    w=np.array([100.,160.,230.])
    potential=lambda q:3000.+.5*np.sum(w*q*q,axis=1)+7*q[:,0]*q[:,2]
    states=solve_independent_native_modes(w,potential,potential_identifier='harmonic with cross term',
        modes=[2,0],maximum_quanta=8,quadrature_points=24)
    for state,index in zip(states,[2,0]):
        np.testing.assert_allclose(state.energies_cm,w[index]*(np.arange(9)+.5),atol=1e-10)
        assert state.diagnostics['mode_index']==index
        assert state.diagnostics['one_dimensional_wavefunctions_retained']
        assert not state.eigenvectors.flags.writeable
    np.testing.assert_allclose(independent_mode_energies(states,[[1,2],[0,0]]),
                               [1.5*w[2]+2.5*w[0],.5*(w[2]+w[0])])
    with pytest.raises(ValueError,match='ladder'):
        independent_mode_energies(states,[[9,0]])


def test_quartic_slice_matches_independent_ladder_operator():
    states=solve_independent_native_modes([100.],lambda q:50*q[:,0]**2+2*q[:,0]**4,
        potential_identifier='quartic',maximum_quanta=12,quadrature_points=32)
    q=np.diag(np.sqrt(np.arange(1,18)/2),1);q=q+q.T
    matrix=np.diag(100*(np.arange(13)+.5))+2*np.linalg.matrix_power(q,4)[:13,:13]
    expected=np.linalg.eigvalsh(matrix)
    np.testing.assert_allclose(states[0].energies_cm,expected,atol=1e-10)


def fixture():
    angle=.2;j=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    model=HarmonicVibronicModel(np.array([100.,150.]),np.array([110.,140.]),j,
        np.array([.4,.7]),400.,np.zeros(3),np.zeros((3,2)))
    initial=FiniteVibrationalStates(np.array([[0,0]]),np.array([125.]),np.ones((1,1)),
        model.final_frequencies_cm,{})
    h=build_native_modal_hamiltonian([100.],lambda q:50*q[:,0]**2,potential_identifier='harmonic',
        maximum_total_quanta=8,maximum_harmonic_energy_cm=800.,quadrature_points=24)
    e,v=eigh(h.matrix_cm.toarray())
    spectrum=PreparedGaussianSpectrum(e,v,None,h.fingerprint,{})
    base=SparseSpectatorObservable(model,initial,h,np.array([0]),[.001,0,0],
        gaussian_sigma_cm=30.,prepared_spectrum=spectrum)
    states=solve_independent_native_modes([150.],lambda q:75*q[:,0]**2,
        potential_identifier='bath',maximum_quanta=8,quadrature_points=24)
    return base,states


def test_energy_adapter_recovers_harmonic_limit_with_duschinsky():
    base,states=fixture()
    adapter=EnergyCorrectedSpectatorObservable(base,states,initial_energy_shift_cm=0.)
    rows=np.arange(5)[:,None]
    np.testing.assert_allclose(adapter.anharmonic(rows),base.anharmonic(rows),rtol=2e-12,atol=1e-28)
    np.testing.assert_allclose(adapter.reference_anharmonic(rows),base.anharmonic(rows),rtol=2e-12,atol=1e-28)
    assert adapter.anharmonic(np.empty((0,1),int)).shape==(0,)
    assert not adapter.diagnostics['one_dimensional_overlap_corrections_included']
    assert base.persistent_model_key!=adapter.model_key


def test_energy_adapter_includes_both_zpe_and_explicit_initial_shift():
    base,states=fixture();s=states[0]
    shifted=FiniteVibrationalStates(s.basis,s.energies_cm+7.+3*np.arange(9)**2,
        s.eigenvectors,s.frequencies_cm,{})
    adapter=EnergyCorrectedSpectatorObservable(base,[shifted],initial_energy_shift_cm=11.,maximum_cached_states=1)
    rows=np.array([[0],[1],[2],[0]])
    doorway=base.conditional_doorways(rows)
    targets=doorway['initial_energy_cm']+11.-shifted.energies_cm[rows[:,0]]
    expected=base.prepared_spectrum.evaluate(doorway['source_hartree'],targets,sigma_cm=base.sigma,
        tolerance_per_strength=base.uniform_density_tolerance)['densities_per_cm']
    np.testing.assert_allclose(adapter.anharmonic(rows),expected,rtol=2e-13)
    np.testing.assert_allclose(adapter.anharmonic(rows[::-1]),expected[::-1],rtol=2e-13)
    with pytest.raises(ValueError,match='ladder'):adapter.anharmonic(np.array([[10]]))


def test_independent_solver_rejects_invalid_modes_and_budgets():
    with pytest.raises(ValueError,match='indices'):
        solve_independent_native_modes([100.],lambda q:q[:,0]**2,potential_identifier='bad',modes=[0,0])
    with pytest.raises(MemoryError):
        solve_independent_native_modes([100.]*100,lambda q:q[:,0]**2,potential_identifier='guard',maximum_workspace_bytes=1)


def test_mixed_harmonic_and_diagonal_ladders_share_absolute_energy_convention():
    harmonic=harmonic_mode_states(100.,maximum_quanta=8)
    diagonal=solve_independent_native_modes([150.],lambda q:75*q[:,0]**2+q[:,0]**4,
        potential_identifier='diagonal quartic',maximum_quanta=8,quadrature_points=24)[0]
    rows=np.array([[0,0],[2,3]])
    np.testing.assert_allclose(independent_mode_energies([harmonic,diagonal],rows),
        [50+diagonal.energies_cm[0],250+diagonal.energies_cm[3]])
