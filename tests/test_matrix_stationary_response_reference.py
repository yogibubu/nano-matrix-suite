"""The response reference closes residuals without replacing user SCF settings."""
import numpy as np
import pytest
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.response_reference import stationary_response_reference

X=np.array([[0.,0.,0.],[1.21,.02,.01],[-.59,.94,.03],[-.59,-.94,-.01]])


def test_newton_reference_closes_default_fock_without_changing_tolerances():
    c=GFN2Calculator(('C','O','H','H'))
    settings=(c.scf_energy_tolerance_hartree,c.scf_mixer_tolerance,c.scf_wavefunction_tolerance_electron)
    r,d=stationary_response_reference(c,X)
    assert d['fock_closure_residuals_hartree'][0]>1e-8
    assert d['fock_closure_residuals_hartree'][-1]<1e-10
    assert d['newton_corrections']==1
    assert settings==(c.scf_energy_tolerance_hartree,c.scf_mixer_tolerance,c.scf_wavefunction_tolerance_electron)
    s=r.orbital_state
    np.testing.assert_allclose(s.coefficients.T@s.overlap@s.coefficients,np.eye(s.nao),atol=1e-12)
    assert np.trace(r.density@s.overlap)==pytest.approx(s.electron_count,abs=1e-10)


def test_rejected_scf_trial_cannot_change_the_response_reference():
    c=GFN2Calculator(('C','O','H','H'))
    r,_=stationary_response_reference(c,X)
    c.evaluate(X+np.arange(12).reshape(4,3)*.001,compute_bond_orders=False)
    repeated,d=stationary_response_reference(c,X)
    np.testing.assert_allclose(r.gradient_hartree_per_bohr,repeated.gradient_hartree_per_bohr,atol=1e-12,rtol=0)
    assert repeated.energy_hartree==pytest.approx(r.energy_hartree,abs=1e-13)
    assert d['initial_guess_policy']=='independent_reference'


def test_failed_reference_closure_is_not_accepted_or_hidden():
    c=GFN2Calculator(('C','O','H','H'))
    with pytest.raises(RuntimeError,match='did not close'):
        stationary_response_reference(c,X,maximum_corrections=0)


def test_closed_shell_selection_is_fixed_across_a_real_threshold_crossing():
    from matrix_gfn2.stda import grimme_xtb_stda,freeze_closed_shell_stda_selection
    x=np.array([[0.,0.,0.],[1.21,.02,.01],[-.58,.94,.03],[-.76,-1.30,-.05],[-1.82,-1.1,0.],[-.5,-1.86,.88],[-.5,-1.89,-.90]])
    c=GFN2Calculator(('C','O','H','C','H','H','H'))
    ground,_=stationary_response_reference(c,x)
    initial=freeze_closed_shell_stda_selection(ground.orbital_state,grimme_xtb_stda(ground.orbital_state,roots=6))
    v=np.random.default_rng(291).normal(size=21);v/=np.linalg.norm(v)
    moved,_=stationary_response_reference(c,x+.005/1.8897261254578281*v.reshape(7,3))
    dynamic=grimme_xtb_stda(moved.orbital_state,roots=6)
    frozen=grimme_xtb_stda(moved.orbital_state,roots=6,selection_reference=initial)
    assert dynamic.amplitudes.shape[1] != initial.amplitudes.shape[1]
    assert frozen.amplitudes.shape[1] == initial.amplitudes.shape[1]
    assert frozen.selection == initial.selection
    np.testing.assert_array_equal(frozen.occupied_orbitals,initial.occupied_orbitals)
    np.testing.assert_array_equal(frozen.virtual_orbitals,initial.virtual_orbitals)
    assert max(frozen.residual_norms_hartree)<1e-10


def test_spin_flip_selection_keeps_the_accepted_configuration_roles():
    from matrix_gfn2.sf_tda import SFTDASelectionPolicy,grimme_xtb_sf_tda
    c=GFN2Calculator(('C','O','H','H'),multiplicity=3)
    r,_=stationary_response_reference(c,X)
    initial=grimme_xtb_sf_tda(r.orbital_state,roots=3,tolerance_hartree=1e-10)
    policy=SFTDASelectionPolicy(frozen_selection=initial.selection_reference)
    moved,_=stationary_response_reference(c,X+np.arange(12).reshape(4,3)*.0001)
    frozen=grimme_xtb_sf_tda(moved.orbital_state,roots=3,selection_policy=policy,tolerance_hartree=1e-10)
    assert frozen.selection_reference == initial.selection_reference
    assert frozen.amplitudes.shape==initial.amplitudes.shape
