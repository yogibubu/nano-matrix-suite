import numpy as np
import pytest
from scipy.constants import Boltzmann,c,h
from matrix_trinity.collisional_energy_transfer import exponential_collision_generator,collision_populations
from matrix_trinity.collisional_energy_transfer import exponential_detector_population
from matrix_trinity.collisional_energy_transfer import single_exponential_down_generator


def test_single_exponential_down_two_grain_closed_form():
    e = np.array([0., 100.]); temperature = 313.; alpha = 200.; frequency = 2e6
    r = np.exp(-100/alpha)
    equilibrium_ratio = 3*np.exp(-h*c*100*100/(Boltzmann*temperature))
    expected_down = frequency*r/(1+r*equilibrium_ratio)
    expected_up = expected_down*equilibrium_ratio
    actual = single_exponential_down_generator(e, np.log([1., 3.]),
        bath_temperature_K=temperature, downward_scale_cm=alpha,
        collision_frequency_s_inverse=frequency).toarray()
    np.testing.assert_allclose(actual, [[-expected_up, expected_down], [expected_up, -expected_down]], rtol=1e-14)


def test_single_exponential_down_conservation_balance_and_shape():
    e = np.arange(0., 5001., 100.); logrho = np.log1p(e)**2
    frequency = 2e6; alpha = 300.
    G = single_exponential_down_generator(e, logrho, bath_temperature_K=313.,
        downward_scale_cm=alpha, collision_frequency_s_inverse=frequency).toarray()
    P = G/frequency+np.eye(len(e))
    assert P.min() >= -1e-15
    np.testing.assert_allclose(P.sum(0), 1., atol=1e-13)
    logpi = logrho-h*c*100*e/(Boltzmann*313.)
    pi = np.exp(logpi-logpi.max()); pi /= pi.sum()
    np.testing.assert_allclose(P*pi[None, :], P.T*pi[:, None], rtol=1e-12, atol=1e-15)
    assert np.max(-np.diag(G)) <= frequency*(1+1e-14)
    # Pair normalization retains the exponential downward row shape.
    np.testing.assert_allclose(P[10, 12:]/P[10, 11:-1], np.exp(-100/alpha), rtol=1e-12)
    zero = single_exponential_down_generator(e, logrho, bath_temperature_K=313.,
        downward_scale_cm=alpha, collision_frequency_s_inverse=0.)
    assert zero.nnz == 0


def test_single_exponential_down_handles_tiny_state_mass_without_overflow():
    G = single_exponential_down_generator([0., 100., 200.], [-1000., 0., 2.],
        bath_temperature_K=313., downward_scale_cm=300., collision_frequency_s_inverse=1.)
    assert np.all(np.isfinite(G.data))
    np.testing.assert_allclose(np.asarray(G.sum(0)), 0., atol=1e-14)


def test_reversible_kernel_conserves_and_respects_attempt_frequency():
    e=np.arange(0.,5001.,100.);logrho=np.log1p(e)**2
    G=exponential_collision_generator(e,logrho,bath_temperature_K=313.,
        mean_proposal_loss_cm=200.,collision_attempt_rate_s_inverse=2e6).toarray()
    pi=np.exp(logrho-h*c*100*e/(Boltzmann*313));pi/=pi.sum()
    assert np.max(abs(G.sum(0)))<1e-9
    assert np.max(-np.diag(G))<=2e6
    flux=G*pi[None,:]
    assert np.allclose(flux,flux.T,atol=1e-11,rtol=1e-12)
    assert np.max(abs(G@pi))/np.max(-np.diag(G))<5e-15


def test_two_cell_solution_and_zero_collision_limit():
    e=np.array([0.,100.]);p=np.array([0.,1.]);t=np.array([0.,1e-6,1e-4])
    G=exponential_collision_generator(e,np.zeros(2),bath_temperature_K=313.,
        mean_proposal_loss_cm=200.,collision_attempt_rate_s_inverse=2e6)
    q=G.toarray();up=q[1,0];down=q[0,1];eq=up/(up+down)
    calculated=collision_populations(G,p,t)
    assert np.allclose(calculated[:,1],eq+(1-eq)*np.exp(-(up+down)*t))
    zero=exponential_collision_generator(e,np.zeros(2),bath_temperature_K=313.,
        mean_proposal_loss_cm=200.,collision_attempt_rate_s_inverse=0.)
    assert np.array_equal(collision_populations(zero,p,t),np.repeat(p[None,:],3,axis=0))


def test_nonuniform_grid_rejected():
    with pytest.raises(ValueError,match='uniform'):
        exponential_collision_generator([0.,100.,250.],[0.,1.,2.],bath_temperature_K=313.,
            mean_proposal_loss_cm=200.,collision_attempt_rate_s_inverse=2e6)


def test_causal_detector_matches_analytic_exponential_signal():
    from scipy.sparse import csc_matrix
    k=2e5;tau=2.5e-6;t=6.8e-6
    G=csc_matrix([[0.,k],[0.,-k]])
    signal=exponential_detector_population(G,[0.,1.],t,tau)
    upper=(np.exp(-k*t)-np.exp(-t/tau))/(1-k*tau)
    np.testing.assert_allclose(signal,[1-np.exp(-t/tau)-upper,upper],rtol=1e-13,atol=1e-14)
