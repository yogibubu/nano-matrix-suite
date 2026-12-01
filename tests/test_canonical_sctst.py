"""Independent energy quadrature, analytic limits and canonical trace checks."""
from itertools import permutations
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit
from matrix_trinity import TransitionStateField, solve_transition_state_normal_form
from matrix_kinetics.canonical_sctst import canonical_sctst_flux, restricted_log_partition
from matrix_kinetics.rates import C_CM_S, HC_OVER_KB_CM_K


def model(shift=0., resonant=False):
    w = [-100., 40., 80.] if resonant else [-100., 140.]
    n = len(w)
    f3, f4 = np.zeros((n,)*3), np.zeros((n,)*4)
    f4[0,0,0,0] = 1.
    if resonant:
        for key in set(permutations((1,1,2))): f3[key] = 6.
    return solve_transition_state_normal_form(TransitionStateField(w, f3, f4, barrier_energy_cm=shift))


@pytest.mark.parametrize('resonant', [False, True])
@pytest.mark.parametrize('temperature', [80., 300., 1500.])
def test_canonical_equals_independent_energy_integral(resonant, temperature):
    from matrix_trinity import transition_state_channel_matrix
    nf = model(resonant=resonant)
    states = [[2,0],[0,1]] if resonant else [[0],[1],[2]]
    interval = (-1.2, 1.7)
    def levels(i): return np.linalg.eigvalsh(transition_state_channel_matrix(nf,i,states))
    beta = HC_OVER_KB_CM_K/temperature
    reference = 0.
    for channel in range(len(states)):
        def integrand(e):
            i = brentq(lambda x: levels(x)[channel]-e, *interval)
            return expit(2*np.pi*i)*np.exp(-beta*e)
        reference += C_CM_S*quad(integrand, levels(interval[0])[channel], levels(interval[1])[channel],
                                 epsabs=1e-10, epsrel=1e-10)[0]
    actual = canonical_sctst_flux(nf,states,action_interval=interval,temperatures_K=[temperature])
    np.testing.assert_allclose(np.exp(actual['log_flux'][0]), reference, rtol=2e-10)


def test_energy_zero_and_reactant_partition_shift_cancel():
    t = np.array([100.,300.,1000.]); shift = 1e6
    common = dict(bath_states=[[0],[1]],action_interval=(-1.,1.),temperatures_K=t)
    a = canonical_sctst_flux(model(),log_reactant_partition=np.zeros(3),**common)
    b = canonical_sctst_flux(model(shift),log_reactant_partition=-HC_OVER_KB_CM_K/t*shift,**common)
    np.testing.assert_allclose(a['log_rate'],b['log_rate'],atol=2e-9)


def test_rpf_provenance_is_explicit():
    result = canonical_sctst_flux(model(), [[0]], action_interval=(-1., 1.), temperatures_K=[300.])
    assert result['canonical_formulation'] == 'restricted_partition_action_integral'
    assert result['action_coordinate'] == 'I (theta=-pi I)'
    assert result['endpoint_terms_included'] is True
    assert result['eligibility_policy'] == 'caller_certified_finite_basis'


def test_parabolic_infinite_domain_limit():
    nf = solve_transition_state_normal_form(TransitionStateField([-100.],np.zeros((1,)*3),np.zeros((1,)*4),barrier_energy_cm=10000.))
    t = np.array([100.,300.,1000.]); beta = HC_OVER_KB_CM_K/t
    result = canonical_sctst_flux(nf,np.empty((1,0),int),action_interval=(-200.,200.),temperatures_K=t)
    expected = np.log(C_CM_S/beta)-beta*10000+np.log((beta*100/2)/np.sin(beta*100/2))
    np.testing.assert_allclose(result['log_flux'],expected,atol=2e-4)


def test_restricted_trace_includes_resonant_off_diagonal_terms():
    from matrix_trinity import transition_state_channel_matrix
    nf = model(resonant=True); states = [[2,0],[0,1]]
    h = transition_state_channel_matrix(nf,0.,states)
    beta = HC_OVER_KB_CM_K/100.
    from scipy.linalg import expm
    expected = np.log(np.trace(expm(-beta*h)))
    np.testing.assert_allclose(restricted_log_partition(nf,states,0.,[100.]),[expected])
    assert abs(expected-np.log(np.exp(-beta*np.diag(h)).sum())) > 1e-6


@pytest.mark.parametrize('interval', [(1.,-1.),(0.,0.),(-np.inf,1.)])
def test_invalid_intervals(interval):
    with pytest.raises(ValueError):
        canonical_sctst_flux(model(),[[0]],action_interval=interval,temperatures_K=[300.])


def test_nonmonotone_rejected():
    nf = solve_transition_state_normal_form(TransitionStateField([-10.],np.zeros((1,)*3),np.full((1,)*4,240.)))
    with pytest.raises(ValueError,match='monotonicity'):
        canonical_sctst_flux(nf,np.empty((1,0),int),action_interval=(-2.,2.),temperatures_K=[300.])
