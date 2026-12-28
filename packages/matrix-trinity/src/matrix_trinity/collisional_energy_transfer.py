"""Detailed-balance collision kernels on a uniform energy grid.

The conventional single-exponential-down kernel uses RMG/Arkane's
normalization convention. The retained Metropolis control uses a discrete
two-sided exponential to propose an energy change. Its Metropolis
acceptance factor enforces detailed balance with the molecular density of
states and bath temperature. Out-of-domain and rejected proposals leave the
molecule in its source cell. Thus the attempt frequency is an actual bound on
the accepted collision frequency, rather than an independently renormalized
rate for every source column.
"""
import numpy as np
from scipy.constants import Boltzmann, c, h
from scipy.sparse import csc_matrix,bmat,eye
from scipy.sparse.linalg import expm_multiply
from scipy.special import logsumexp


def single_exponential_down_generator(energies_cm, log_density, *, bath_temperature_K,
        downward_scale_cm, collision_frequency_s_inverse):
    """Single-exponential-down kernel with RMG/Arkane pair normalization.

    Start with downward weights exp(-delta_E/alpha), including the same
    grain. Obtain upward weights by detailed balance, then normalize each
    successive lowest-energy row/column pair together. This preserves
    detailed balance and normalized nonnegative collision probabilities.
    The normalization convention follows RMG-Py's SingleExponentialDown
    (rmgpy/pdep/collision.pyx); this implementation uses log weights to
    handle very small state masses without overflowing density ratios.

    ``downward_scale_cm`` is the exponential scale, not necessarily the
    finite-grid mean accepted downward step. The diagonal probability
    includes collisions remaining in the same energy grain.
    """
    e = np.asarray(energies_cm, float)
    logrho = np.asarray(log_density, float)
    if e.ndim != 1 or len(e) < 2 or logrho.shape != e.shape or not np.all(np.isfinite(e)) or not np.all(np.isfinite(logrho)):
        raise ValueError('finite aligned energy grid and log densities required')
    delta = np.diff(e)
    if np.any(delta <= 0) or not np.allclose(delta, delta[0], rtol=1e-10, atol=1e-10):
        raise ValueError('strictly increasing uniform energy grid required')
    if not np.isfinite(bath_temperature_K) or bath_temperature_K <= 0 or not np.isfinite(downward_scale_cm) or downward_scale_cm <= 0:
        raise ValueError('positive bath temperature and exponential scale required')
    if not np.isfinite(collision_frequency_s_inverse) or collision_frequency_s_inverse < 0:
        raise ValueError('nonnegative finite collision frequency required')
    logpi = logrho-h*c*100*e/(Boltzmann*bath_temperature_K)
    probability = np.zeros((len(e), len(e)))
    for j in range(len(e)):
        remaining = 1.-probability[:j, j].sum()
        if remaining < -1e-12:
            raise ArithmeticError('inconsistent exponential-down probability normalization')
        if remaining <= 0:
            continue
        logdown = -(e[j+1:]-e[j])/downward_scale_cm
        logup = logdown+logpi[j+1:]-logpi[j]
        logcoefficient = np.log(remaining)-logsumexp(np.r_[0., logup])
        probability[j, j] = np.exp(logcoefficient)
        probability[j, j+1:] = np.exp(logcoefficient+logdown)
        probability[j+1:, j] = np.exp(logcoefficient+logup)
    if not np.allclose(probability.sum(0), 1., rtol=0., atol=2e-12):
        raise ArithmeticError('exponential-down probabilities do not normalize')
    rates = collision_frequency_s_inverse*probability
    np.fill_diagonal(rates, 0.)
    np.fill_diagonal(rates, -rates.sum(0))
    return csc_matrix(rates)


def exponential_collision_generator(energies_cm, log_density, *, bath_temperature_K,
        mean_proposal_loss_cm, collision_attempt_rate_s_inverse):
    e=np.asarray(energies_cm,float);logrho=np.asarray(log_density,float)
    if e.ndim!=1 or len(e)<2 or logrho.shape!=e.shape or not np.all(np.isfinite(e)) or not np.all(np.isfinite(logrho)):
        raise ValueError('finite aligned energy grid and log densities required')
    delta=np.diff(e)
    if np.any(delta<=0) or not np.allclose(delta,delta[0],rtol=1e-10,atol=1e-10):
        raise ValueError('strictly increasing uniform energy grid required')
    if not np.isfinite(bath_temperature_K) or bath_temperature_K<=0 or not np.isfinite(mean_proposal_loss_cm) or mean_proposal_loss_cm<=0:
        raise ValueError('positive bath temperature and exponential scale required')
    if not np.isfinite(collision_attempt_rate_s_inverse) or collision_attempt_rate_s_inverse<0:
        raise ValueError('nonnegative finite collision attempt rate required')
    beta=h*c*100/(Boltzmann*bath_temperature_K)
    logpi=logrho-beta*e
    r=np.exp(-delta[0]/mean_proposal_loss_cm)
    separation=abs(e[:,None]-e[None,:])/delta[0]
    proposal=(1-r)/(1+r)*np.power(r,separation)
    acceptance=np.exp(np.minimum(0.,logpi[:,None]-logpi[None,:]))
    rates=collision_attempt_rate_s_inverse*proposal*acceptance
    np.fill_diagonal(rates,0.)
    np.fill_diagonal(rates,-rates.sum(axis=0))
    return csc_matrix(rates)


def collision_populations(generator, initial_population, times_s):
    p=np.asarray(initial_population,float);times=np.asarray(times_s,float)
    if p.ndim!=1 or generator.shape!=(len(p),len(p)) or np.any(p<0) or not np.isclose(p.sum(),1.):
        raise ValueError('normalized nonnegative initial population required')
    if times.ndim!=1 or not np.all(np.isfinite(times)) or np.any(times<0):
        raise ValueError('nonnegative finite observation times required')
    values=np.asarray([expm_multiply(generator*float(t),p) for t in times])
    if values.min(initial=0)<-1e-10 or np.max(abs(values.sum(1)-1),initial=0)>1e-9:
        raise ArithmeticError('collision master equation lost probability')
    return values


def exponential_detector_population(generator, initial_population, time_s, response_time_s):
    """Exact causal one-pole detector filtering, including the pulse turn-on.

    The returned signal has mass 1-exp(-t/tau) for a normalized preparation.
    This factor should be retained for absolute signals; normalized profiles
    do not depend on it. A zero response time returns the instantaneous signal.
    """
    p=np.asarray(initial_population,float)
    if p.ndim not in (1,2) or generator.shape!=(len(p),len(p)) or np.any(p<0) or not np.allclose(p.sum(axis=0),1.):
        raise ValueError('normalized nonnegative preparation columns required')
    if not np.isfinite(time_s) or time_s<0 or not np.isfinite(response_time_s) or response_time_s<0:
        raise ValueError('nonnegative finite gate and response times required')
    if response_time_s==0:return expm_multiply(generator*time_s,p)
    identity=eye(len(p),format='csc')
    augmented=bmat([[generator,None],[identity/response_time_s,-identity/response_time_s]],format='csc')
    return expm_multiply(augmented*time_s,np.concatenate((p,np.zeros_like(p)),axis=0))[len(p):]
