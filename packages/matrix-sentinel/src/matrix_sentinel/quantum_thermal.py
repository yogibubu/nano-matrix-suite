"""Certified thermal domains and independent bounded canonical sampling.

Occupation energies use effective X and optional symmetric falling-cubic Y.
No force-field coefficient is fitted or changed by a convergence request.
"""
from dataclasses import dataclass
import numpy as np

from .quantum_wang_landau import _certified_polynomial_cutoff, _cubic_terms, _energy_cm, _cubic_energy


def _positive_integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _thermal_inputs(fundamentals_cm, x_matrix_cm, inverse_temperatures, y_tensor_cm=None):
    nu = np.array(fundamentals_cm, float, copy=True)
    x = np.array(x_matrix_cm, float, copy=True)
    beta = np.array(inverse_temperatures, float, copy=True)
    if (nu.ndim != 1 or not len(nu) or np.any(nu <= 0) or not np.all(np.isfinite(nu))
            or x.shape != (len(nu), len(nu)) or not np.all(np.isfinite(x))
            or not np.allclose(x, x.T, atol=1e-10, rtol=0)
            or beta.ndim != 1 or not len(beta) or np.any(beta <= 0) or not np.all(np.isfinite(beta))):
        raise ValueError('positive fundamentals/betas and finite symmetric effective X required')
    y = None if y_tensor_cm is None else np.array(y_tensor_cm, float, copy=True)
    if y is not None and (y.shape != (len(nu),)*3 or not np.all(np.isfinite(y))
            or not np.allclose(y, y.swapaxes(0,1), atol=1e-10, rtol=0)
            or not np.allclose(y, y.swapaxes(1,2), atol=1e-10, rtol=0)):
        raise ValueError('finite symmetric falling-cubic Y required')
    return nu,x,beta,y


def _linear_envelope(nu,x,y,physical):
    off = x-np.diag(np.diag(x))
    a = nu+(physical-1)*(np.minimum(0,np.diag(x))+.5*np.minimum(0,np.min(off,axis=1)))
    if y is not None:
        a += (physical-1)*max(0,physical-2)/6*np.minimum(0,np.min(y,axis=(1,2)))
    if np.any(a <= 0):
        raise ValueError('positive linear envelope unavailable on the certified domain; reduce max_total_quanta')
    return a


def _shell_coefficients(a,beta,physical):
    c = np.zeros(physical+1); c[0] = 1.
    for r in np.exp(-beta*a):
        c = np.convolve(c,r**np.arange(physical+1))[:physical+1]
    return c


@dataclass(frozen=True)
class IntegerThermalDomain:
    requested_max_total_quanta: int
    physical_max_total_quanta: int
    selected_max_total_quanta: int
    lower_envelope_cm: np.ndarray
    inverse_temperatures: np.ndarray
    partition_lower_bound: np.ndarray
    moment_tail_bounds: np.ndarray
    partition_relative_tail_bounds: np.ndarray
    mean_energy_tail_bounds_cm: np.ndarray
    heat_capacity_tail_bounds_over_k: np.ndarray
    energy_upper_bound_cm: float
    diagnostics: dict


def certify_integer_thermal_domain(fundamentals_cm,x_matrix_cm,*,inverse_temperatures,
        max_total_quanta=64,y_tensor_cm=None,partition_tolerance=1e-4,
        mean_energy_tolerance_cm=.01,heat_capacity_tolerance_over_k=.001):
    """Select the first complete shell satisfying all three deterministic bounds.

    Bounds concern the largest domain admitted by the existing positive-step
    certificate within the requested cap. They are not a dissociation limit or
    an infinite extrapolation. Unsupported envelopes fail explicitly.
    """
    nu,x,beta,y = _thermal_inputs(fundamentals_cm,x_matrix_cm,inverse_temperatures,y_tensor_cm)
    requested = _positive_integer(max_total_quanta,'max_total_quanta')
    if requested > 1024:
        raise ValueError('thermal certificate budget is 1024 shells; request a smaller explicit cap')
    tolerances = np.array([partition_tolerance,mean_energy_tolerance_cm,heat_capacity_tolerance_over_k])
    if not np.all(np.isfinite(tolerances)) or np.any(tolerances <= 0):
        raise ValueError('positive finite partition, mean-energy and heat-capacity tolerances required')
    physical,upper = _certified_polynomial_cutoff(nu,x,y,requested)
    a = _linear_envelope(nu,x,y,physical)
    # Exact zero/one/two shell provides a deterministic denominator for bounds.
    states = [np.zeros(len(nu),int)]
    for i in range(len(nu)):
        v = np.zeros(len(nu),int); v[i] = 1; states.append(v)
        if physical >= 2:
            states.append(2*v)
            for j in range(i):
                w = v.copy(); w[j] = 1; states.append(w)
    terms = _cubic_terms(y)
    energies = np.array([_energy_cm(s,nu,x)+_cubic_energy(s,terms) for s in states])
    lower = np.exp(-beta[:,None]*energies).sum(axis=1)
    shell = np.arange(physical+1,dtype=float)
    off = x-np.diag(np.diag(x))
    emax = shell*max(nu)+shell*(shell-1)*max(0.,max(np.diag(x)))+.5*shell**2*max(0.,np.max(off))
    if y is not None:
        emax += shell*(shell-1)*np.maximum(0.,shell-2)*max(0.,np.max(y))/6
    # Small outward margin for the positive floating-point convolution/summation.
    coeff = np.array([_shell_coefficients(a,b,physical) for b in beta])
    tails = np.zeros((len(beta),physical+1,3))
    margin = 1+32*np.finfo(float).eps*len(nu)*(physical+1)
    for k in range(3):
        values = coeff*emax[None,:]**k
        tails[:,:physical,k] = np.cumsum(values[:,::-1],axis=1)[:,::-1][:,1:]*margin
    qbound = tails[:,:,0]/lower[:,None]
    ubound = (tails[:,:,1]+upper*tails[:,:,0])/lower[:,None]
    cbound = beta[:,None]**2*((tails[:,:,2]+upper**2*tails[:,:,0])/lower[:,None]+2*upper*ubound)
    good = np.all((qbound <= partition_tolerance)&(ubound <= mean_energy_tolerance_cm)&(cbound <= heat_capacity_tolerance_over_k),axis=0)
    selected = int(np.flatnonzero(good)[0])
    return IntegerThermalDomain(requested,physical,selected,a,beta,lower,tails,qbound,ubound,cbound,upper,dict(
        schema='matrix.sentinel.integer_thermal_domain.v1',certified_within_requested_physical_domain=True,
        truncated_by_positive_energy=physical<requested,partition_tolerance=float(partition_tolerance),
        mean_energy_tolerance_cm=float(mean_energy_tolerance_cm),heat_capacity_tolerance_over_k=float(heat_capacity_tolerance_over_k),
        scalar_coefficients_modified=False,falling_cubic_y_included=y is not None,
        physical_domain_is_dissociation_limit=False))


@dataclass(frozen=True)
class IntegerCanonicalThermalResult:
    domain: IntegerThermalDomain
    max_total_quanta: int
    partition_sums: np.ndarray
    partition_standard_error: np.ndarray
    mean_energy_cm: np.ndarray
    mean_energy_standard_error_cm: np.ndarray
    heat_capacity_over_k: np.ndarray
    heat_capacity_standard_error_over_k: np.ndarray
    batch_moments: np.ndarray
    diagnostics: dict


def sample_integer_canonical_thermal(fundamentals_cm,x_matrix_cm,*,inverse_temperatures,
        max_total_quanta=64,y_tensor_cm=None,partition_tolerance=1e-4,
        mean_energy_tolerance_cm=.01,heat_capacity_tolerance_over_k=.001,
        sampling_partition_relative_tolerance=.001,sampling_mean_energy_tolerance_cm=1.,
        sampling_heat_capacity_tolerance_over_k=.02,samples_per_batch=250000,batches=32,seed=72103,
        full_physical_domain=False):
    """Parallel independent bounded-weight reference, separate from DOS sampling.

    Sampling flags and deterministic domain bounds are separate. Budget failure
    is returned as converged=False, never hidden by exact normalization.
    """
    nu,x,beta,y = _thermal_inputs(fundamentals_cm,x_matrix_cm,inverse_temperatures,y_tensor_cm)
    samples = _positive_integer(samples_per_batch,'samples_per_batch')
    batches = _positive_integer(batches,'batches',2)
    seed = _positive_integer(seed,'seed',0)
    precision = np.array([sampling_partition_relative_tolerance,sampling_mean_energy_tolerance_cm,sampling_heat_capacity_tolerance_over_k])
    if not np.all(np.isfinite(precision)) or np.any(precision <= 0):
        raise ValueError('positive finite sampling tolerances required')
    domain = certify_integer_thermal_domain(nu,x,inverse_temperatures=beta,max_total_quanta=max_total_quanta,
        y_tensor_cm=y,partition_tolerance=partition_tolerance,mean_energy_tolerance_cm=mean_energy_tolerance_cm,
        heat_capacity_tolerance_over_k=heat_capacity_tolerance_over_k)
    retained = domain.physical_max_total_quanta if full_physical_domain else domain.selected_max_total_quanta
    from ._quantum_canonical_cpu import canonical_batches
    terms = _cubic_terms(y)
    keys = np.array([key for key,_ in terms],np.int64).reshape(-1,3)
    coefficients = np.array([c for _,c in terms])
    sums,extrema = canonical_batches(nu,x,domain.lower_envelope_cm,beta,retained,samples,batches,seed,keys,coefficients)
    if np.max(extrema[:,:,0]) > 1e-8 or np.max(extrema[:,:,1]) > 1+1e-10:
        raise ArithmeticError('canonical lower-envelope violation')
    log_normalizer = -np.log1p(-np.exp(-beta[:,None]*domain.lower_envelope_cm)).sum(axis=1)
    if np.any(log_normalizer > np.log(np.finfo(float).max)-2):
        raise OverflowError('canonical normalizer exceeds FP64 range')
    moments = sums/samples*np.exp(log_normalizer)[None,:,None]
    mean = moments.mean(axis=0)
    q = mean[:,0]; u = mean[:,1]/q; cv = beta**2*np.maximum(0.,mean[:,2]/q-u*u)
    if np.any(q <= 0):
        raise ArithmeticError('canonical sampling returned zero partition weight')
    qb = moments[:,:,0]
    if np.any(qb <= 0):
        raise ArithmeticError('empty independent batch; increase samples_per_batch')
    ub = moments[:,:,1]/qb; cb = beta[None,:]**2*(moments[:,:,2]/qb-ub*ub)
    se = lambda v: np.std(v,axis=0,ddof=1)/np.sqrt(batches)
    sq,su,sc = se(qb),se(ub),se(cb)
    okay = bool(np.all(sq/q <= precision[0]) and np.all(su <= precision[1]) and np.all(sc <= precision[2]))
    return IntegerCanonicalThermalResult(domain,retained,q,sq,u,su,cv,sc,moments,dict(
        schema='matrix.sentinel.integer_canonical_thermal.v1',converged=okay,domain_certified=True,
        sampling_converged=okay,independent_batches=batches,samples_per_batch=samples,seed=seed,
        maximum_importance_weight=float(np.max(extrema[:,:,1])),scalar_coefficients_modified=False,
        sampling_partition_relative_tolerance=float(precision[0]),sampling_mean_energy_tolerance_cm=float(precision[1]),
        sampling_heat_capacity_tolerance_over_k=float(precision[2]),normalization='bounded independent geometric importance sampling',
        frozen_or_adaptive_trajectory_used=False))
