"""Direct canonical Hernandez--Miller/RPF-SCTST on a certified finite action interval.

Energies are cm^-1 and I is dimensionless (theta=-pi I). The trace retains
resonant matrix couplings. Finite-interval endpoint terms are mandatory.
No extrapolation, bath completion, or physical threshold is inferred. The
caller supplies the finite eligible basis; the result records that policy so
the canonical trace can be compared directly with restricted-partition work.
"""
from functools import lru_cache
import numpy as np
from scipy.integrate import quad
from scipy.special import log_expit, logsumexp
from .rates import C_CM_S, HC_OVER_KB_CM_K



def _polynomial_spectrum(a,b,c):
    """Exact component spectra; no coupling threshold or pruning is used."""
    from scipy.sparse.csgraph import connected_components
    graph=(a!=0)|(b!=0)|(c!=0)
    _,labels=connected_components(graph,directed=False)
    groups=[np.flatnonzero(labels==label) for label in np.unique(labels)]
    if len(groups)==len(a):
        da,db,dc=[np.diag(m).real.copy() for m in [a,b,c]]
        @lru_cache(maxsize=1024)
        def diagonal_levels(action):return np.sort(da+action*db+action*action*dc)
        diagonal_levels.block_sizes=[1]*len(a)
        return diagonal_levels
    blocks=[tuple(matrix[np.ix_(indices,indices)] for matrix in [a,b,c]) for indices in groups]
    @lru_cache(maxsize=1024)
    def levels(action):
        values=[]
        for aa,bb,cc in blocks:
            matrix=aa+action*bb+action*action*cc
            values.extend([float(matrix[0,0].real)] if len(matrix)==1 else np.linalg.eigvalsh(matrix))
        return np.sort(values)
    levels.block_sizes=[len(indices) for indices in groups]
    return levels


def _operator(normal_form, bath_states, interval, controls):
    from matrix_trinity.transition_state import transition_state_channel_matrix
    interval = np.asarray(interval, dtype=float)
    if interval.shape != (2,) or not np.all(np.isfinite(interval)) or interval[0] >= interval[1]:
        raise ValueError('ordered finite action interval required')
    a = transition_state_channel_matrix(normal_form, 0., bath_states, **controls)
    minus = transition_state_channel_matrix(normal_form, -1., bath_states, **controls)
    plus = transition_state_channel_matrix(normal_form, 1., bath_states, **controls)
    b, c = (plus-minus)/2, (plus+minus)/2-a
    derivative_spectrum = _polynomial_spectrum(b,2*c,np.zeros_like(a))
    slopes = [derivative_spectrum(i) for i in interval]
    margin = 64*np.finfo(float).eps*len(a)*max(1., *(np.max(abs(s)) for s in slopes))
    minimum_slope = min(np.min(s) for s in slopes)-margin
    if minimum_slope <= 0:
        raise ValueError('channel monotonicity not certified on this action interval')
    return _polynomial_spectrum(a,b,c), interval, float(minimum_slope)


def restricted_log_partition(normal_form, bath_states, reactive_action, temperatures_K,
                             **matrix_controls):
    """Restricted-partition log trace over the declared finite stable basis.

    The finite basis and any turnover/eligibility filtering are supplied by
    the caller; this routine performs the RPF-SCTST trace without silently
    extending the perturbative spectrum.
    """
    from matrix_trinity.transition_state import transition_state_channel_matrix
    t = np.asarray(temperatures_K, float)
    if t.ndim != 1 or not len(t) or not np.all(np.isfinite(t)) or np.any(t <= 0):
        raise ValueError('positive finite temperature vector required')
    matrix = transition_state_channel_matrix(normal_form, reactive_action, bath_states,
                                             **matrix_controls)
    energies = np.linalg.eigvalsh(matrix)
    return logsumexp(-HC_OVER_KB_CM_K/t[:, None]*energies[None, :], axis=1)


def canonical_sctst_flux(normal_form, bath_states, *, action_interval, temperatures_K,
                         log_reactant_partition=None, epsabs=1e-11, epsrel=1e-9,
                         spectral_backend='dense_blocks',
                         **matrix_controls):
    """Finite-domain canonical flux and optional rate, evaluated without E(I) inversion.

    Flux = c/beta [P(lo)Z(lo)-P(hi)Z(hi)+integral P'(I)Z(I)dI].
    Rates use exactly the supplied Q_R, including its energy zero and units.
    Rotation, translation and path degeneracy are the caller's responsibility.
    Reported quadrature errors exclude action/bath truncation and model error.
    """
    t = np.asarray(temperatures_K, float)
    if t.ndim != 1 or not len(t) or not np.all(np.isfinite(t)) or np.any(t <= 0):
        raise ValueError('positive finite temperature vector required')
    if not (np.isfinite(epsabs) and np.isfinite(epsrel) and epsabs > 0 and epsrel > 0):
        raise ValueError('positive finite quadrature tolerances required')
    logq = None if log_reactant_partition is None else np.asarray(log_reactant_partition, float)
    if logq is not None and (logq.shape != t.shape or not np.all(np.isfinite(logq))):
        raise ValueError('matching finite log reactant partition required')
    if spectral_backend=='dense_blocks':
        spectrum, interval, slope = _operator(normal_form, bath_states, action_interval, matrix_controls)
    elif spectral_backend=='sparse_blocks':
        from .canonical_sctst_sparse import sparse_canonical_operator
        spectrum, interval, slope = sparse_canonical_operator(normal_form,bath_states,action_interval,**matrix_controls)
    else:raise ValueError('dense_blocks or sparse_blocks spectral backend required')
    lo, hi = interval
    origin = float(spectrum(lo)[0])
    logs, errors, boundaries = [], [], []
    for beta in HC_OVER_KB_CM_K/t:
        def logz(i):
            return float(logsumexp(-beta*(spectrum(i)-origin)))
        def log_integrand(i):
            return np.log(2*np.pi)+log_expit(2*np.pi*i)+log_expit(-2*np.pi*i)+logz(i)
        grid = np.linspace(lo, hi, 129)
        lower_log = log_expit(2*np.pi*lo)+logz(lo)
        upper_log = log_expit(2*np.pi*hi)+logz(hi)
        log_samples = np.array([log_integrand(i) for i in grid])
        scale = max(lower_log, upper_log, float(max(log_samples)))
        peaks = grid[1:-1][(log_samples[1:-1] >= log_samples[:-2]) &
                               (log_samples[1:-1] >= log_samples[2:])]
        breaks = np.unique(np.r_[np.linspace(lo, hi, 9)[1:-1], peaks])
        integral, error = quad(lambda i: np.exp(log_integrand(i)-scale), lo, hi,
                               points=breaks, epsabs=epsabs, epsrel=epsrel, limit=400)
        lower, upper = np.exp(lower_log-scale), np.exp(upper_log-scale)
        total = integral+lower-upper
        if total <= 0 or total <= 100*np.finfo(float).eps*(integral+lower+upper):
            raise FloatingPointError('canonical endpoint cancellation; enlarge or repartition the interval')
        logs.append(np.log(C_CM_S/beta)+np.log(total)+scale-beta*origin)
        errors.append(error/total)
        boundaries.append([float(lower), float(upper)])
    logs = np.asarray(logs)
    return dict(schema='matrix.kinetics.canonical_sctst.v1', temperatures_K=t,
                log_flux=logs, log_rate=None if logq is None else logs-logq,
                quadrature_relative_error=np.asarray(errors),
                shifted_endpoint_terms=np.asarray(boundaries), energy_origin_cm=origin,
                action_interval=interval, minimum_certified_slope_cm=slope,
                finite_action_interval=True, finite_bath_basis=True,
                exact_spectral_block_sizes=spectrum.block_sizes,
                spectral_backend=spectral_backend,
                canonical_formulation='restricted_partition_action_integral',
                action_coordinate='I (theta=-pi I)',
                endpoint_terms_included=True,
                eligibility_policy='caller_certified_finite_basis',
                molecular_rate_qualified=False, global_scattering_claimed=False)
