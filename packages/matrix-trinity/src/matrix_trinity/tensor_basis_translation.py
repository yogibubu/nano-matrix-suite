"""Common Weyl translations of the complete SATI thermal tensor field.

The electronic and both DVR factors are unchanged. In |n;d>=exp(-i d p)|n>,
all coordinate polynomials use q+d and the Gibbs packet uses the inverse
Weyl matrix. Certify omitted vectors directly; never repair their norm.
"""
import math
import numpy as np
from scipy.special import gammaln,logsumexp
from .periodic_coupled_bath import oscillator_displacement


def translated_oscillator_factors(size,delta=0.):
    """Project polynomial products before truncating the exterior ladder."""
    from .thermal_tensor_response import oscillator_factors
    if not np.isfinite(delta):raise ValueError('finite coordinate translation required')
    q,p,q2,p2,number=oscillator_factors(size);identity=np.eye(size)
    return q+delta*identity,p,q2+2*delta*q+delta**2*identity,p2,number+delta*q+.5*delta**2*identity


def common_force_balance_offsets(initial,final,temperature_K):
    """One numerical origin for all states; no excited minimum is inferred.

    Average state-diagonal forces and balance against the positive S0
    curvature. MC energies and spectral errors do not enter this choice.
    Return physical modes followed by auxiliary modes.
    """
    from .thermofield_lvc import KB_CM_K
    f=np.asarray(initial['frequencies_cm'],float);g0=np.asarray(initial['linear_cm'],float)
    g=np.asarray(final['linear_couplings_cm'],float)
    if f.ndim!=1 or g.shape[:1]!=f.shape or g.ndim!=3 or g.shape[1]!=g.shape[2] or np.any(f<=0) or temperature_K<=0:
        raise ValueError('positive common frequencies and complete state forces required')
    centre=-(np.diagonal(g,axis1=1,axis2=2).mean(axis=1)-g0)/f
    occupation=1/np.expm1(f/(KB_CM_K*temperature_K))
    return np.r_[centre*np.sqrt(occupation+1),-centre*np.sqrt(occupation)]


def _poisson_polynomial_tail(mean,ket,start):
    """Bound the infinite squared Weyl column tail without cancellation.

    For m>=n, |D_mn|^2 <= exp(-lambda) lambda^(m-n)
    (m+lambda)^(2n)/(n! m!). Expand into positive falling-factorial
    moments. A Poisson tail is bounded by its first mass times a geometric
    sum; logarithms avoid underflow before multiplication by the polynomial.
    """
    if mean==0:return float(ket>=start)
    if start<=ket:return 1.
    power=2*ket;stirling=[[1]];logmean=math.log(mean)
    for j in range(1,power+1):
        prev=stirling[-1];row=[0]*(j+1)
        for k in range(1,j+1):row[k]=(prev[k-1] if k-1<len(prev) else 0)+k*(prev[k] if k<len(prev) else 0)
        stirling.append(row)
    terms=[]
    for j in range(power+1):
        for k,coefficient in enumerate(stirling[j]):
            if not coefficient:continue
            lower=start-k
            logtail=0. if lower<=mean else min(0.,-mean+lower*logmean-gammaln(lower+1)-math.log1p(-mean/(lower+1)))
            terms.append(math.log(math.comb(power,j))+math.log(coefficient)
                +(power-j+k-ket)*logmean-gammaln(ket+1)+logtail)
    return float(np.exp(np.clip(logsumexp(terms),math.log(np.finfo(float).tiny),0.)))


def _weyl_rectangle(rows,columns,delta):
    """Reuse SATI's analytic Weyl factors, not a truncated exponential."""
    size=max(rows,columns);words=np.arange(size,dtype=np.int64)[:,None];phase=(-1j)**np.arange(size)
    value=phase[:,None]*oscillator_displacement(words,[delta])*phase.conj()[None,:]
    if not np.isfinite(value).all() or np.max(abs(value.imag),initial=0)>1e-12:
        raise ArithmeticError('real finite Weyl factors required')
    return value[:rows,:columns].real


def translate_correlated_tensor_source(state,offsets,*,absolute_error,maximum_bytes,status_callback=None):
    """Transform all packet coefficients, with certified local projection loss.

    Mixed-canonical cores have orthonormal environments. Omitted Weyl rows
    therefore give the omitted vector norm directly. An analytic column-tail
    bound covers all rows beyond those explicitly evaluated. Successive local
    projections are contractions, so the error bounds add.
    """
    from .vibrational_dmrg import _cores
    result=state.copy();offsets=np.asarray(offsets,float)
    if offsets.shape!=(result.L-3,) or not np.isfinite(offsets).all() or absolute_error<=0:
        raise ValueError('complete finite translations and positive error budget required')
    records=[];error=0.;active=max(1,int(np.count_nonzero(offsets)))
    for k,delta in enumerate(offsets):
        if delta==0:continue
        site=k+3;result.canonicalize_(site);core=_cores(result)[site];dimension=core.shape[1]
        local_budget=absolute_error/active;end=max(128,dimension+64);mean=delta**2/2
        for _ in range(8):
            tails=np.array([_poisson_polynomial_tail(mean,n,end) for n in range(dimension)])
            exterior=float(np.dot(np.sqrt(tails),np.linalg.norm(core,axis=(0,2))))
            if exterior<=local_budget/10:break
            end*=2
        else:raise ArithmeticError('infinite Weyl tail exceeds original source precision')
        required=end*end*32+core.nbytes*4+end*core.shape[0]*core.shape[2]*8
        if required>maximum_bytes:raise MemoryError('Weyl transformation exceeds declared workspace')
        matrix=_weyl_rectangle(end,dimension,-float(delta))
        omitted=np.einsum('mn,anb->amb',matrix[dimension:],core,optimize=True)
        lost=float(np.linalg.norm(omitted))+exterior
        if lost>local_budget:raise ValueError('translated source exceeds original error budget; enlarge modal space')
        result.gate_(matrix[:dimension],site,contract=True)
        error+=lost;record=dict(site=site,offset=float(delta),omitted_vector_norm_bound=lost,infinite_tail_bound=exterior,explicit_rows=end)
        records.append(record)
        if status_callback:status_callback(dict(status='COMMON_TRANSLATED_SOURCE_SITE',**record))
    if error>absolute_error:raise ArithmeticError('combined translated source projection failed')
    return result,dict(coefficient_error_bound=error,requested_error=absolute_error,normalization_changed=False,
        electronic_and_both_DVR_factors_unchanged=True,records=records)
