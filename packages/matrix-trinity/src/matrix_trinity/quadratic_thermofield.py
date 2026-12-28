"""Full quadratic AH/VH residuals in the existing thermal oscillator basis.

The harmonic initial Hamiltonian defines the thermal purification. All final
q-q and p-p residuals are projected as operator products before truncation;
intermediate ladder states are never restricted to the retained basis.
"""
import numpy as np
from numba import njit, prange
from scipy.sparse import csr_matrix, block_diag
from .thermofield_lvc import (
    KB_CM_K, _counts, _occupations, thermofield_parameters,
    weighted_thermofield_hamiltonian,
)


def quadratic_thermofield_parameters(frequencies_cm, origins_cm, gradients_cm,
        potential_cm, kinetic_cm, initial_gradient_cm, temperature_K):
    """Purify H_final-H_initial_aux, retaining translations and all curvatures.

    potential_cm[s] and kinetic_cm[s] multiply q.q/2 and p.p/2 on final
    electronic state s. Electronic off-diagonal terms remain in the supplied
    constant/linear fields. The initial q and p coefficients are diag(omega).
    """
    f=np.asarray(frequencies_cm,float);e=np.asarray(origins_cm,float)
    g=np.asarray(gradients_cm,float);g0=np.asarray(initial_gradient_cm,float)
    q=np.asarray(potential_cm,float);p=np.asarray(kinetic_cm,float)
    nm=len(f);ne=len(e)
    if nm==0 and not q.size and not p.size:
        q=q.reshape(ne,0,0);p=p.reshape(ne,0,0)
    if (q.shape!=(ne,nm,nm) or p.shape!=q.shape
            or not all(np.isfinite(a).all() for a in (q,p))
            or not all(np.allclose(a,a.swapaxes(1,2),atol=1e-10,rtol=0) for a in (q,p))):
        raise ValueError('complete real symmetric state quadratic operators required')
    ft,et,gt,occupation=thermofield_parameters(f,e,g,g0,temperature_K)
    displacement=-g0/f
    dq=q-np.diag(f);dp=p-np.diag(f)
    linear=np.einsum('sij,j->is',dq,displacement)
    et=et.copy()
    et[np.diag_indices(ne)]+=.5*np.einsum('i,sij,j->s',displacement,dq,displacement)
    coordinate=np.column_stack((np.diag(np.sqrt(occupation+1)),np.diag(np.sqrt(occupation))))
    momentum=np.column_stack((np.diag(np.sqrt(occupation+1)),-np.diag(np.sqrt(occupation))))
    gd=coordinate.T@linear
    gt[:,np.arange(ne),np.arange(ne)]+=gd
    return ft,et,gt,np.einsum('ia,sij,jb->sab',coordinate,dq,coordinate),\
        np.einsum('ia,sij,jb->sab',momentum,dp,momentum),occupation


def diabatic_quadratic_potential(origins_cm, adiabatic_potential_cm, linear_couplings_cm):
    """Remove retained-state curvature response before explicit diagonalization.

    At the common reference the diabatic electronic matrix is diagonal. Its
    eigenvalue Hessian on state i adds 2 lambda_ij lambda_ij^T/(E_i-E_j).
    Subtract this complete mixed tensor once from the input adiabatic Hessian.
    """
    e=np.asarray(origins_cm,float);q=np.asarray(adiabatic_potential_cm,float)
    g=np.asarray(linear_couplings_cm,float)
    if (e.ndim!=1 or q.ndim!=3 or q.shape[0]!=len(e) or q.shape[1]!=q.shape[2]
            or g.shape!=(q.shape[1],len(e),len(e))
            or not all(np.isfinite(a).all() for a in (e,q,g))
            or not np.allclose(q,q.swapaxes(1,2),atol=1e-10,rtol=0)
            or not np.allclose(g,g.swapaxes(1,2),atol=1e-10,rtol=0)):
        raise ValueError('common-reference symmetric electronic and nuclear fields required')
    response=np.zeros_like(q)
    for i in range(len(e)):
        for j in range(len(e)):
            if i==j or not np.any(g[:,i,j]):continue
            gap=e[i]-e[j]
            if abs(gap)<1e-8:
                raise ValueError('degenerate states require a supplied nonsingular diabatic quadratic field')
            response[i]+=2*np.outer(g[:,i,j],g[:,i,j])/gap
    return q-response,dict(retained_state_curvature_response_cm=response,
        reconstruction_max_error_cm=float(np.max(abs((q-response)+response-q))) if q.size else 0.,
        all_mixed_curvature_response_retained=True)


@njit(cache=True)
def _rank_vector(state,weights,budget,dp):
    index=0;remaining=budget
    for a in range(len(weights)):
        for value in range(state[a]):index+=dp[a+1,remaining-weights[a]*value]
        remaining-=weights[a]*state[a]
    return index


@njit(cache=True,parallel=True)
def _quadratic_rows(states,weights,budget,dp,pairs,cq,cp,pointers,indices,data,write):
    counts=np.zeros(len(states),np.int64)
    for row in prange(len(states)):
        state=states[row].copy();used=0
        for k in range(len(weights)):used+=weights[k]*state[k]
        pos=pointers[row]
        for term in range(len(pairs)):
            i,j=pairs[term]
            for first in (-1,1):
                if state[j]+first<0:continue
                left=np.sqrt((state[j]+(first==1))/2.)
                state[j]+=first
                for second in (-1,1):
                    if state[i]+second<0:continue
                    total=used+first*weights[j]+second*weights[i]
                    if total>budget:continue
                    amplitude=left*np.sqrt((state[i]+(second==1))/2.)
                    coefficient=cq[term]-first*second*cp[term]
                    if coefficient==0:continue
                    state[i]+=second
                    if write:
                        indices[pos]=_rank_vector(state,weights,budget,dp)
                        data[pos]=coefficient*amplitude
                    state[i]-=second;pos+=1
                state[j]-=first
        counts[row]=pos-pointers[row]
    return counts


def weighted_quadratic_residual(potential_cm,kinetic_cm,weights,budget,*,maximum_states,maximum_bytes):
    """Project a complete real quadratic operator in a weighted HO space."""
    q=np.asarray(potential_cm,float);p=np.asarray(kinetic_cm,float)
    raw=np.asarray(weights)
    if raw.shape==(0,):raw=raw.astype(np.int64)
    if (q.ndim!=2 or q.shape[0]!=q.shape[1] or p.shape!=q.shape
            or not all(np.isfinite(a).all() and np.allclose(a,a.T,atol=1e-10,rtol=0) for a in (q,p))
            or raw.shape!=(len(q),) or raw.dtype.kind not in 'iu' or np.any(raw<1)
            or isinstance(budget,bool) or not isinstance(budget,int) or budget<0):
        raise ValueError('symmetric complete q/p fields and positive integer weights required')
    w=raw.astype(np.int64);dp=_counts(w,budget);n=int(dp[0,budget])
    if n>maximum_states or n*(len(w)*2+32)>maximum_bytes:
        raise MemoryError('quadratic coefficient basis exceeds resource guard')
    states=_occupations(w,budget,dp)
    pairs=[];cq=[];cp=[]
    for i in range(len(q)):
        for j in range(i,len(q)):
            factor=.5 if i==j else 1.
            if q[i,j]!=0 or p[i,j]!=0:
                pairs.append((i,j));cq.append(factor*q[i,j]);cp.append(factor*p[i,j])
    pairs=np.asarray(pairs,np.int64).reshape(-1,2);cq=np.asarray(cq);cp=np.asarray(cp)
    ptr=np.zeros(n+1,np.int64)
    count=_quadratic_rows(states,w,budget,dp,pairs,cq,cp,ptr,np.empty(0,np.int64),np.empty(0),False)
    ptr[1:]=np.cumsum(count);nnz=int(ptr[-1])
    required=nnz*16+ptr.nbytes+states.nbytes+n*8*12
    if required>maximum_bytes:raise MemoryError('quadratic sparse projection exceeds resource guard')
    indices=np.empty(nnz,np.int64);data=np.empty(nnz)
    _quadratic_rows(states,w,budget,dp,pairs,cq,cp,ptr,indices,data,True)
    result=csr_matrix((data,indices,ptr),shape=(n,n));result.sum_duplicates();result.eliminate_zeros()
    return result,dict(nuclear_states=n,nonzeros=result.nnz,reserved_bytes=int(required),
        operator_products_projected_before_truncation=True,coefficient_pruning_used=False)


def weighted_quadratic_thermofield_hamiltonian(frequencies_cm,origins_cm,gradients_cm,
        potential_cm,kinetic_cm,initial_gradient_cm,temperature_K,weights,budget,*,
        maximum_states,maximum_bytes):
    """Extend the established LVC projector without changing its finite basis."""
    ft,e,g,q,p,occupation=quadratic_thermofield_parameters(frequencies_cm,origins_cm,
        gradients_cm,potential_cm,kinetic_cm,initial_gradient_cm,temperature_K)
    matrix,audit=weighted_thermofield_hamiltonian(ft,e,g,weights,budget,
        maximum_states=maximum_states,maximum_bytes=maximum_bytes)
    residuals=[];reports=[]
    available=maximum_bytes-audit['reserved_bytes']
    for qi,pi in zip(q,p):
        residual,report=weighted_quadratic_residual(qi,pi,weights,budget,
            maximum_states=maximum_states,maximum_bytes=available)
        residuals.append(residual);reports.append(report)
        available-=residual.data.nbytes+residual.indices.nbytes+residual.indptr.nbytes
    result=matrix+block_diag(residuals,format='csr')
    audit.update(quadratic_residuals=reports,all_quadratic_potential_and_kinetic_terms_retained=True,
        finite_basis_convergence_certified=False)
    return result,audit,occupation


def weighted_linear_thermal_operator(coefficients,weights,budget,*,momentum=False,
        maximum_states,maximum_bytes):
    """Project a signed linear coordinate, or the real factor of its momentum.

    For momentum=True the returned real antisymmetric matrix is P/i. Keeping
    its phase separate permits real arithmetic for mixed P_DVR P_SAM terms.
    """
    c=np.asarray(coefficients,float)
    raw=np.asarray(weights)
    if (c.ndim!=1 or not np.isfinite(c).all() or raw.shape!=c.shape
            or raw.dtype.kind not in 'iu' or np.any(raw<1)
            or isinstance(budget,bool) or not isinstance(budget,int) or budget<0):
        raise ValueError('finite linear coefficients and positive integer weights required')
    matrix,audit=weighted_thermofield_hamiltonian(np.zeros(len(c)),np.zeros((1,1)),
        c[:,None,None],weights,budget,maximum_states=maximum_states,maximum_bytes=maximum_bytes)
    matrix.eliminate_zeros()
    if momentum:
        w=np.asarray(weights,np.int64);states=_occupations(w,budget,_counts(w,budget))
        total=states.sum(axis=1)
        rows=np.repeat(np.arange(len(states)),np.diff(matrix.indptr))
        matrix.data*=total[rows]-total[matrix.indices]
    return matrix,audit
