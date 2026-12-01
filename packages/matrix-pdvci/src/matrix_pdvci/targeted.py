"""Second-order dressing of requested variational roots, resolved by symmetry.

H0 is the full selected block plus the diagonal external block. Only the
requested roots (and any near-degenerate partners) receive perturbative
columns. Unrequested selected eigenstates remain second-order intermediate
states for the property transformation; they do not create high-energy poles.
"""
import numpy as np
from scipy.sparse import csc_matrix
from .effective import CanonicalWaveOperator, _dense, _diagonal, _offdiagonal, _safe_denominators
from .symmetry import block_eigh
from .score_kernel import score_candidates


def target_problem(matrix, properties, selected, external, labels, settings, *,
                   root_indices=None, return_details=False):
    hpp=matrix[np.ix_(selected,selected)]
    # No external space means no unrequested P intermediates are needed.
    count=settings.roots if not len(external) and root_indices is None else None
    ep,up,plabels=block_eigh(hpp,[labels[i] for i in selected],roots=count)
    eq=_diagonal(matrix)[external]
    hqp=_dense(matrix[np.ix_(external,selected)])
    vqq=csc_matrix(_offdiagonal(matrix[np.ix_(external,external)]))
    requested = (list(range(min(settings.roots, len(ep)))) if root_indices is None
                 else list(root_indices))
    if not requested or len(set(requested)) != len(requested) or any(
        i < 0 or i >= len(ep) for i in requested
    ):
        raise ValueError("invalid requested variational root indices")
    chosen = list(requested)
    # Include every near-degenerate partner without including unrelated roots.
    for i in range(len(ep)):
        if i not in chosen and any(abs(ep[i]-ep[j]) < settings.denominator_floor_cm for j in chosen):
            chosen.append(i)
    while True:
        remaining = [i for i in range(len(ep)) if i not in chosen]
        ur=up[:,chosen]; er=ep[chosen]; uc=up[:,remaining]
        gap=er[None,:]-eq[:,None]
        den=_safe_denominators(gap,settings.denominator_floor_cm)
        coupling=hqp@ur
        x=coupling/den
        y=(vqq@x)/den
        pcq=uc.conj().T@hqp.conj().T
        pcden=_safe_denominators(er[None,:]-ep[remaining,None],settings.denominator_floor_cm)
        pcsecond=(pcq@x)/pcden
        partner=np.flatnonzero(np.max(abs(pcsecond),axis=1,initial=0)>settings.maximum_external_amplitude)
        if not len(partner):
            break
        chosen.extend(remaining[i] for i in partner)
    unsafe=np.flatnonzero(np.maximum(np.max(abs(x),axis=1,initial=0),
                                     np.max(abs(y),axis=1,initial=0))>settings.maximum_external_amplitude)
    if len(unsafe):
        return (None, unsafe, None) if return_details else (None, unsafe)
    correction=coupling.conj().T@x
    dressed=np.diag(er)+.5*(correction+correction.conj().T)
    energies,c,rlabels=block_eigh(dressed,[plabels[i] for i in chosen])
    nr = len(requested)
    if root_indices is None:
        take = np.arange(nr)
    else:
        from scipy.optimize import linear_sum_assignment
        _, take = linear_sum_assignment(-abs(c[:nr, :])**2)
    energies=energies[take]; c=c[:,take]; rlabels=tuple(rlabels[i] for i in take)
    vectors=ur@c
    internal=(uc@pcsecond@ur.conj().T if len(external) and len(remaining) else None)
    wave=CanonicalWaveOperator(tuple(selected),tuple(external),x@ur.conj().T,
        y@ur.conj().T,internal)
    xc=x@c; yc=y@c
    energy_scores=np.max(abs(np.real((coupling@c).conj()*xc)),axis=1,initial=0)
    wave_scores=np.max(abs(xc+yc)**2,axis=1,initial=0)
    property_scores=np.zeros(len(external))
    if properties and len(external):
        cached=[]; extras=[]
        strength=np.zeros((nr,nr))
        metric=x.conj().T@x
        for op in properties:
            opp=ur.conj().T@(_dense(op[np.ix_(selected,selected)])@ur)
            opq=ur.conj().T@_dense(op[np.ix_(selected,external)])
            oqp=opq.conj().T
            oqq=op[np.ix_(external,external)]
            orc=ur.conj().T@(_dense(op[np.ix_(selected,selected)])@uc)
            # Removing external a also removes its path through an unrequested
            # selected eigenstate. Keep this term in both moments and scores.
            extra=np.einsum('rp,pa,pt->art',orc,pcq,1/pcden,optimize=True)*x[:,None,:]
            extra=extra+extra.conj().transpose(0,2,1)
            extra=np.einsum('ir,aij,jt->art',c.conj(),extra,c,optimize=True)
            u=c.conj().T@opq; v=oqp@c
            ox=oqq@xc; xo=xc.conj().T@oqq
            z=c.conj().T@opp@x.conj().T; w=x@opp@c
            moments=(c.conj().T@opp@c+u@(xc+yc)+(xc+yc).conj().T@v+xc.conj().T@ox
                -.5*c.conj().T@(metric@opp+opp@metric)@c+extra.sum(axis=0))
            strength+=abs(moments)**2
            cached.append((u.T,v,ox,xo.T,z.T,w,np.asarray(oqq.diagonal()),moments))
            extras.append(extra)
        arrays=[np.ascontiguousarray(np.stack([row[i] for row in cached])) for i in range(8)]
        property_scores=score_candidates(x,xc,yc,c,den,vqq.indptr,vqq.indices,vqq.data,
            strength,*arrays,extra=np.ascontiguousarray(extras),workers=settings.workers)
    result = (energies,vectors,wave,energy_scores,wave_scores,property_scores,rlabels)
    if return_details:
        details = dict(ur=ur, uc=uc, x=x, y=y, pcq=pcq, pcden=pcden,
                       den=den, c=c, vqq=vqq, chosen=tuple(chosen), requested=tuple(requested))
        return result, unsafe, details
    return result, unsafe
