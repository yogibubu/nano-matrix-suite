"""Complete partially acquired tensors within finite-group invariant spaces.

Frequency subspaces are supplied explicitly. Small invariant spaces are shared
between equivalent irreducible representations; measured coefficients determine
the least-squares fit. Unidentified invariant coefficients take the minimum-norm
value. A missing tensor entry is never treated as a measured zero.
"""
from collections import Counter
from itertools import combinations_with_replacement, permutations, product
from math import factorial
import numpy as np


def complete_partial_tensor(mode_actions, clusters, rank, observations, *,
                            component_actions=None, tolerance=1e-5):
    """Return a symmetric invariant tensor and acquisition-residual diagnostics.

    ``observations(groups)`` returns (values, acquired_mask) for the Cartesian
    product of the supplied index groups, preceded by a component axis when
    component_actions is supplied. It may return None for a wholly unacquired
    block. Acquired zeros must have a true mask. Covariant components transform
    in the supplied physical representation. Distinct frequency subspaces must
    be invariant, and equivalent real irreducible blocks admit orthogonal
    intertwiners. All computation is local to these small blocks.
    """
    actions=np.asarray(mode_actions,float)
    if actions.ndim!=3 or actions.shape[1]!=actions.shape[2] or rank<1:
        raise ValueError('square finite-group actions and positive tensor rank required')
    ng,n,_=actions.shape
    if not np.all(np.isfinite(actions)) or ng==0 or not np.isfinite(tolerance) or tolerance<=0:
        raise ValueError('finite group actions and positive representation tolerance required')
    clusters=tuple(tuple(map(int,g)) for g in clusters)
    if sorted(i for group in clusters for i in group)!=list(range(n)):
        raise ValueError('frequency clusters must partition every mode exactly once')
    if max(np.max(abs(a.T@a-np.eye(n))) for a in actions)>tolerance:
        raise ValueError('orthogonal mode actions required')
    components=None if component_actions is None else np.asarray(component_actions,float)
    if components is not None:
        if (components.ndim!=3 or components.shape[0]!=ng or components.shape[1]!=components.shape[2]
                or max(np.max(abs(a.T@a-np.eye(components.shape[1]))) for a in components)>tolerance):
            raise ValueError('matching orthogonal property-component actions required')
    front=0 if components is None else 1
    nc=0 if components is None else components.shape[1]
    shape=(n,)*rank if components is None else (nc,)+(n,)*rank
    out=np.zeros(shape,float)
    classes=[];local=[];gauges=[];class_ids=[];leak=0.;intertwiner_error=0.
    for group in clusters:
        ix=np.asarray(group);block=actions[:,ix[:,None],ix]
        other=np.setdiff1d(np.arange(n),ix)
        if len(other):leak=max(leak,float(abs(actions[:,ix[:,None],other]).max()))
        found=None
        for ci,ref in enumerate(classes):
            if ref.shape!=block.shape:continue
            if max(abs(np.trace(ref,axis1=1,axis2=2)-np.trace(block,axis1=1,axis2=2)))>tolerance:continue
            candidates=[];d=len(group)
            for i,j in product(range(d),repeat=2):
                seed=np.zeros((d,d));seed[i,j]=1
                q=sum(b@seed@a.T for a,b in zip(ref,block))/ng
                candidates.append(q)
            q=max(candidates,key=np.linalg.norm)
            u,s,vt=np.linalg.svd(q)
            if min(s)<tolerance:continue
            q=u@vt
            error=float(max(np.max(abs(b@q-q@a)) for a,b in zip(ref,block)))
            if error<=tolerance:found=(ci,q,error);break
        if found is None:
            classes.append(block);found=(len(classes)-1,np.eye(len(group)),0.)
        ci,q,error=found;class_ids.append(ci);gauges.append(q);local.append(block)
        intertwiner_error=max(intertwiner_error,error)
    if leak>tolerance:raise ValueError('frequency subspaces are not symmetry invariant at the declared precision')
    cache={};observed_norm=0.;residual_norm=0.;unobserved_norm=0.;blocks=0;unidentified=0;maximum=0.;unacquired=0
    for labels in combinations_with_replacement(range(len(clusters)),rank):
        groups=tuple(clusters[i] for i in labels)
        supplied=observations(groups)
        if supplied is None:
            unacquired+=1;continue
        data,mask=map(np.asarray,supplied)
        dims=tuple(map(len,groups));dims=dims if not front else (nc,)+dims
        if data.shape!=dims or mask.shape!=dims or mask.dtype!=bool or not np.all(np.isfinite(data[mask])):
            raise ValueError('observation block shape, mask or values are invalid')
        if not np.any(mask):
            unacquired+=1;continue
        pattern=tuple(labels.index(i) for i in labels)
        key=tuple(class_ids[i] for i in labels),pattern
        if key not in cache:
            size=int(np.prod(dims));projector=np.zeros((size,size))
            for g in range(ng):
                t=np.ones((1,1)) if components is None else components[g]
                for ci in key[0]:t=np.kron(t,classes[ci][g])
                projector+=t/ng
            # Permutation symmetry is needed only between identical subspaces.
            perms=[p for p in permutations(range(rank)) if tuple(labels[i] for i in p)==labels]
            sym=np.zeros_like(projector);identity=np.eye(size).reshape(dims+(size,))
            for p in perms:
                axes=tuple(range(front))+tuple(front+i for i in p)+(front+rank,)
                sym+=identity.transpose(axes).reshape(size,size)/len(perms)
            projector=sym@projector
            ev,U=np.linalg.eigh((projector+projector.T)/2)
            cache[key]=U[:,ev>.5]
        U=cache[key]
        rotation=np.ones((1,1)) if components is None else np.eye(nc)
        for i in labels:rotation=np.kron(rotation,gauges[i])
        U=rotation@U
        structural_zero=np.sum(U*U,axis=1)<=32*np.finfo(float).eps*ng
        U[structural_zero]=0.
        obs=mask.ravel();values=data.ravel()[obs]
        if U.shape[1]:
            alpha,_,identified,_=np.linalg.lstsq(U[obs],values,rcond=tolerance)
            fit=U@alpha;unidentified+=U.shape[1]-identified
        else:fit=np.zeros(data.size)
        delta=fit[obs]-values
        multiplicity=factorial(rank)
        for count in Counter(labels).values():multiplicity//=factorial(count)
        observed_norm+=multiplicity*float(values@values);residual_norm+=multiplicity*float(delta@delta)
        unobserved_norm+=multiplicity*float(fit[~obs]@fit[~obs]);maximum=max(maximum,float(abs(delta).max(initial=0)))
        fitted=fit.reshape(dims);seen=set()
        for p in permutations(range(rank)):
            signature=tuple(labels[i] for i in p)
            if signature in seen:continue
            seen.add(signature);axes=tuple(range(front))+tuple(front+i for i in p)
            index_groups=tuple(groups[i] for i in p)
            index_groups=index_groups if not front else (tuple(range(nc)),)+index_groups
            out[np.ix_(*index_groups)]=fitted.transpose(axes)
        blocks+=1
    return out,dict(observed_relative_residual=float(np.sqrt(residual_norm/max(observed_norm,1e-300))),
        observed_maximum_correction=maximum,completed_unobserved_norm=float(np.sqrt(unobserved_norm)),
        fitted_blocks=blocks,canonical_invariant_spaces=len(cache),unidentified_dimensions_in_observed_blocks=int(unidentified),wholly_unacquired_blocks=unacquired,
        maximum_intertwiner_error=intertwiner_error,maximum_cross_subspace_action=leak,
        scope='Least-squares invariant completion of explicitly observed entries; unidentifiable invariant coefficients take minimum norm. No unacquired entry is an observed zero.')
