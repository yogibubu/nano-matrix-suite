"""Linear assembly of observed local jets from directional Hessians.

The trailing axis may contain many analytic response columns. The equations
are the centered directional-Hessian equations used for field acquisition;
no molecular energies or transition frequencies are generated as targets.
"""
import itertools
import numpy as np


def assemble_directional_hessian_jets(h0, axis_plus, axis_minus,
                                     mixed_plus, mixed_minus, directions,
                                     step, parity):
    h0=np.asarray(h0); n=h0.shape[0]; tail=h0.shape[2:]
    if h0.shape[:2]!=(n,n) or step<=0:raise ValueError('Square Hessian and positive step required')
    parity=np.asarray(parity)
    if parity.shape!=(n,) or not np.isin(parity,[-1,1]).all():raise ValueError('Mode reflection characters required')
    ap,am=np.asarray(axis_plus),np.asarray(axis_minus)
    if ap.shape!=(n,n,n)+tail or am.shape!=ap.shape:raise ValueError('One pair of axis Hessians per mode required')
    raw3=(ap-am)/(2*step); raw4=(ap+am-2*h0)/step**2
    f3=np.zeros((n,)*3+tail); f4=np.zeros((n,)*4+tail)
    allowed=lambda ids:np.prod(parity[list(ids)])==1
    for ids in itertools.combinations_with_replacement(range(n),3):
        if not allowed(ids):continue
        permutations=set(itertools.permutations(ids))
        value=np.mean([raw3[k,i,j] for i,j,k in permutations],axis=0)
        for p in permutations:f3[p]=value
    for ids in itertools.combinations_with_replacement(range(n),4):
        if len(set(ids))==4 or not allowed(ids):continue
        estimates=[]
        for k in set(ids):
            if ids.count(k)>=2:
                rest=list(ids);rest.remove(k);rest.remove(k)
                estimates.append(raw4[k,rest[0],rest[1]])
        value=np.mean(estimates,axis=0)
        for p in set(itertools.permutations(ids)):f4[p]=value
    missing=[p for p in itertools.combinations(range(n),4) if allowed(p)]
    if missing:
        pairs=list(itertools.combinations(range(n),2)); blocks=[];rhs=[]
        for hp,hm,v in zip(mixed_plus,mixed_minus,directions,strict=True):
            remainder=(.5*(hp+hm)-h0)/step**2-.5*np.einsum('abij...,i,j->ab...',f4,v,v)
            a=np.zeros((len(pairs),len(missing)))
            for col,ids in enumerate(missing):
                for row,(i,j) in enumerate(pairs):
                    if i in ids and j in ids:
                        k,l=[t for t in ids if t not in (i,j)];a[row,col]=v[k]*v[l]
            blocks.append(a);rhs.extend(remainder[i,j] for i,j in pairs)
        a=np.vstack(blocks);rhs=np.asarray(rhs)
        values,_,rank,_=np.linalg.lstsq(a,rhs.reshape(len(rhs),-1),rcond=None)
        if rank!=len(missing):raise ValueError('Directional design does not resolve the requested quartics')
        values=values.reshape((len(missing),)+tail)
        for ids,value in zip(missing,values):
            for p in itertools.permutations(ids):f4[p]=value
    return f3,f4
