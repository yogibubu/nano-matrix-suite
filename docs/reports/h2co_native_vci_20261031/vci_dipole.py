"""Exact vectorized polynomial dipole projection in a complete quanta shell."""
from collections import defaultdict
from itertools import product
from math import factorial
import numpy as np


def project_polynomial(basis,vectors,tensors):
    basis=np.asarray(basis,int);vectors=np.asarray(vectors)
    modes=basis.shape[1];cutoff=int(basis.sum(axis=1).max());base=cutoff+1
    if base**modes>128_000_000:raise MemoryError('Occupation lookup exceeds the VCI control budget')
    code_weights=base**np.arange(modes-1,-1,-1,dtype=np.int64)
    codes=basis@code_weights
    lookup=np.full(base**modes,-1,np.int32);lookup[codes]=np.arange(len(basis))
    terms=defaultdict(lambda:np.zeros(3))
    for degree,tensor in enumerate(tensors,1):
        for indices in product(range(modes),repeat=degree):
            p=tuple(indices.count(i) for i in range(modes))
            terms[p]+=tensor[(slice(None),)+indices]/factorial(degree)
    padded=cutoff+len(tensors)+1
    q=np.diag(np.sqrt(np.arange(1,padded)/2),1)
    q=q+q.T
    powers=[np.eye(padded),q]
    for i in range(2,len(tensors)+1):powers.append(powers[-1]@q)
    applied=np.zeros((3,len(basis),vectors.shape[1]),dtype=np.result_type(vectors,float))
    for p,coefficient in terms.items():
        if not np.any(coefficient):continue
        active=[i for i,n in enumerate(p) if n]
        for choices in product(*(range(-p[i],p[i]+1,2) for i in active)):
            shift=np.zeros(modes,int);shift[active]=choices
            target=basis+shift
            valid=np.all(target>=0,axis=1)&(target.sum(axis=1)<=cutoff)
            source=np.flatnonzero(valid)
            if not len(source):continue
            destination=lookup[codes[source]+shift@code_weights]
            if np.any(destination<0):raise ValueError('Dipole projection requires a complete total-quanta shell')
            amplitude=np.ones(len(source))
            for i in active:amplitude*=powers[p[i]][target[source,i],basis[source,i]]
            weighted=amplitude[:,None]*vectors[source]
            # The fixed occupation shift is injective, so no repeated indices.
            for component in np.flatnonzero(coefficient):
                applied[component,destination]+=coefficient[component]*weighted
    return np.asarray([vectors.conj().T@a for a in applied])
