"""Sparse retained-space ranked correction, for termwise coherent contraction."""
import numpy as np
from scipy.sparse import coo_matrix

from diagnose_fixed_column_partners import linear_rectangle


def ranked_fixed_operators(states,first,terms,ranking,count):
    external=terms['external']
    order=ranking['external_occupations'][:count]
    if len(order)!=count or len(np.unique(order,axis=0))!=count:
        raise ValueError('Distinct ranked occupations required')
    lookup={tuple(n):i for i,n in enumerate(external)}
    ids=np.array([lookup[tuple(n)] for n in order],np.int64)
    q=np.full(len(external),-1,np.int64);q[ids]=np.arange(len(ids))
    cols=q[terms['cols']]
    use=cols>=0
    value=-(terms['wave']+.5*terms['norm'])
    a=coo_matrix((value[use],(cols[use],terms['rows'][use])),
                 shape=(count,len(states))).tocsr()
    ops=[]
    for dip in linear_rectangle(states,external[ids],first):
        x=dip@a
        result=(x+x.getH()).tocsc()
        result.eliminate_zeros()
        result.sort_indices()
        ops.append(result)
    return tuple(ops),int(use.sum())


def covered_ranked_action(ops,ket,early,targets):
    """The same oriented pairs represented by a completed canonical prefix."""
    selected=np.zeros_like(ket)
    selected[early]=ket[early]
    remaining=np.zeros_like(ket)
    remaining[targets]=ket[targets]-selected[targets]
    result=np.column_stack([d@selected for d in ops])
    for k,d in enumerate(ops):
        result[early,k]+=d[early,:]@remaining
    return result


def ranked_row(ops,source,targets):
    """Lookup the correction on precisely the requested bra indices."""
    values=[]
    for d in ops:
        column=d[targets,source]
        values.append(np.asarray(column.toarray() if hasattr(column,'toarray') else column).ravel())
    return np.column_stack(values)


def audited_wave_operators(states,first,terms,ranking,count):
    """Known baseline wave terms after the ranked change; no extra projector.

    The baseline already contains the finite external W2 terms. For the
    selected contacts they cancel against the ranked correction and only
    the normalization remains. The unselected W2 terms are unchanged.
    """
    external=terms['external']
    order=ranking['external_occupations'][:count]
    chosen=set(map(tuple,order))
    if len(chosen)!=count:
        raise ValueError('Distinct ranked occupations required')
    selected=np.array([tuple(n) in chosen for n in external])
    if selected.sum()!=count:
        raise ValueError('Unknown ranked occupations')
    cols=terms['cols']
    values=np.where(selected[cols],-.5*terms['norm'],terms['wave'])
    a=coo_matrix((values,(cols,terms['rows'])),shape=(len(external),len(states))).tocsr()
    ops=[]
    for d in linear_rectangle(states,external,first):
        x=d@a
        y=(x+x.getH()).tocsc()
        y.eliminate_zeros()
        y.sort_indices()
        ops.append(y)
    return tuple(ops)
