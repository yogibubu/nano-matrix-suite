"""Exact sparse preparation of finite resonant canonical SCTST bath blocks.

All nonzero couplings are retained. Sparsity is computational, not a reduced
Hamiltonian approximation. Limits apply to block memory and number of states.
"""
from functools import lru_cache
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from matrix_trinity.transition_state import _weyl_ladder,_basis


@lru_cache(maxsize=2)
def _blocks(polynomial,basis,reaction,modes,maximum_bytes):
    lookup={state:i for i,state in enumerate(basis)};stable=[i for i in range(modes) if i!=reaction]
    rows=[[] for _ in range(3)];cols=[[] for _ in range(3)];values=[[] for _ in range(3)]
    for key,coefficient in polynomial:
        a,b=key[2*reaction:2*reaction+2]
        if a!=b or a>2:raise ValueError('reactive action must be conserved through degree four')
        factors=[(0,1.)] if a==0 else [(1,1.)] if a==1 else [(2,1.),(0,-.25)]
        for col,state in enumerate(basis):
            target=list(state);value=coefficient
            for j,mode in enumerate(stable):
                if key[2*mode] or key[2*mode+1]:
                    target[j],factor=_weyl_ladder(key[2*mode],key[2*mode+1],state[j]);value*=factor
            row=lookup.get(tuple(target))
            if row is not None and value!=0:
                for power,factor in factors:
                    rows[power].append(row);cols[power].append(col);values[power].append(value*factor)
    matrices=[]
    for row,col,value in zip(rows,cols,values):
        matrix=coo_matrix((value,(row,col)),shape=(len(basis),len(basis)),dtype=complex).tocsr()
        matrix.sum_duplicates();matrix.eliminate_zeros();matrices.append(matrix)
    graph=sum(abs(matrix) for matrix in matrices);count,labels=connected_components(graph,directed=False)
    groups=[np.flatnonzero(labels==i) for i in range(count)]
    required=sum(len(g)**2*16*6 for g in groups)
    if required>maximum_bytes:raise MemoryError('canonical resonant block memory budget exceeded')
    blocks=[]
    for group in groups:
        block=[matrix[group][:,group].toarray() for matrix in matrices]
        for matrix in block:
            if not np.all(np.isfinite(matrix)) or np.linalg.norm(matrix-matrix.conj().T)>1e-9*max(1.,np.linalg.norm(matrix)):
                raise ValueError('non-Hermitian/nonfinite sparse channel block')
            matrix[:]=(matrix+matrix.conj().T)/2
        blocks.append(tuple(block))
    return blocks,required


def sparse_canonical_operator(normal_form,bath_states,interval,*,maximum_states=100000,maximum_dense_bytes=512*1024**2):
    # Validate occupations without imposing a fictitious full dense matrix budget.
    basis=_basis(bath_states,len(normal_form.field.signed_frequencies_cm)-1,maximum_states,
                 max(maximum_dense_bytes,len(bath_states)**2*16*6))
    interval=np.asarray(interval,float)
    if interval.shape!=(2,) or not np.all(np.isfinite(interval)) or interval[0]>=interval[1]:raise ValueError('ordered finite action interval required')
    blocks,used=_blocks(tuple(normal_form.polynomial.items()),basis,normal_form.field.reaction_mode,
                        len(normal_form.field.signed_frequencies_cm),maximum_dense_bytes)
    singleton=[(a.item().real,b.item().real,c.item().real) for a,b,c in blocks if len(a)==1]
    single=np.array(singleton).reshape(-1,3)
    coupled=[block for block in blocks if len(block[0])>1]
    @lru_cache(maxsize=1024)
    def spectrum(action):
        values=[single[:,0]+action*single[:,1]+action*action*single[:,2]]
        values.extend(np.linalg.eigvalsh(a+action*b+action*action*c) for a,b,c in coupled)
        return np.sort(np.concatenate(values))
    minimum=float('inf');largest=0.
    for I in interval:
        if len(single):
            slopes=single[:,1]+2*I*single[:,2];minimum=min(minimum,float(min(slopes)));largest=max(largest,float(max(abs(slopes))))
        for a,b,c in coupled:
            slopes=np.linalg.eigvalsh(b+2*I*c);minimum=min(minimum,float(min(slopes)));largest=max(largest,float(max(abs(slopes))))
    minimum-=64*np.finfo(float).eps*len(basis)*max(1.,largest)
    if minimum<=0:raise ValueError('channel monotonicity not certified on this action interval')
    spectrum.block_sizes=[len(a) for a,b,c in blocks];spectrum.block_memory_bytes=used
    return spectrum,interval,minimum
