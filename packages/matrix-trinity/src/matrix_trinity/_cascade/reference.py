"""Sparse assigned eigenvectors from the saved finite reference."""
import numpy as np
from scipy.sparse import coo_matrix

def reference_columns(reference):
    """Assemble disjoint saved blocks directly, retaining the original cutoff."""
    n=len(reference['states']);covered=np.zeros(n,bool);blocks=[]
    for k in range(int(reference['block_count'])):
        ix=np.asarray(reference[f'indices_{k}'])
        if (ix.ndim!=1 or ix.dtype.kind not in 'iu' or np.any(ix<0) or np.any(ix>=n)
                or len(np.unique(ix))!=len(ix) or np.any(covered[ix])):
            raise ValueError('Disjoint square saved reference blocks required')
        covered[ix]=True;blocks.append((k,ix))
    identity=np.flatnonzero(~covered)
    rows=[identity];cols=[identity];values=[np.ones(len(identity),complex)]
    for k,ix in blocks:
        block=np.asarray(reference[f'c_{k}'],dtype=complex)
        if block.shape!=(len(ix),len(ix)):
            raise ValueError('Disjoint square saved reference blocks required')
        # The predecessor zeroes abs(c)<1e-12 after assigning whole blocks.
        # Missing diagonal entries in a block must override the identity too.
        r,c=np.nonzero(~(abs(block)<1e-12))
        rows.append(ix[r]);cols.append(ix[c]);values.append(block[r,c])
    result=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsc()
    result.eliminate_zeros()
    return result
