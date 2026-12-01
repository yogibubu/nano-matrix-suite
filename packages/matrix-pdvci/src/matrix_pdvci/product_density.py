"""Reduced density factors of saved selected-product wavefunctions."""
import numpy as np


def reduced_product_factor(configurations, coefficients, local_sizes, retained_blocks, *,
                           maximum_workspace_bytes=128*1024**2):
    """Return environment rows by retained product columns, without renormalizing.

    For a real overlap table O[final,retained], final populations are exactly
    sum_environment abs(factor @ O.T)**2. This retains all within-block
    coherences and never obtains positivity by clipping density eigenvalues.
    """
    rows = np.asarray(configurations); c = np.asarray(coefficients)
    sizes = tuple(local_sizes); keep = tuple(retained_blocks)
    if (not sizes or any(not isinstance(n,int) or n<1 for n in sizes)
            or len(set(keep)) != len(keep) or any(not isinstance(i,int) or not 0<=i<len(sizes) for i in keep)
            or rows.ndim!=2 or rows.shape[1]!=len(sizes) or rows.dtype.kind not in 'iu'
            or not len(rows) or np.any(rows<0) or np.any(rows>=np.array(sizes))
            or len(np.unique(rows,axis=0))!=len(rows) or c.shape!=(len(rows),) or not np.all(np.isfinite(c))):
        raise ValueError('unique bounded products, finite source vector and retained block indices required')
    external = tuple(i for i in range(len(sizes)) if i not in keep)
    if external:
        environment,inverse = np.unique(rows[:,external],axis=0,return_inverse=True)
        count = len(environment)
    else: inverse = np.zeros(len(rows),dtype=int); count = 1
    dimension = int(np.prod([sizes[i] for i in keep],dtype=object))
    dtype = np.result_type(c.dtype,np.float64)
    if count*dimension*np.dtype(dtype).itemsize>maximum_workspace_bytes:
        raise MemoryError('reduced product factor exceeds workspace')
    columns = np.ravel_multi_index(rows[:,keep].T,tuple(sizes[i] for i in keep)) if keep else np.zeros(len(rows),dtype=int)
    factor = np.zeros((count,dimension),dtype=dtype)
    factor[inverse,columns] = c
    return factor
