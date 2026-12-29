"""Optional exact parallel exchange, with the original NumPy path retained."""
import os
import numpy as np


def compiled_exchange_module():
    try:
        from . import _df_response_native
        return _df_response_native
    except ImportError:
        return None


def compiled_exchange(oo,vv,vectors,*,threads):
    """Use independent auxiliary slices and one BLAS thread per worker."""
    from threadpoolctl import ThreadpoolController
    module=compiled_exchange_module()
    if module is None:raise RuntimeError('The optional compiled DF exchange kernel is unavailable')
    if int(threads)!=threads or threads<1:raise ValueError('Positive integer thread budget required')
    if np.iscomplexobj(vectors):
        values=compiled_exchange(oo,vv,np.concatenate((vectors.real,vectors.imag)),threads=threads)
        return values[:len(vectors)]+1j*values[len(vectors):]
    vectors=np.ascontiguousarray(vectors,dtype=float)
    result=np.empty_like(vectors)
    with ThreadpoolController().limit(limits=1,user_api='blas'):
        module.exchange(oo,vv,vectors,result,int(threads))
    return result


def compiled_crossed_exchange(factors,vectors,*,threads):
    """Apply sum_P Q_P X^T Q_P with bounded auxiliary-parallel buffers."""
    from threadpoolctl import ThreadpoolController
    module=compiled_exchange_module()
    if module is None or not hasattr(module,'crossed_exchange'):
        raise RuntimeError('The optional compiled crossed DF exchange kernel is unavailable')
    if int(threads)!=threads or threads<1:raise ValueError('Positive integer thread budget required')
    if np.iscomplexobj(vectors):
        values=compiled_crossed_exchange(factors,np.concatenate((vectors.real,vectors.imag)),threads=threads)
        return values[:len(vectors)]+1j*values[len(vectors):]
    vectors=np.ascontiguousarray(vectors,dtype=float)
    result=np.empty_like(vectors)
    with ThreadpoolController().limit(limits=1,user_api='blas'):
        module.crossed_exchange(factors,vectors,result,int(threads))
    return result


def use_compiled_exchange(threads,workload_size,*,crossed=False):
    from matrix_numerics.native import resolve_native_backend
    requested=os.environ.get('MATRIX_PYSCF_DF_CONTRACTION','auto').lower()
    if crossed:requested=os.environ.get('MATRIX_PYSCF_DF_CROSSED_CONTRACTION',requested).lower()
    module=compiled_exchange_module()
    available=module is not None and (not crossed or hasattr(module,'crossed_exchange'))
    if requested=='auto' and available and threads>1 and not module.parallel_available():
        available=False  # Keep threaded NumPy when this build has no parallel kernel.
    choice=resolve_native_backend(extension_available=available,
        extension_name='matrix_pyscf._df_response_native',workload_size=workload_size,
        minimum_work=2_000_000,requested=requested)
    return choice.accelerated
