"""Complete restricted X/Y response using the existing exact DF/GGA owners.

Only the representation of the contractions changes. The operator, occupied
and virtual spaces, functional and quadrature remain those of the reference.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
import numpy as np


def cached_full_response_action(mean_field,directory,*,blocksize=32,profile=False):
    """Build/resume exact MO caches; return the complete full TDDFT action.

    No SCF is performed. Callers must independently qualify the returned action
    against PySCF's original ``TDDFT.gen_vind`` before production use.
    """
    from pyscf import lib
    from threadpoolctl import threadpool_limits
    from .df_tda import cached_df_action,DFCoulombTensor,exchange_terms,_BLAS_LOCK
    from .tda_operator import _molecule_signature
    directory=Path(directory)
    previous=os.environ.get('MATRIX_PYSCF_GRID_BACKEND')
    os.environ['MATRIX_PYSCF_GRID_BACKEND']='mo'
    try:
        setup,diagonal,metadata=cached_df_action(mean_field,directory/'components',blocksize=blocksize)
    finally:
        if previous is None:os.environ.pop('MATRIX_PYSCF_GRID_BACKEND',None)
        else:os.environ['MATRIX_PYSCF_GRID_BACKEND']=previous
    c,o=np.asarray(mean_field.mo_coeff),np.asarray(mean_field.mo_occ)
    co,cv=np.asarray(c[:,o==2],order='F'),np.asarray(c[:,o==0],order='F')
    no,nv=co.shape[1],cv.shape[1];n=no*nv
    coulomb,xc=setup.coulomb_tensor,setup.orbital_xc
    if coulomb is None or xc is None:
        raise RuntimeError('Complete exact Coulomb and GGA caches are required')
    exchanges=[]
    terms=[(omega,weight) for omega,weight in exchange_terms(mean_field) if weight!=0]
    if len(terms)!=len(setup.exchange_tensors):
        raise RuntimeError('Incomplete functional exchange decomposition')
    for (omega,weight),ka in zip(terms,setup.exchange_tensors,strict=True):
        kb=coulomb
        if omega is not None:
            with mean_field.with_df.range_coulomb(omega) as fitting:
                kb=DFCoulombTensor(fitting,co,cv,directory/'crossed',
                    signature=dict(molecule_sha256=_molecule_signature(mean_field.mol),omega=omega),
                    blocksize=blocksize)
        exchanges.append((weight,ka,kb))

    timings={}
    def measured(name,operation):
        if not profile:return operation()
        started=time.perf_counter();result=operation()
        timings[name]=timings.get(name,0.)+time.perf_counter()-started
        return result

    def batch(values):
        values=np.asarray(values)
        if values.ndim!=2 or values.shape[1]!=2*n or not np.isfinite(values).all():
            raise ValueError('Complete finite X/Y amplitudes required')
        if np.iscomplexobj(values):
            result=batch(np.concatenate([values.real,values.imag]))
            return result[:len(values)]+1j*result[len(values):]
        count=len(values);x,y=values[:,:n],values[:,n:]
        with _BLAS_LOCK,threadpool_limits(limits=lib.num_threads(),user_api='blas'):
            summed=x+y
            jxc=measured('coulomb',lambda:coulomb.apply(summed))+measured('gga',lambda:xc.apply(summed))
            upper=diagonal*x+jxc;lower=-diagonal*y-jxc
            both=np.concatenate([x,y]).reshape(2*count,no,nv)
            for term,(weight,ka,kb) in enumerate(exchanges):
                aa=measured(f'exchange_A_{term}',lambda:ka.apply(both)).reshape(2*count,n)
                bb=measured(f'exchange_B_{term}',lambda:kb.apply_crossed_exchange(
                    both,occupied=no,virtual=nv)).reshape(2*count,n)
                upper-=weight*(aa[:count]+bb[count:])
                lower+=weight*(bb[:count]+aa[count:])
        result=np.concatenate([upper,lower],axis=1)
        if not np.isfinite(result).all():raise RuntimeError('Nonfinite full response product')
        return result

    def action(value):
        value=np.asarray(value)
        if value.shape!=(2*n,):raise ValueError('One complete X/Y vector required')
        return batch(value[None])[0]
    action.batch=batch
    action.timings=timings
    return action,np.r_[diagonal,-diagonal],dict(metadata,
        response_backend='complete X/Y with exact cached DF and GGA contractions',
        full_XY=True,B_crossed_exchange=True,orbital_truncation=False)
