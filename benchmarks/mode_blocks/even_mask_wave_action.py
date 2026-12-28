"""Prepare the exact explicit even-mask change of the second-order wave."""
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix

from diagnose_fixed_column_partners import linear_rectangle
from matrix_trinity.native_resonant_property import _field_value_hashed, _hash, _same_ints


@njit(nogil=True)
def even_mask_wave(initial,final,data,memo):
    """Return T2(masked)-T2(unmasked) on retained, nondegenerate even edges."""
    output=np.zeros(len(initial),np.complex128)
    for i,(n,m) in enumerate(zip(initial,final)):
        s=m-n
        ncode,scode=_hash(n,data.weights),_hash(s,data.weights)
        work=np.zeros(1,np.int64)
        wave=_field_value_hashed(10,n,s,data,work,10**9,memo,ncode,scode)
        norm=_field_value_hashed(13,n,s,data,work,10**9,memo,ncode,scode)
        output[i]=-wave-.5*norm
    return output


def property_table(states,initial,final,values,first):
    """Prepare D1 delta(T2) plus its adjoint on the immutable catalog."""
    index={tuple(n):i for i,n in enumerate(states)}
    src=np.array([index[tuple(n)] for n in initial],np.int64)
    dst=np.array([index[tuple(n)] for n in final],np.int64)
    size=len(states)
    wave=coo_matrix((values,(dst,src)),shape=(size,size)).tocsr()
    if wave.nnz!=len(values):
        raise ValueError('Expected unique retained even-mask edges')
    packed=[]
    for dipole in linear_rectangle(states,states,first):
        x=dipole@wave
        delta=(x+x.getH()).tocoo()
        packed.append((delta.col.astype(np.int64)*size+delta.row,delta.data))
    keys=np.unique(np.concatenate([k for k,_ in packed]))
    moments=np.zeros((len(keys),len(first)),complex)
    for component,(k,v) in enumerate(packed):
        moments[np.searchsorted(keys,k),component]=v
    return keys,moments


@njit(cache=True,inline='always')
def add_mask_property(output,source,target,size,keys,moments):
    key=source*size+target
    index=np.searchsorted(keys,key)
    if index<len(keys) and keys[index]==key:
        output+=moments[index]


def catalogue_codes(states,weights):
    codes=states.astype(np.uint64)@weights
    order=np.argsort(codes,kind='stable')
    return codes[order],order


@njit(cache=True,inline='always')
def _catalogue_index(row,states,weights,codes,order):
    key=_hash(row,weights)
    i=np.searchsorted(codes,key)
    while i<len(codes) and codes[i]==key:
        if _same_ints(states[order[i]],row):
            return order[i]
        i+=1
    return -1


@njit(nogil=True,cache=True)
def add_mask_batch(output,initial,final,states,weights,codes,order,keys,moments):
    for i,(n,m) in enumerate(zip(initial,final)):
        src=_catalogue_index(n,states,weights,codes,order)
        dst=_catalogue_index(m,states,weights,codes,order)
        if src<0 or dst<0:
            raise ValueError('A screened pair is outside the retained catalog')
        add_mask_property(output[i],src,dst,len(states),keys,moments)
