"""First-order action on a fixed column through exact one-step virtual joins.

For D2 + D1 W1 + W1† D1, only D1 neighbours of the retained bra or ket
are needed. These are intermediate occupations, not new retained levels.
The exact native cubic masks and scalar denominators are applied once per
joined wave edge; no retained-to-retained moment table is formed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import socket
from time import monotonic

import numpy as np
from numba import njit, types
from numba.typed import Dict
from threadpoolctl import threadpool_limits

from diagnose_fixed_column_partners import endpoint_block
from prepare_cascade_case import load_field
from requalify_cascade import atomic, result_from_reference, save, sha
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import (
    NativeResonantProperty, _bare, _field_value_hashed, _hash, _same_target,
)


@njit(cache=True)
def _codes(states,weights):
    return np.array([_hash(row,weights) for row in states],np.uint64)


def index(states,weights):
    states=np.ascontiguousarray(states,np.int64)
    codes=_codes(states,weights)
    order=np.argsort(codes,kind='stable')
    lookup=Dict.empty(key_type=types.uint64,value_type=types.int64)
    _fill_lookup(codes,lookup)
    return states,codes[order],order,lookup


@njit(cache=True)
def _fill_lookup(codes,lookup):
    for j,h in enumerate(codes):
        lookup[h]=-2 if h in lookup else j


@njit(inline='always')
def _get(n,shift,h,basis):
    states,codes,order,lookup=basis
    if h not in lookup:
        return -1
    j=lookup[h]
    if j>=0:
        return j if _same_target(states[j],n,shift) else -1
    if j==-2:
        k=np.searchsorted(codes,h)
        while k<len(codes) and codes[k]==h:
            j=order[k]
            if _same_target(states[j],n,shift):
                return j
            k+=1
    return -1


def neighbours(states,shifts):
    """No excitation or energy truncation: all valid D1 intermediates."""
    parts=[]
    for s in shifts:
        part=states+s
        parts.append(part[np.all(part>=0,axis=1)])
    if not parts:
        return np.empty((0,states.shape[1]),np.int64)
    return np.unique(np.concatenate(parts),axis=0)


@njit(nogil=True)
def primitive_scatter(kind,states,ket,target,data):
    out=np.zeros((len(target[0]),data.coefficients.shape[1]),np.complex128)
    for i,n in enumerate(states):
        code=_hash(n,data.weights)
        for g in range(data.offsets[kind],data.offsets[kind+1]):
            j=_get(n,data.shifts[g],np.uint64(code+data.hashes[g]),target)
            if j>=0:
                out[j]+=ket[i]*_bare(g,n,data)
    return out


@njit(nogil=True)
def wave_scatter(states,ket,target,data,memo):
    out=np.zeros(len(target[0]),np.complex128)
    work=0; edges=0
    for i,n in enumerate(states):
        code=_hash(n,data.weights)
        counter=np.zeros(1,np.int64)
        for g in range(data.offsets[1]):
            s=data.shifts[g]
            j=_get(n,s,np.uint64(code+data.hashes[g]),target)
            if j>=0:
                edges+=1
                x=_field_value_hashed(5,n,s.astype(np.int64),data,counter,10**9,
                                      memo,code,data.hashes[g])
                out[j]+=ket[i]*x
        work+=counter[0]
    return out,edges,work


@njit(nogil=True)
def adjoint_gather(rows,intermediate,values,data,memo):
    out=np.zeros((len(rows),data.coefficients.shape[1]),np.complex128)
    edges=0; work=0
    for i,n in enumerate(rows):
        code=_hash(n,data.weights)
        counter=np.zeros(1,np.int64)
        for g in range(data.offsets[1]):
            s=data.shifts[g]
            j=_get(n,s,np.uint64(code+data.hashes[g]),intermediate)
            if j>=0:
                edges+=1
                x=_field_value_hashed(5,n,s.astype(np.int64),data,counter,10**9,
                                      memo,code,data.hashes[g])
                out[i]+=np.conjugate(x)*values[j]
        work+=counter[0]
    return out,edges,work


@njit(nogil=True)
def linear_gather(rows,intermediate,values,data):
    out=np.zeros((len(rows),data.coefficients.shape[1]),np.complex128)
    for i,n in enumerate(rows):
        code=_hash(n,data.weights)
        for g in range(data.offsets[2],data.offsets[3]):
            j=_get(n,-data.shifts[g],np.uint64(code-data.hashes[g]),intermediate)
            if j>=0:
                out[i]+=values[j]*_bare(g,intermediate[0][j],data)
    return out


def first_order_action(provider,initial,ket,final,workers=1,progress=None):
    """Coherent D1/D2 action with native W1 on exact, one-hop virtual support."""
    data=provider.data
    linear=data.shifts[data.offsets[2]:data.offsets[3]].astype(np.int64)
    fin=index(final,data.weights)
    before=index(neighbours(final,-linear),data.weights)
    after=index(neighbours(initial,linear),data.weights)
    if progress:progress('prepared-virtual-joins',before=len(before[0]),after=len(after[0]))
    # Compile once before the shared read-only indexes enter the worker pool.
    primitive_scatter(2,initial[:0],ket[:0],after,data)
    wave_scatter(initial[:0],ket[:0],before,data,provider._field_cache())
    z=np.zeros((len(after[0]),provider.components),complex)
    adjoint_gather(final[:0],after,z,data,provider._field_cache())
    linear_gather(final[:0],before,np.zeros(len(before[0]),complex),data)
    v=np.zeros(len(before[0]),complex)
    w=np.zeros((len(final),provider.components),complex)
    edges=work=0
    spans=[x for x in np.array_split(np.arange(len(initial)),workers) if len(x)]
    target_spans=[x for x in np.array_split(np.arange(len(final)),workers) if len(x)]
    with ThreadPoolExecutor(workers) as pool:
        def direct(rows):
            return (primitive_scatter(2,initial[rows],ket[rows],after,data),
                    primitive_scatter(3,initial[rows],ket[rows],fin,data))
        for x,y in pool.map(direct,spans):
            z+=x;w+=y
        if progress:progress('primitive-actions-complete')
        def forward(rows):
            return wave_scatter(initial[rows],ket[rows],before,data,provider._field_cache())
        for x,e,k in pool.map(forward,spans):
            v+=x;edges+=e;work+=k
        if progress:progress('forward-wave-complete',edges=edges,work=work)
        def reverse(rows):
            return adjoint_gather(final[rows],after,z,data,provider._field_cache())
        for rows,(x,e,k) in zip(target_spans,pool.map(reverse,target_spans)):
            w[rows]+=x;edges+=e;work+=k
    w+=linear_gather(final,before,v,data)
    return w,dict(before=len(before[0]),after=len(after[0]),scalar_edges=edges,scalar_work=work)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','checkpoint','output'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--source',type=int,required=True)
    p.add_argument('--existing-full',type=Path)
    p.add_argument('--prefix',type=int)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if a.workers<1:
        raise ValueError('Positive workers required')
    a.output.mkdir(parents=True,exist_ok=True);t=monotonic()
    def status(phase,**kw):
        item=dict(phase=phase,elapsed_s=monotonic()-t,**kw)
        atomic(a.output/'status.json',item);print(json.dumps(item),flush=True)
    model=a.model/'reference.npz'
    config=json.loads((a.checkpoint/'inputs.json').read_text())
    for path in (model,a.case/'field.npz',a.case/'dipole.npz'):
        if sha(path)!=config['files'][str(path.resolve())]:
            raise ValueError('Fixed physical input differs')
    with np.load(a.checkpoint/'inventory.npz') as inv:
        sources=inv['sources'];targets=inv['targets']
    ref=np.load(model);states=ref['states'];identity=str(ref['identity'])
    ids,c,j=endpoint_block(ref,a.source)
    ket=np.zeros(len(states),complex);ket[ids]=np.where(abs(c[:,j])>=1e-12,c[:,j],0.);del c
    np.testing.assert_array_equal(np.sort(sources),np.flatnonzero(ket))
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    prop=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,
        modalized=_modalize_sonic_field(field),support_wave_limit=np.inf,maximum_work=10**9,
        moment_cache_bytes=0,field_cache_bytes=64*1024**2,structural_cache_bytes=64*1024**2)
    if a.existing_full is not None:
        if a.prefix is None or not 0<a.prefix<len(sources):
            raise ValueError('A proper saved prefix is required')
        with np.load(a.existing_full) as z:
            if str(z['identity'])!=identity or int(z['source'])!=a.source:
                raise ValueError('Existing complete first-order action differs')
            np.testing.assert_array_equal(z['targets'],targets)
            full=z['amplitude']
        # Both orientations of a completed packet contribute, but the
        # reciprocal source must itself occur in the retained bra union.
        early=sources[:a.prefix]
        initial=sources[a.prefix:]
        initial=initial[np.isin(initial,targets)]
        mirror=np.flatnonzero(np.isin(targets,early))
        first,_=first_order_action(provider,states[early],ket[early],states[targets],a.workers,status)
        if len(mirror) and len(initial):
            second,_=first_order_action(provider,states[initial],ket[initial],states[targets[mirror]],a.workers,status)
            first[mirror]+=second
        save(a.output/'prefix_control.npz',identity=identity,source=a.source,prefix=a.prefix,
             targets=targets,full_amplitude=full,prefix_amplitude=first,
             full_sha256=sha(a.existing_full))
        status('first-order-prefix-control-complete',prefix=a.prefix)
        return
    # Short distributed comparison on the real field before the whole action.
    k=sources[np.linspace(0,len(sources)-1,64,dtype=int)]
    # Include a dense group of low excitations as well as dispersed bra rows.
    q=np.unique(np.r_[targets[:128],targets[np.linspace(0,len(targets)-1,128,dtype=int)]])
    candidate,_=first_order_action(provider,states[k],ket[k],states[q],a.workers)
    direct=np.zeros_like(candidate)
    for i in k:
        initial=np.repeat(states[i:i+1],len(q),axis=0)
        direct+=ket[i]*provider.lower_order_moments(initial,states[q])[:,1]
    error=float(np.max(abs(candidate-direct),initial=0.))
    np.testing.assert_allclose(candidate,direct,atol=2e-11,rtol=2e-9)
    status('direct-real-field-control-passed',maximum_error_au=error)
    value,report=first_order_action(provider,states[sources],ket[sources],states[targets],a.workers,status)
    if not np.all(np.isfinite(value)):
        raise ValueError('Nonfinite factored action')
    save(a.output/'first_order_action.npz',identity=identity,source=a.source,targets=targets,amplitude=value)
    status('first-order-action-complete',maximum_control_error_au=error,**report)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
