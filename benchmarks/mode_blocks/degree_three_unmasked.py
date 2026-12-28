"""Test reuse of the connected degree-three moment between occupations."""
import numpy as np
from numba import njit, types
from numba.typed import Dict

from matrix_trinity.native_resonant_property import (
    _bare, _field_value, _find_code, _hash, _internal_code, _orders, _same_ints,
)


def remove_even_masks(data):
    return data._replace(mask_states=data.mask_states[:0],mask_hashes=data.mask_hashes[:0],
                         mask_offsets=data.mask_offsets[:1],mask_targets=data.mask_targets[:0])


def workspace():
    return Dict.empty(key_type=types.uint64,
                      value_type=types.Tuple((types.int64[::1],types.complex128[::1])))


def floor_candidates(data,tables):
    degree=np.abs(data.shifts[:data.offsets[1]]).sum(1)
    tiny=(degree==3)&(tables.cubic_scale>0)&(tables.cubic_scale<=1e-12)&(tables.wave_scale>0)
    return np.flatnonzero(tiny|(degree==1))


@njit(cache=True,inline='always')
def _ladder(n,m):
    out=1.
    for j in range(len(n)):
        for k in range(min(n[j],m[j])+1,max(n[j],m[j])+1):
            out*=np.sqrt(k)
    return out


@njit(cache=True)
def floor_polynomial(s,data,tables,candidates):
    """Coefficients in the spectator occupation bound for unmasked order two."""
    out=np.zeros(3)
    if len(tables.unsafe):
        out[0]=np.inf
        return out
    code=_hash(s,data.weights)
    total=-np.dot(data.omega,s.astype(np.float64))
    denominator=np.zeros(len(tables.linear))
    for token in range(1,len(denominator)):
        c=tables.linear[token]
        if not c:
            continue
        mode=(token-1)//2
        step=1 if token%2==0 else -1
        denominator[token]=abs(total+step*data.omega[mode])
        if denominator[token]<1.:
            out[0]=np.inf
            return out
        out[1]+=2e-12*c/denominator[token]
    for g in candidates:
        shift=data.shifts[g]
        degree=np.abs(shift).sum()
        r=s-shift
        length=np.abs(r).sum()
        if length>4:
            continue
        rc=np.uint64(code-data.hashes[g])
        if degree==3:
            e=tables.wave_scale[g]
            power=2
        else:
            mode=np.flatnonzero(shift)[0]
            e=1e-12/data.omega[mode]
            power=1
        if length<=2:
            d2=_find_code(3,r,rc,data)
            if d2>=0:
                out[power-1]+=2*e*tables.dipole_scale[d2-data.offsets[3]]
        for token in range(1,len(denominator)):
            if not denominator[token]:
                continue
            mode=(token-1)//2
            step=1 if token%2==0 else -1
            if length==4 and r[mode]*step<=0:
                continue
            dh=data.weights[mode] if step>0 else np.uint64(0)-data.weights[mode]
            r[mode]-=step
            h=_find_code(0,r,np.uint64(rc-dh),data)
            r[mode]+=step
            if h>=0:
                out[power]+=e*tables.linear[token]*(4*tables.cubic_scale[h]/denominator[token]
                                                    +2*tables.wave_scale[h])
    return 2.0002*out


@njit(nogil=True)
def degree_three_templates(shifts,data,tables,candidates,memo):
    coefficients=np.zeros((len(shifts),data.coefficients.shape[1]),np.complex128)
    bounds=np.empty((len(shifts),3))
    for i,s in enumerate(shifts):
        bounds[i]=floor_polynomial(s,data,tables,candidates)
        if not np.all(np.isfinite(bounds[i])):
            continue
        n=np.maximum(-s,0)
        m=np.maximum(s,0)
        value,_=_orders(n.reshape(1,-1),m.reshape(1,-1),data,10**9,memo)
        coefficients[i]=value[0,2]/_ladder(n,m)
    return coefficients,bounds


def template_index(shifts):
    width=2*shifts.shape[1]+1
    lookup=np.full(width**3,-1,np.int32)
    for i,s in enumerate(shifts):
        a,b,c=(2*j+1+int(v>0) for j,v in enumerate(s) for _ in range(abs(v)))
        key=(a*width+b)*width+c
        if lookup[key]>=0:
            raise ValueError('Duplicate degree-three shift')
        lookup[key]=i
    return lookup


@njit(nogil=True,cache=True)
def table_degree_three(initial,final,lookup,coefficients,bounds):
    out=np.zeros((len(initial),coefficients.shape[1]),np.complex128)
    error=np.full(len(initial),np.inf)
    width=2*initial.shape[1]+1
    for i,(n,m) in enumerate(zip(initial,final)):
        code=0
        for j in range(len(n)):
            v=m[j]-n[j]
            token=2*j+1+(v>0)
            for _ in range(abs(v)):
                code=code*width+token
        index=lookup[code]
        if index<0 or not np.isfinite(bounds[index,0]):
            continue
        ladder=_ladder(n,m)
        q=max(n.sum(),m.sum())+8
        c=bounds[index]
        error[i]=ladder*(c[0]+q*c[1]+q*q*c[2])
        out[i]=coefficients[index]*ladder
    return out,error


@njit(nogil=True)
def projected_degree_three(initial,final,masked,unmasked,memo,cache):
    result=np.zeros((len(initial),unmasked.coefficients.shape[1]),np.complex128)
    for i,(n,m) in enumerate(zip(initial,final)):
        s=m-n
        if np.abs(s).sum()!=3:
            raise ValueError('Expected a degree-three pair')
        code=_hash(s,unmasked.weights)
        if code in cache and _same_ints(cache[code][0],s):
            coefficient=cache[code][1]
        else:
            a=np.maximum(-s,0)
            b=np.maximum(s,0)
            terms,_=_orders(a.reshape(1,-1),b.reshape(1,-1),unmasked,10**9,memo)
            coefficient=terms[0,2].copy()/_ladder(a,b)
            cache[code]=(s,coefficient)
        result[i]=coefficient*_ladder(n,m)
        ncode,mcode=_hash(n,masked.weights),_hash(m,masked.weights)
        counter=np.zeros(1,np.int64)
        for d in range(masked.offsets[2],masked.offsets[3]):
            shift=masked.shifts[d].astype(np.int64)
            r=s-shift
            f=m-shift
            if np.all(f>=0) and _internal_code(n,r,ncode,masked):
                wave=_field_value(10,n,r,unmasked,counter,10**9,memo)
                norm=_field_value(13,n,r,unmasked,counter,10**9,memo)
                result[i]-=_bare(d,f,masked)*(wave+.5*norm)
            a=n+shift
            if np.all(a>=0) and _internal_code(m,-r,mcode,masked):
                wave=_field_value(10,m,-r,unmasked,counter,10**9,memo)
                norm=_field_value(13,m,-r,unmasked,counter,10**9,memo)
                result[i]-=_bare(d,n,masked)*(wave+.5*norm).conjugate()
    return result
