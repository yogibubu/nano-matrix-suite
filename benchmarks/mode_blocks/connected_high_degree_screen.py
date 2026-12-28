"""Screen high-degree moment pairs using the connected effective operator.

The screen is restricted to a shift-only cubic resonance partition. It
keeps degree-five pairs touched by an explicit quartic resonance, and
any pair that can contain a numerically delicate cubic or quartic edge.
The unmasked second-order operator has degree at most three. Return a
separate bound on the small remainder due to the native W2 numerator floor.
"""
from collections import namedtuple

import numpy as np
from numba import njit

from connected_degree_seven import prepare as prepare_seven
from matrix_trinity.native_resonant_property import _find_code, _hash

Tables=namedtuple('Tables','danger quartic unsafe linear groups singles pairs triples tiny_pairs tiny_triples scales tiny_offsets tiny_groups cubic_scale wave_scale dipole_scale')
_FACTOR=np.uint64(0x9e3779b97f4a7c15)


def prepare(data):
    seven=prepare_seven(data)
    nc=int(data.offsets[1])
    deg=np.abs(data.shifts[:nc]).sum(1)
    cubic=seven.cubic
    reverse=seven.saturated.reverse
    high=np.flatnonzero(deg==3)
    bad=(abs(cubic[high]-cubic[reverse[high]].conj())>0)
    noninternal=~seven.fixed_internal[high]
    gaps3=abs(seven.saturated.gaps[high])
    # A small gap with a sufficiently small cubic coefficient is well
    # conditioned in absolute units. Guard both its quotient and the
    # sensitivity of that quotient to harmonic gap rounding.
    weak=(gaps3>100*data.tolerance)&(abs(cubic[high])<=1e-7*gaps3)&(
        abs(cubic[high])<=1e-6*gaps3**2)
    bad|=noninternal & (gaps3<1.) & ~weak
    tiny=high[noninternal & ~bad & (abs(cubic[high])>0) & (abs(cubic[high])<=1e-12)]
    unsafe=data.shifts[high[bad]].copy()
    linear=seven.linear_max
    if not np.array_equal(linear[1::2]>0,linear[2::2]>0):
        raise ValueError('Expected symmetric linear dipole support')
    groups=np.full(len(linear),-1,np.int64)
    for g in np.flatnonzero(deg==1):
        s=data.shifts[g]
        j=np.flatnonzero(s)[0]
        token=2*j+1+int(s[j]>0)
        groups[token]=g
    for token in range(1,len(groups)):
        g=groups[token]
        if g>=0:
            other=groups[((token-1)^1)+1]
            if other<0:
                raise ValueError('Missing reverse rank-one cubic shift')
            a,b=data.terms[g:g+2]
            c,d=data.terms[other:other+2]
            def coefficients(lo,hi,adjoint=False):
                p,q=(data.annih,data.creation) if adjoint else (data.creation,data.annih)
                return {(tuple(data.modes[i]),tuple(p[i]),tuple(q[i])):
                        data.hamiltonian_coefficients[i] for i in range(lo,hi)}
            right={key:v.conjugate() for key,v in coefficients(c,d,True).items()}
            if coefficients(a,b)!=right:
                unsafe=np.vstack((unsafe,data.shifts[g]))
    h4=np.arange(nc,int(data.offsets[2]))
    h4=h4[np.abs(data.shifts[h4]).sum(1)==4]
    hashes=data.hashes[h4]
    negative=np.uint64(0)-hashes
    pos=np.searchsorted(hashes,negative)
    if len(h4):
        reverse4=h4[np.minimum(pos,len(h4)-1)]
        good=(pos<len(h4))&(data.hashes[reverse4]==negative)
        good&=np.all(data.shifts[h4]==-data.shifts[reverse4],axis=1)
        good&=(data.terms[h4+1]-data.terms[h4]==1)
        good&=(data.terms[reverse4+1]-data.terms[reverse4]==1)
        coef=data.hamiltonian_coefficients
        good&=coef[data.terms[h4]]==coef[data.terms[reverse4]].conj()
        quartic=np.sort(hashes[~good])
    else:
        quartic=hashes
    begin=np.repeat(data.mask_states,np.diff(data.mask_offsets),axis=0)
    end=data.mask_targets
    keep=np.abs(end-begin).sum(1)==4
    begin,end=begin[keep],end[keep]
    net=end-begin
    source=begin.astype(np.uint64)@data.weights
    target=end.astype(np.uint64)@data.weights
    keys=[]
    for token in np.flatnonzero(linear):
        j=(token-1)//2
        sign=1 if token%2==0 else -1
        active=(net[:,j]*sign>=0)&(end[:,j]+sign>=0)
        step=data.weights[j] if sign>0 else np.negative(data.weights[j],dtype=np.uint64)
        keys.append(source[active]*_FACTOR ^ (target[active]+step))
    danger=np.unique(np.concatenate(keys)) if keys else np.empty(0,np.uint64)
    width=len(linear)
    singles=np.zeros(width,bool)
    pairs=np.zeros((width,width),bool)
    triples=np.zeros((width,width,width),bool)
    for shift in unsafe:
        tokens=[2*j+1+int(s>0) for j,s in enumerate(shift) for _ in range(abs(s))]
        if len(tokens)==1:
            singles[tokens[0]]=True
        else:
            a,b,c=tokens
            triples[a,b,c]=True
            pairs[a,b]=pairs[a,c]=pairs[b,c]=True
    tiny_pairs=np.zeros((width,width))
    tiny_triples=np.zeros((width,width,width))
    by_pair=[[] for _ in range(width*width)]
    for g in tiny:
        a,b,c=(2*j+1+int(s>0) for j,s in enumerate(data.shifts[g]) for _ in range(abs(s)))
        w=abs(cubic[g]/seven.saturated.gaps[g])
        tiny_triples[a,b,c]=w
        for x,y in {(a,b),(a,c),(b,c)}:
            tiny_pairs[x,y]+=w
            by_pair[x*width+y].append(g)
    offsets=np.r_[0,np.cumsum([len(gs) for gs in by_pair])].astype(np.int64)
    tiny_groups=np.array([g for gs in by_pair for g in gs],np.int64)
    cubic_scale=np.array([abs(data.hamiltonian_coefficients[data.terms[g]:data.terms[g+1]]).sum()
                          for g in range(nc)])
    gaps=abs(data.shifts[:nc].astype(float)@data.omega)
    external=~seven.fixed_internal
    finite=external & (gaps>data.tolerance)
    if np.any(external & ~finite & (cubic_scale>0)):
        raise ValueError('An external cubic pole requires native evaluation')
    wave_scale=np.zeros(nc)
    wave_scale[finite]=cubic_scale[finite]/gaps[finite]
    dipole_scale=np.zeros(int(data.offsets[4]-data.offsets[3]))
    for g in range(data.offsets[3],data.offsets[4]):
        start,stop=data.terms[g:g+2]-data.property_term_start
        dipole_scale[g-data.offsets[3]]=np.max(abs(data.coefficients[start:stop]).sum(0),initial=0.)
    scales=np.array([cubic_scale.max(initial=0.),wave_scale.max(initial=0.),
                     dipole_scale.max(initial=0.)])
    return Tables(danger,quartic,unsafe,linear,groups,singles,pairs,triples,
                  tiny_pairs,tiny_triples,scales,offsets,tiny_groups,cubic_scale,wave_scale,dipole_scale)


@njit(cache=True,inline='always')
def _contains(sorted_keys,key):
    k=np.searchsorted(sorted_keys,key)
    return k<len(sorted_keys) and sorted_keys[k]==key


@njit(cache=True,inline='always')
def _cubic_screen(s,degree,tables):
    tokens=np.empty(degree,np.int64)
    k=0
    for j,v in enumerate(s):
        for _ in range(abs(v)):
            tokens[k]=2*j+1+(v>0)
            k+=1
    tiny=0.
    for i in range(degree):
        a=tokens[i]
        if degree==5 and tables.singles[a]:
            return True,0.
        for j in range(i+1,degree):
            b=tokens[j]
            if degree==5:
                if tables.pairs[a,b]:
                    return True,0.
                tiny+=tables.tiny_pairs[a,b]
                continue
            for k in range(j+1,degree):
                if tables.triples[a,b,tokens[k]]:
                    return True,0.
                tiny+=tables.tiny_triples[a,b,tokens[k]]
    return False,tiny


@njit(cache=True)
def _rank_one_floor_bound(s,code,total,data,tables):
    bound=0.
    for mode,value in enumerate(s):
        if not value:
            continue
        step=1 if value>0 else -1
        g=tables.groups[2*mode+1+(step>0)]
        if g<0:
            continue
        if data.omega[mode]<=data.tolerance:
            return np.inf
        # The rank-one error and its two remaining factors are monotone.
        # The native cutoff divided by the cubic gap bounds the error even
        # after its one ladder factor has been removed.
        error=1e-12/data.omega[mode]
        r=s-data.shifts[g]
        rc=np.uint64(code-data.hashes[g])
        for j,v in enumerate(r):
            if not v:
                continue
            sign=1 if v>0 else -1
            dipole=tables.linear[2*j+1+(sign>0)]
            if not dipole:
                continue
            step_code=data.weights[j] if sign>0 else np.uint64(0)-data.weights[j]
            r[j]-=sign
            h=_find_code(0,r,np.uint64(rc-step_code),data)
            r[j]+=sign
            if h>=0:
                gap=abs(total+sign*data.omega[j])
                bound+=error*dipole*(4*tables.cubic_scale[h]/gap+2*tables.wave_scale[h])
    return 1.0001*bound


@njit(cache=True)
def _compatible_floor_bound(s,code,total,data,tables,extra):
    """Replace the global coefficient envelope by compatible primitive joins."""
    tokens=np.empty(5,np.int64)
    k=0
    for j,v in enumerate(s):
        for _ in range(abs(v)):
            tokens[k]=2*j+1+(v>0)
            k+=1
    width=len(tables.linear)
    bound=0.
    for i in range(4):
        for j in range(i+1,5):
            slot=tokens[i]*width+tokens[j]
            for q in range(tables.tiny_offsets[slot],tables.tiny_offsets[slot+1]):
                g=tables.tiny_groups[q]
                error=tables.wave_scale[g]
                r=s-data.shifts[g]
                rc=np.uint64(code-data.hashes[g])
                d=np.abs(r).sum()
                if d>4:
                    continue
                if d==2:
                    group=_find_code(3,r,rc,data)
                    if group>=0:
                        bound+=2*error*tables.dipole_scale[group-data.offsets[3]]
                for token in range(1,width):
                    dipole=tables.linear[token]
                    if not dipole:
                        continue
                    mode=(token-1)//2
                    step=1 if token%2==0 else -1
                    if d==4 and r[mode]*step<=0:
                        continue
                    shift_code=data.weights[mode] if step>0 else np.uint64(0)-data.weights[mode]
                    r[mode]-=step
                    h=_find_code(0,r,np.uint64(rc-shift_code),data)
                    r[mode]+=step
                    if h<0:
                        continue
                    gap=abs(total+step*data.omega[mode])
                    bound+=extra*error*dipole*(4*tables.cubic_scale[h]/gap
                                               +2*tables.wave_scale[h])
    return 1.0001*bound


@njit(nogil=True,cache=True)
def floor_bounds(initial,final,degrees,data,tables,limit=5e-13):
    bounds=np.full(len(initial),np.inf)
    for i,(n,m) in enumerate(zip(initial,final)):
        degree=degrees[i]
        if degree!=4 and degree!=5 and degree!=7:
            continue
        s=m-n
        if degree==5:
            a,b=_hash(n,data.weights),_hash(m,data.weights)
            if _contains(tables.danger,a*_FACTOR ^ b) or _contains(tables.danger,b*_FACTOR ^ a):
                continue
        unsafe,tiny=_cubic_screen(s,degree,tables)
        if unsafe:
            continue
        ladder=1.
        if tiny or degree==5:
            for j in range(len(s)):
                for q in range(min(n[j],m[j])+1,max(n[j],m[j])+1):
                    ladder*=np.sqrt(q)
        if degree==4:
            bounds[i]=2.0001*tiny*ladder*np.sum(tables.linear)
            continue
        total=-np.dot(data.omega,s.astype(np.float64))
        code=_hash(s,data.weights)
        bound=0.
        dipole=0.
        dipole_over_gap=0.
        bad=False
        for token in range(1,len(tables.linear)):
            c=tables.linear[token]
            if not c:
                continue
            mode=(token-1)//2
            step=1 if token%2==0 else -1
            if degree==7 and s[mode]*step<=0:
                continue
            gap=abs(total+step*data.omega[mode])
            if gap<1.:
                bad=True
                break
            if degree==5 and s[mode]*step>0:
                step_code=data.weights[mode] if step>0 else np.uint64(0)-data.weights[mode]
                if _contains(tables.quartic,np.uint64(code-step_code)):
                    bad=True
                    break
            bound+=2.0001e-12*c*np.sqrt(max(n[mode],m[mode])+1)/gap
            dipole+=c
            dipole_over_gap+=c/gap
        if not bad:
            # A degree-five cubic/cubic/linear product has at most one
            # additional pair of ladder operations beyond the net monomial.
            # The occupation factor bounds every placement of that pair.
            extra=max(n.sum(),m.sum())+8 if degree==5 else 1
            h,w,d2=tables.scales
            wave=1.0001*tiny*(extra*(4*h*dipole_over_gap+2*w*dipole)
                              +(2*d2 if degree==5 else 0.))
            if degree==5 and tiny and bound+ladder*wave>limit:
                wave=min(wave,_compatible_floor_bound(s,code,total,data,tables,extra))
            if degree==5:
                wave+=_rank_one_floor_bound(s,code,total,data,tables)
            bound+=ladder*wave
            bounds[i]=bound
    return bounds
