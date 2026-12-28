"""Exact compiled contractions with finite matrix coefficients.

Two independent 60-bit monomial codes store up to ten creators and ten
annihilators in at most 63 SAMs. A third code records local support. Larger
degrees/supports use the general Python reference. Accumulation is ordered;
matrix multiplication uses native BLAS and no coefficient is screened.
"""
import numpy as np
from numba import njit,types
from numba.typed import Dict,List

_KEY=types.UniTuple(types.uint64,3)
_VALUE=types.Array(types.complex128,2,'C')


def pack_matrix_coefficients(poly):
    local=getattr(poly,'finite_dimensions',(getattr(poly,'lam_dimension',1),))
    if poly.sam_modes>63 or len(local)>63:return None
    codes=[];matrices=List.empty_list(types.Array(types.complex128,2,'C',readonly=True))
    incidence=[[] for _ in range(2*poly.sam_modes+len(local))]
    maxima=[0,0]
    for key,matrix in poly.coefficients.items():
        a,b=key[:2];support=key[2] if len(key)==3 else (0,)
        maxima=[max(maxima[0],sum(a)),max(maxima[1],sum(b))]
        if max(maxima)>10:return None
        pieces=[]
        for powers in (a,b):
            code=0;shift=0
            for i,n in enumerate(powers):
                for _ in range(n):code|=(i+1)<<shift;shift+=6
            pieces.append(code)
        codes.append((*pieces,sum(1<<i for i in support)))
        term=len(codes)-1
        for i,n in enumerate(a):
            if n:incidence[i].append(term)
        for i,n in enumerate(b):
            if n:incidence[poly.sam_modes+i].append(term)
        for i in support:incidence[2*poly.sam_modes+i].append(term)
        values=np.ascontiguousarray(matrix,dtype=np.complex128)
        if values.flags.writeable:values=values.copy();values.flags.writeable=False
        matrices.append(values)
    pointers=np.r_[0,np.cumsum([len(g) for g in incidence])].astype(np.int64)
    ids=np.asarray([j for g in incidence for j in g],np.int64)
    return np.asarray(codes,np.uint64).reshape(-1,3),matrices,tuple(maxima),tuple(local),pointers,ids


@njit(cache=True,inline='always')
def _merge(a,b):
    result=np.uint64(0);shift=0
    while a or b:
        x=a&np.uint64(63);y=b&np.uint64(63)
        if b==0 or (a and x<=y):
            result|=x<<np.uint64(shift);a>>=np.uint64(6)
        else:result|=y<<np.uint64(shift);b>>=np.uint64(6)
        shift+=6
    return result


@njit(cache=True,inline='always')
def _remove(code,mode,number):
    result=np.uint64(0);shift=0
    while code:
        token=code&np.uint64(63);code>>=np.uint64(6)
        if token==mode and number:number-=1
        else:result|=token<<np.uint64(shift);shift+=6
    return result


@njit(cache=True,inline='always')
def _choose(n,k):
    result=1
    for i in range(k):result=result*(n-i)//(i+1)
    return result


@njit(cache=True)
def _accumulate(a,b,g,d,coefficient,support,out,include_zero,maximum_bytes,retained):
    modes=np.empty(10,np.uint64);bs=np.zeros(10,np.int64);gs=np.zeros(10,np.int64)
    used=0;bc=b;gc=g;combinations=1
    while bc and gc:
        x=bc&np.uint64(63);y=gc&np.uint64(63)
        if x<y:bc>>=np.uint64(6)
        elif y<x:gc>>=np.uint64(6)
        else:
            nb=0;ng=0
            while bc and (bc&np.uint64(63))==x:nb+=1;bc>>=np.uint64(6)
            while gc and (gc&np.uint64(63))==x:ng+=1;gc>>=np.uint64(6)
            modes[used]=x;bs[used]=nb;gs[used]=ng;used+=1
            combinations*=min(nb,ng)+1
    for choice in range(combinations):
        if choice==0 and not include_zero:continue
        aa=a;bb=b;gg=g;position=choice;weight=1
        for k in range(used):
            h=position%(min(bs[k],gs[k])+1);position//=min(bs[k],gs[k])+1
            bb=_remove(bb,modes[k],h);gg=_remove(gg,modes[k],h)
            factor=_choose(bs[k],h)*_choose(gs[k],h)
            for m in range(2,h+1):factor*=m
            weight*=factor
        key=(_merge(aa,gg),_merge(bb,d),support)
        if key not in out:
            retained+=coefficient.size*16
            if retained>maximum_bytes:raise MemoryError('compiled commutator exceeds coefficient storage budget')
            out[key]=weight*coefficient
        else:
            target=out[key]
            for i in range(target.shape[0]):
                for j in range(target.shape[1]):target[i,j]+=weight*coefficient[i,j]
    return retained


@njit(cache=True)
def _embed(matrix,support,union,dimensions,maximum_bytes):
    if support==union:return matrix
    size=1
    for axis in range(len(dimensions)):
        if union&(np.uint64(1)<<np.uint64(axis)):
            if size>maximum_bytes//max(1,16*dimensions[axis]):raise MemoryError('local support product exceeds commutator memory budget')
            size*=dimensions[axis]
    if size*size*16>maximum_bytes:raise MemoryError('local support product exceeds commutator memory budget')
    indices=np.zeros(size,np.int64);spectators=np.zeros(size,np.int64)
    for i in range(size):
        remaining=i;stride=1;spectator_stride=1
        for axis in range(len(dimensions)-1,-1,-1):
            bit=np.uint64(1)<<np.uint64(axis)
            if not union&bit:continue
            level=remaining%dimensions[axis];remaining//=dimensions[axis]
            if support&bit:indices[i]+=level*stride;stride*=dimensions[axis]
            else:spectators[i]+=level*spectator_stride;spectator_stride*=dimensions[axis]
    result=np.zeros((size,size),np.complex128)
    for i in range(size):
        for j in range(size):
            if spectators[i]==spectators[j]:result[i,j]=matrix[indices[i],indices[j]]
    return result


@njit(cache=True,nogil=True)
def _commute(left,lvalues,right,rvalues,dimensions,maximum_bytes,nmodes,pointers,ids):
    out=Dict.empty(key_type=_KEY,value_type=_VALUE);retained=0
    seen=np.full(len(right),-1,np.int64);queue=np.empty(len(right),np.int64)
    # No shared dictionary updates from worker threads: retain a fixed sum order.
    for i in range(len(left)):
        a,b,s=left[i]
        used=0
        for side in range(3):
            code=a if side==0 else (b if side==1 else s)
            axis=0
            while code:
                if side<2:
                    mode=int(code&np.uint64(63))-1;code>>=np.uint64(6)
                    slot=nmodes+mode if side==0 else mode
                else:
                    present=bool(code&np.uint64(1));code>>=np.uint64(1)
                    slot=2*nmodes+axis;axis+=1
                    if not present:continue
                for k in range(pointers[slot],pointers[slot+1]):
                    j=ids[k]
                    if seen[j]!=i:seen[j]=i;queue[used]=j;used+=1
        ordered=np.sort(queue[:used]) if used<len(right) else np.arange(len(right))
        for j in ordered:
            g,d,t=right[j];union=s|t;shared=bool(s&t)
            if not shared:
                # Exact incidence test for at least one boson contraction.
                bc=b;ac=a;overlap=False
                while bc:
                    mode=bc&np.uint64(63);scan=g
                    while scan:
                        if (scan&np.uint64(63))==mode:overlap=True;break
                        scan>>=np.uint64(6)
                    if overlap:break
                    bc>>=np.uint64(6)
                while ac and not overlap:
                    mode=ac&np.uint64(63);scan=d
                    while scan:
                        if (scan&np.uint64(63))==mode:overlap=True;break
                        scan>>=np.uint64(6)
                    ac>>=np.uint64(6)
                if not overlap:continue
            # A coefficient with empty finite support is a scalar identity.
            # Multiplication by it needs no dense embedding or matrix product.
            if s==0:
                forward=lvalues[i][0,0]*rvalues[j]
                backward=forward
            elif t==0:
                forward=rvalues[j][0,0]*lvalues[i]
                backward=forward
            else:
                l=_embed(lvalues[i],s,union,dimensions,maximum_bytes)
                r=_embed(rvalues[j],t,union,dimensions,maximum_bytes)
                forward=l@r;backward=r@l
            retained=_accumulate(a,b,g,d,forward,union,out,shared,maximum_bytes,retained)
            retained=_accumulate(g,d,a,b,-backward,union,out,shared,maximum_bytes,retained)
    return out


@njit(cache=True)
def _unpack(result):
    codes=np.empty((len(result),3),np.uint64);values=List.empty_list(_VALUE);i=0
    for key,value in result.items():
        codes[i,0]=key[0];codes[i,1]=key[1];codes[i,2]=key[2];values.append(value);i+=1
    return codes,values


def matrix_commutator(left,right,*,maximum_bytes=512*1024**2):
    """Return a coefficient dictionary, or None outside the exact code bounds."""
    lp=left._contraction_native;rp=right._contraction_native
    if lp is None or rp is None:return None
    if any(x+y>10 for x,y in zip(lp[2],rp[2])):return None
    if lp[3]!=rp[3]:raise ValueError('finite dimensions differ')
    codes,values=_unpack(_commute(lp[0],lp[1],rp[0],rp[1],np.asarray(lp[3],np.int64),maximum_bytes,left.sam_modes,rp[4],rp[5]))
    factorized=hasattr(left,'finite_dimensions');output={}
    for (a,b,support),matrix in zip(codes,values):
        powers=[]
        for code in (int(a),int(b)):
            counts=[0]*left.sam_modes
            while code:counts[(code&63)-1]+=1;code>>=6
            powers.append(tuple(counts))
        if factorized:
            axes=tuple(i for i in range(len(lp[3])) if int(support)&(1<<i))
            key=(*powers,axes)
        else:key=tuple(powers)
        output[key]=matrix
    return output
