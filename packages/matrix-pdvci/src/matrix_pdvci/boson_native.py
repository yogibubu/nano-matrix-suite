"""Exact coefficient contractions and selected projection for low-degree bosons.

No numerical screening. Compact monomial codes are used only within bounds
that fit exactly in signed 64 bits. Larger degrees/dimensions use Python.
"""
from math import sqrt
from dataclasses import dataclass
import numpy as np
from numba import njit, types
from numba.typed import Dict

MASK = 63
SHIFT = 24
LOW = (1 << SHIFT) - 1
_GROUP_KEY_TYPE = types.UniTuple(types.uint64, 2)


@njit(cache=True, inline='always')
def _remove(code, mode, number):
    result = 0
    position = 0
    while code:
        token = code & MASK
        code >>= 6
        if token == mode and number:
            number -= 1
        else:
            result |= token << position
            position += 6
    return result


@njit(cache=True, inline='always')
def _merge(a, b):
    result = 0
    position = 0
    while a or b:
        ta = a & MASK
        tb = b & MASK
        if b == 0 or (a and ta <= tb):
            result |= ta << position
            a >>= 6
        else:
            result |= tb << position
            b >>= 6
        position += 6
    return result


@njit(cache=True, inline='always')
def _choose(n, k):
    result = 1
    for i in range(k):
        result = result * (n-i) // (i+1)
    return result


@njit(cache=True, inline='always')
def _weight(b, g, h):
    result = _choose(b, h) * _choose(g, h)
    for i in range(2, h+1):
        result *= i
    return result


@njit(cache=True, inline='always')
def _orientation(alpha, beta, gamma, delta, coefficient, out):
    # Total degree <= six: at most three contracted modes. Scalars avoid
    # allocating three temporary arrays for every contributing term pair.
    m0=0; m1=0; m2=0; b0=0; b1=0; b2=0; g0=0; g1=0; g2=0
    used=0; b=beta; g=gamma
    while b and g:
        mb=b & MASK; mg=g & MASK
        if mb < mg: b >>= 6
        elif mg < mb: g >>= 6
        else:
            bc=0; gc=0
            while b and (b & MASK)==mb: bc+=1; b >>= 6
            while g and (g & MASK)==mg: gc+=1; g >>= 6
            if used==0: m0=mb; b0=bc; g0=gc
            elif used==1: m1=mb; b1=bc; g1=gc
            else: m2=mb; b2=bc; g2=gc
            used+=1
    if not used: return
    for h0 in range(min(b0,g0)+1):
        for h1 in range(min(b1,g1)+1):
            for h2 in range(min(b2,g2)+1):
                if h0+h1+h2==0: continue
                gr=_remove(gamma,m0,h0); br=_remove(beta,m0,h0)
                factor=_weight(b0,g0,h0)
                if used>1:
                    gr=_remove(gr,m1,h1); br=_remove(br,m1,h1)
                    factor*=_weight(b1,g1,h1)
                if used>2:
                    gr=_remove(gr,m2,h2); br=_remove(br,m2,h2)
                    factor*=_weight(b2,g2,h2)
                key=_merge(alpha,gr) | (_merge(br,delta) << SHIFT)
                out[key]=out.get(key,coefficient*0)+coefficient*factor


@njit(cache=True,nogil=True)
def _accumulate_commutator(left, lc, right, rc, creator_ptr,creator_ids,annihilator_ptr,annihilator_ids,nmodes,paired,out):
    seen = np.full(len(right), -1, np.int64)
    for i in range(len(left)):
        alpha = left[i] & LOW
        beta = left[i] >> SHIFT
        support = alpha | 0  # visit the actual creator/annihilator sequences
        for side in range(2):
            support = alpha if side == 0 else beta
            ptr=annihilator_ptr if side==0 else creator_ptr
            ids=annihilator_ids if side==0 else creator_ids
            while support:
                mode = (support & MASK) - 1
                support >>= 6
                for p in range(ptr[mode], ptr[mode+1]):
                    j = ids[p]
                    if seen[j] == i:
                        continue
                    seen[j] = i
                    if paired and j<=i:continue
                    gamma = right[j] & LOW
                    delta = right[j] >> SHIFT
                    coefficient = lc[i] * rc[j]
                    if paired:coefficient-=lc[j]*rc[i]
                    if coefficient==0:continue
                    _orientation(alpha, beta, gamma, delta, coefficient, out)
                    _orientation(gamma, delta, alpha, beta, -coefficient, out)
    return out


@njit(cache=True,nogil=True)
def _commute_real(left,lc,right,rc,cptr,cids,aptr,aids,nmodes,paired):
    out=Dict.empty(types.int64,types.float64)
    return _accumulate_commutator(left,lc,right,rc,cptr,cids,aptr,aids,nmodes,paired,out)


@njit(cache=True,nogil=True)
def _commute_complex(left,lc,right,rc,cptr,cids,aptr,aids,nmodes,paired):
    out=Dict.empty(types.int64,types.complex128)
    return _accumulate_commutator(left,lc,right,rc,cptr,cids,aptr,aids,nmodes,paired,out)


def _commute(left,lc,right,rc,cptr,cids,aptr,aids,nmodes,paired=False):
    # Preserve complex operators; real scalar force fields need neither
    # complex dictionary entries nor complex arithmetic in the contractions.
    function=_commute_complex if np.iscomplexobj(lc) or np.iscomplexobj(rc) else _commute_real
    return function(left,lc,right,rc,cptr,cids,aptr,aids,nmodes,paired)


def prepare_compact_polynomial(poly):
    """Cache immutable contraction inputs once per coefficient operator."""
    if hasattr(poly.coefficients,'codes'):
        codes=poly.coefficients.codes;values=poly.coefficients.raw_values
        return codes,values,*_compact_support_indices(codes,poly.nmodes)
    packed=poly.__dict__.get('_grouped_native')
    if packed is not None and poly.nmodes<=63 and packed[-1]<=4:
        # A validated archive or previous action already owns the sparse
        # monomial supports. Avoid rebuilding terms x 2 x nmodes exponents.
        _,_,modes,aa,bb,values,_=packed
        codes=_pack_grouped_monomials(modes,aa,bb)
        return codes,values,*_compact_support_indices(codes,poly.nmodes)
    if not poly.coefficients:
        codes=np.empty(0,np.int64)
    else:
        # Compact contractions are called only for validated total degree <=4.
        # uint8 is exact within this bound and bounds the temporary workspace.
        exponents=np.asarray(tuple(poly.coefficients),dtype=np.uint8)
        codes=_pack_compact_exponents(exponents)
    return (codes,np.fromiter(poly.coefficients.values(),np.complex128),
            *_compact_support_indices(codes,poly.nmodes))


@njit(cache=True,nogil=True)
def _pack_grouped_monomials(modes,aa,bb):
    codes=np.zeros(len(modes),np.int64)
    for j in range(len(modes)):
        for side in range(2):
            position=side*SHIFT
            for slot in range(modes.shape[1]):
                mode=modes[j,slot]
                if mode<0:break
                count=aa[j,slot] if side==0 else bb[j,slot]
                for _ in range(count):
                    codes[j] |= np.int64(mode+1) << position
                    position+=6
    return codes


@njit(cache=True,nogil=True)
def _pack_compact_exponents(exponents):
    codes=np.empty(len(exponents),np.int64)
    for j in range(len(exponents)):
        code=np.int64(0)
        for side in range(2):
            position=side*SHIFT
            for mode in range(exponents.shape[2]):
                for _ in range(exponents[j,side,mode]):
                    code |= np.int64(mode+1) << position
                    position+=6
        codes[j]=code
    return codes


@njit(cache=True,nogil=True)
def _export_compact_result(result):
    codes=np.empty(len(result),np.int64);values=np.empty(len(result),np.complex128)
    size=0
    for code,value in result.items():
        if value!=0:
            codes[size]=code;values[size]=value;size+=1
    return codes[:size],values[:size]


@njit(cache=True, nogil=True)
def _compact_support_indices(codes, nmodes):
    # Decode only occupied tokens, rather than scanning every mode per term.
    counts = np.zeros((3, nmodes), np.int64)
    for code in codes:
        masks = np.zeros(3, np.uint64)
        for kind in range(2):
            part = (code & LOW) if kind == 0 else (code >> SHIFT)
            while part:
                bit = np.uint64(1) << np.uint64((part & MASK)-1)
                masks[kind] |= bit
                masks[2] |= bit
                part >>= 6
        for kind in range(3):
            for mode in range(nmodes):
                if masks[kind] & (np.uint64(1) << np.uint64(mode)):
                    counts[kind, mode] += 1
    pointers = np.zeros((3, nmodes+1), np.int64)
    for kind in range(3):
        for mode in range(nmodes):
            pointers[kind, mode+1] = pointers[kind, mode]+counts[kind, mode]
    ci = np.empty(pointers[0, -1], np.int64)
    ai = np.empty(pointers[1, -1], np.int64)
    ui = np.empty(pointers[2, -1], np.int64)
    cursors = pointers[:, :-1].copy()
    for j in range(len(codes)):
        masks = np.zeros(3, np.uint64)
        for kind in range(2):
            part = (codes[j] & LOW) if kind == 0 else (codes[j] >> SHIFT)
            while part:
                bit = np.uint64(1) << np.uint64((part & MASK)-1)
                masks[kind] |= bit
                masks[2] |= bit
                part >>= 6
        for mode in range(nmodes):
            bit = np.uint64(1) << np.uint64(mode)
            if masks[0] & bit:
                ci[cursors[0, mode]] = j; cursors[0, mode] += 1
            if masks[1] & bit:
                ai[cursors[1, mode]] = j; cursors[1, mode] += 1
            if masks[2] & bit:
                ui[cursors[2, mode]] = j; cursors[2, mode] += 1
    return pointers[0], ci, pointers[1], ai, pointers[2], ui


def compact_commutator(left, right,*,directed=True):
    """Return normal-ordered coefficients; caller checks degree/mode limits."""
    a, ac, *_ = left._compact_native
    b, bc, cptr, cids, aptr, aids, ptr, ids = right._compact_native
    if not directed:
        cptr, cids, aptr, aids = ptr, ids, ptr, ids
    paired=len(a)==len(b) and np.array_equal(a,b)
    if not np.any(ac.imag) and not np.any(bc.imag):ac=ac.real;bc=bc.real
    result = _commute(a, ac, b, bc,cptr,cids,aptr,aids,left.nmodes,paired)
    out = {}
    codes,values=_export_compact_result(result)
    for code, value in zip(codes,values):
        vectors = []
        for part in (int(code) & LOW, int(code) >> SHIFT):
            vec = [0] * left.nmodes
            while part:
                vec[(part & MASK)-1] += 1
                part >>= 6
            vectors.append(tuple(vec))
        out[tuple(vectors)] = value
    return out


def normal_product_operator(polynomial, dimensions, frequencies):
    """Exact normal-ordered modal elements, including anti-Hermitian operators."""
    from .basis import ContractedModeBasis
    from .operators import ProductOperator, ProductTerm
    integrals = [{'identity': np.eye(d)} for d in dimensions]
    terms = []
    for (alpha, beta), coefficient in polynomial.coefficients.items():
        factors = []
        for mode, (a, b) in enumerate(zip(alpha, beta)):
            if not (a or b):
                continue
            name = f'create{a}_annihilate{b}'
            if name not in integrals[mode]:
                d = dimensions[mode]
                matrix = np.zeros((d, d))
                for n in range(b, d):
                    m = n-b+a
                    if m >= d:
                        continue
                    value = 1.0
                    for k in range(b):
                        value *= sqrt(n-k)
                    for k in range(a):
                        value *= sqrt(n-b+k+1)
                    matrix[m, n] = value
                integrals[mode][name] = matrix
            factors.append((mode, name))
        terms.append(ProductTerm(coefficient, tuple(factors)))
    modes = tuple(ContractedModeBasis(f'q{i}', 'normal-ordered-harmonic',
                  frequencies[i]*(np.arange(d)+0.5), d, d, d, integrals[i])
                  for i, d in enumerate(dimensions))
    return ProductOperator(modes, tuple(terms))


def project_normal_operator(operator, states, *, workers=None):
    from .runtime import worker_count
    workers=worker_count(workers)
    # The ordinary public ProductOperator wrapper requires Hermiticity;
    # its underlying exact assembler also accepts anti-Hermitian generators.
    from .connections import compiled_connections
    return compiled_connections(operator, states, workers=workers).tocsr()


@njit(cache=True)
def _coordinate_accumulate(coefficients,modes,words,counts,aa,bb,values):
    out=Dict.empty(key_type=types.int64,value_type=types.complex128)
    for term in range(len(coefficients)):
        combinations=1;factors=0
        for slot in range(modes.shape[1]):
            if modes[term,slot]<0:break
            combinations*=counts[words[term,slot]];factors+=1
        for combination in range(combinations):
            position=combination;alpha=0;beta=0;value=coefficients[term]
            for slot in range(factors):
                mode=modes[term,slot];word=words[term,slot]
                choice=position%counts[word];position//=counts[word]
                value*=values[word,choice]
                for k in range(aa[word,choice]):alpha=_merge(alpha,mode+1)
                for k in range(bb[word,choice]):beta=_merge(beta,mode+1)
            key=alpha|(beta<<SHIFT)
            out[key]=out.get(key,0j)+value
    return out


def compact_coordinate_terms(nmodes,terms):
    """Exact normal ordering for ordered coordinate words of total degree <=4.

    Returns None outside these bounds so the general ordered-word algebra
    retains its full input domain. No coefficients are discarded.
    """
    if nmodes>63:return None
    from .algebraic import coordinate_polynomial
    prepared=[];word_ids={};expansions=[]
    for coefficient,raw in terms:
        factors=tuple(raw)
        if len(set(i for i,w in factors))!=len(factors):
            # Different modes commute; preserve the complete token order
            # within each mode before using the existing one-mode expansion.
            grouped={}
            for i,word in factors:grouped.setdefault(i,[]).append(word)
            factors=tuple((i,'_'.join(words))for i,words in grouped.items())
        if any(not isinstance(i,int) or not 0<=i<nmodes for i,w in factors):return None
        if sum(len(w.split('_')) for i,w in factors)>4:return None
        packed=[]
        for i,word in factors:
            if word not in word_ids:
                word_ids[word]=len(expansions)
                expansions.append(list(coordinate_polynomial(1,0,word).coefficients.items()))
            packed.append((i,word_ids[word]))
        prepared.append((coefficient,packed))
    modes=np.full((len(prepared),4),-1,np.int64);words=modes.copy()
    coefficients=np.empty(len(prepared),np.complex128)
    for t,(coefficient,factors) in enumerate(prepared):
        coefficients[t]=coefficient
        for j,(i,w) in enumerate(factors):modes[t,j]=i;words[t,j]=w
    width=max([len(e) for e in expansions]+[1])
    counts=np.array([len(e) for e in expansions],np.int64)
    aa=np.zeros((len(expansions),width),np.int64);bb=aa.copy()
    values=np.zeros((len(expansions),width),np.complex128)
    for i,expansion in enumerate(expansions):
        for j,((a,b),v) in enumerate(expansion):aa[i,j]=a[0];bb[i,j]=b[0];values[i,j]=v
    accumulated=_coordinate_accumulate(coefficients,modes,words,counts,aa,bb,values)
    out={}
    for code,value in accumulated.items():
        if value==0:continue
        vectors=[]
        for part in (int(code)&LOW,int(code)>>SHIFT):
            vec=[0]*nmodes
            while part:
                vec[(part&MASK)-1]+=1;part>>=6
            vectors.append(tuple(vec))
        out[tuple(vectors)]=value
    return out


def grouped_polynomial(polynomial):
    """Group exact monomials by required occupied modes and quantum change."""
    groups={}
    maximum_degree=polynomial._maximum_degree
    if maximum_degree>12 or polynomial.nmodes>63:return None
    if maximum_degree<=4:
        codes,values,*_=polynomial._compact_native
        return _group_compact_polynomial(codes,values,maximum_degree)
    for (alpha,beta),value in polynomial.coefficients.items():
        support=sum(1<<i for i,b in enumerate(beta) if b)
        groups.setdefault((support,sum(alpha)-sum(beta)),[]).append((alpha,beta,value))
    lookup=Dict.empty(key_type=types.UniTuple(types.uint64,2),value_type=types.int64)
    ptr=[0];terms=[]
    for key,items in groups.items():
        lookup[(np.uint64(key[0]),np.uint64(key[1]+maximum_degree))]=len(ptr)-1
        terms.extend(items);ptr.append(len(terms))
    width=max((sum(bool(a or b) for a,b in zip(alpha,beta)) for alpha,beta,v in terms),default=1)
    modes=np.full((len(terms),width),-1,np.int64)
    aa=np.zeros_like(modes);bb=np.zeros_like(modes)
    coefficients=np.empty(len(terms),np.complex128)
    for j,(a,b,v) in enumerate(terms):
        coefficients[j]=v;slot=0
        for i,(x,y) in enumerate(zip(a,b)):
            if x or y:modes[j,slot]=i;aa[j,slot]=x;bb[j,slot]=y;slot+=1
    return lookup,np.asarray(ptr,np.int64),modes,aa,bb,coefficients,maximum_degree


@njit(cache=True,nogil=True)
def _group_compact_polynomial(codes,values,degree):
    groups=Dict.empty(key_type=_GROUP_KEY_TYPE,value_type=types.int64)
    width=max(1,degree)
    modes=np.full((len(codes),width),-1,np.int64)
    aa=np.zeros_like(modes);bb=np.zeros_like(modes)
    ids=np.empty(len(codes),np.int64);counts=np.zeros(len(codes),np.int64)
    for j in range(len(codes)):
        alpha=codes[j] & LOW; beta=codes[j] >> SHIFT
        support=np.uint64(0);change=0;slot=0
        while alpha or beta:
            ma=alpha & MASK; mb=beta & MASK
            mode=ma if alpha and (not beta or ma<=mb) else mb
            a=0;b=0
            while alpha and (alpha & MASK)==mode: a+=1;alpha >>= 6
            while beta and (beta & MASK)==mode: b+=1;beta >>= 6
            modes[j,slot]=mode-1;aa[j,slot]=a;bb[j,slot]=b;slot+=1
            change+=a-b
            if b:support |= np.uint64(1) << np.uint64(mode-1)
        key=(support,np.uint64(change+degree))
        if key not in groups:groups[key]=len(groups)
        group=groups[key];ids[j]=group;counts[group]+=1
    ptr=np.zeros(len(groups)+1,np.int64)
    for group in range(len(groups)):ptr[group+1]=ptr[group]+counts[group]
    cursor=ptr[:-1].copy();order=np.empty(len(codes),np.int64)
    for j in range(len(codes)):
        group=ids[j];order[cursor[group]]=j;cursor[group]+=1
    return groups,ptr,modes[order],aa[order],bb[order],values[order],degree


@njit(cache=True, nogil=True)
def adjoint_grouped_polynomial(lookup, ptr, modes, aa, bb, coefficients, maximum_degree):
    """Transpose packed monomials exactly, without expanding dense supports."""
    groups = Dict.empty(key_type=_GROUP_KEY_TYPE, value_type=types.int64)
    ids = np.empty(len(coefficients), np.int64)
    counts = np.zeros(len(coefficients), np.int64)
    for j in range(len(coefficients)):
        support = np.uint64(0)
        change = 0
        for slot in range(modes.shape[1]):
            mode = modes[j, slot]
            if mode < 0: break
            if aa[j, slot]: support |= np.uint64(1) << np.uint64(mode)
            change += bb[j, slot]-aa[j, slot]
        key = (support, np.uint64(change+maximum_degree))
        if key not in groups: groups[key] = len(groups)
        group = groups[key]
        ids[j] = group
        counts[group] += 1
    pointers = np.zeros(len(groups)+1, np.int64)
    for group in range(len(groups)):
        pointers[group+1] = pointers[group]+counts[group]
    cursor = pointers[:-1].copy()
    order = np.empty(len(coefficients), np.int64)
    for j in range(len(coefficients)):
        group = ids[j]
        order[cursor[group]] = j
        cursor[group] += 1
    return (groups, pointers, modes[order], bb[order], aa[order],
            coefficients[order].conjugate(), maximum_degree)


@njit(cache=True,nogil=True)
def _normal_rectangular(rows,cols,codes,indices,strides,lookup,ptr,modes,aa,bb,coefficients,maximum_degree,lower,upper):
    ii=[];jj=[];vv=[]
    for j in range(len(cols)):
        mask=np.uint64(0);total=0;origin=np.uint64(0)
        for axis in range(cols.shape[1]):
            n=cols[j,axis];total+=n;origin+=np.uint64(n)*strides[axis]
            if n:mask|=np.uint64(1)<<np.uint64(axis)
        subset=mask
        while True:
            for change in range(max(-maximum_degree,lower-total),min(maximum_degree,upper-total)+1):
                key=(subset,np.uint64(change+maximum_degree))
                if key not in lookup:continue
                group=lookup[key]
                for t in range(ptr[group],ptr[group+1]):
                    value=coefficients[t];code=origin
                    for slot in range(modes.shape[1]):
                        axis=modes[t,slot]
                        if axis<0:break
                        n=cols[j,axis];a=aa[t,slot];b=bb[t,slot]
                        if n<b:value=0;break
                        for k in range(b):value*=sqrt(n-k)
                        for k in range(a):value*=sqrt(n-b+k+1)
                        code+=np.uint64(n-b+a)*strides[axis]-np.uint64(n)*strides[axis]
                    if value==0:continue
                    found=np.searchsorted(codes,code)
                    while found<len(codes) and codes[found]==code:
                        i=indices[found];matches=True
                        for axis in range(cols.shape[1]):
                            expected=cols[j,axis]
                            for slot in range(modes.shape[1]):
                                if modes[t,slot]==axis:expected+=aa[t,slot]-bb[t,slot]
                            if rows[i,axis]!=expected:matches=False;break
                        if matches:ii.append(i);jj.append(j);vv.append(value);break
                        found+=1
            if subset==0:break
            subset=(subset-np.uint64(1))&mask
    return np.asarray(ii,np.int64),np.asarray(jj,np.int64),np.asarray(vv,np.complex128)


@dataclass(frozen=True)
class NormalRowIndex:
    states: tuple
    rows: object
    codes: object
    order: object
    strides: object
    lower: int
    upper: int


def prepare_normal_rows(rows,nmodes):
    states=tuple(rows)
    array=np.ascontiguousarray(states,dtype=np.int64)
    if array.ndim!=2 or array.shape[1]!=nmodes or not len(array):
        raise ValueError('nonempty rows with the declared mode dimension are required')
    strides=np.asarray([pow(1315423911,i,1<<64) for i in range(nmodes)],np.uint64)
    fingerprints=array.astype(np.uint64)@strides
    order=np.argsort(fingerprints);codes=fingerprints[order]
    totals=array.sum(axis=1)
    return NormalRowIndex(states,array,codes,order,strides,int(totals.min()),int(totals.max()))


def rectangular_normal_matrix(polynomial,rows,cols,*,workers=None,row_index=None):
    from .runtime import worker_count
    workers=worker_count(workers)
    from scipy import sparse
    if not rows or not cols:return sparse.csr_matrix((len(rows),len(cols)),dtype=complex)
    packed=polynomial._grouped_native
    if packed is None:return None
    if row_index is None:row_index=prepare_normal_rows(rows,polynomial.nmodes)
    elif rows is not row_index.states and tuple(rows)!=row_index.states:
        raise ValueError('prepared row index belongs to different states')
    if row_index.rows.shape[1]!=polynomial.nmodes:raise ValueError('prepared row dimension differs')
    rows=row_index.rows;codes=row_index.codes;order=row_index.order;strides=row_index.strides
    lower,upper=row_index.lower,row_index.upper
    cols=np.ascontiguousarray(cols,dtype=np.int64)
    _normal_rectangular(rows,cols[:0],codes,order,strides,*packed,lower,upper)
    def batch(start):
        stop=min(start+256,len(cols))
        i,j,v=_normal_rectangular(rows,cols[start:stop],codes,order,strides,*packed,lower,upper)
        # Preserve exact real arithmetic when possible. A complex sparse
        # Hamiltonian sends eigsh through the more costly Arnoldi path.
        # Imaginary entries, including magnetic properties, are retained.
        if not np.any(v.imag):v=v.real.copy()
        # Each batch has at most 256 columns and can have millions of rows.
        # CSR would allocate one row pointer per row *for every batch*;
        # concatenation then duplicates that enormous, mostly empty array.
        # CSC uses only one pointer per column throughout assembly.
        return sparse.coo_matrix((v,(i,j)),shape=(len(rows),stop-start)).tocsc()
    starts=range(0,len(cols),256)
    if workers>1 and len(cols)>256:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:blocks=list(pool.map(batch,starts))
    else:blocks=[batch(start) for start in starts]
    return sparse.hstack(blocks,format='csc').tocsr()


@njit(cache=True,nogil=True)
def _normal_column(state,lookup,ptr,modes,aa,bb,coefficients,maximum_degree):
    out=np.empty((len(coefficients),len(state)),np.int64)
    values=np.empty(len(coefficients),np.complex128);used=0
    mask=np.uint64(0)
    for i,n in enumerate(state):
        if n:mask|=np.uint64(1)<<np.uint64(i)
    subset=mask
    while True:
        for change in range(-maximum_degree,maximum_degree+1):
            key=(subset,np.uint64(change+maximum_degree))
            if key not in lookup:continue
            group=lookup[key]
            for t in range(ptr[group],ptr[group+1]):
                value=coefficients[t]
                for slot in range(modes.shape[1]):
                    axis=modes[t,slot]
                    if axis<0:break
                    n=state[axis];a=aa[t,slot];b=bb[t,slot]
                    if n<b:value=0;break
                    for k in range(b):value*=sqrt(n-k)
                    for k in range(a):value*=sqrt(n-b+k+1)
                if value==0:continue
                out[used,:]=state
                for slot in range(modes.shape[1]):
                    axis=modes[t,slot]
                    if axis<0:break
                    out[used,axis]+=aa[t,slot]-bb[t,slot]
                values[used]=value;used+=1
        if subset==0:break
        subset=(subset-np.uint64(1))&mask
    return out[:used],values[:used]


def grouped_column(polynomial,state):
    packed=polynomial._grouped_native
    if packed is None:return None
    states,values=_normal_column(np.asarray(state,np.int64),*packed)
    out={}
    for row,value in zip(states,values):
        key=tuple(map(int,row));out[key]=out.get(key,0j)+complex(value)
    return {n:v for n,v in out.items() if v!=0}


def grouped_matrix_polynomial(polynomial):
    """One SAM index for all finite-block coefficients; exact nonzero entries."""
    from .algebraic import BosonPolynomial
    items=list(polynomial.coefficients.items())
    scalar=BosonPolynomial(polynomial.sam_modes,{key:complex(i+1) for i,(key,value) in enumerate(items)})
    packed=grouped_polynomial(scalar)
    if packed is None:return None
    lookup,ptr,modes,aa,bb,ids,degree=packed
    dimension=polynomial.lam_dimension
    pointers=np.empty(len(ids)*dimension+1,np.int64);pointers[0]=0
    row_blocks=[];value_blocks=[];offset=0
    for index,term in enumerate(ids.real.astype(int)-1):
        matrix=items[term][1]
        # Scan one matrix at a time in column order. This preserves exactly
        # the previous entry order without making Python scalar lists for
        # every entry of every finite column.
        columns,rows=np.nonzero(matrix.T)
        counts=np.bincount(columns,minlength=dimension)
        pointers[index*dimension+1:(index+1)*dimension+1]=offset+np.cumsum(counts)
        row_blocks.append(rows);value_blocks.append(matrix[rows,columns]);offset+=len(rows)
    rows=np.concatenate(row_blocks).astype(np.int64,copy=False)if row_blocks else np.empty(0,np.int64)
    values=np.concatenate(value_blocks).astype(np.complex128,copy=False)if value_blocks else np.empty(0,np.complex128)
    return (lookup,ptr,modes,aa,bb,pointers,rows,values,degree)


@njit(cache=True,nogil=True)
def _matrix_rectangular(rows,cols,codes,indices,strides,lookup,ptr,modes,aa,bb,
                        cptr,cr,cv,maximum_degree,lower,upper,dimension):
    ii=[];jj=[];vv=[]
    for j in range(len(cols)):
        mask=np.uint64(0);total=0;origin=np.uint64(0)
        for axis in range(cols.shape[1]):
            n=cols[j,axis];origin+=np.uint64(n)*strides[axis]
            if axis:
                total+=n
                if n:mask|=np.uint64(1)<<np.uint64(axis-1)
        subset=mask;lam=cols[j,0]
        while True:
            for change in range(max(-maximum_degree,lower-total),min(maximum_degree,upper-total)+1):
                key=(subset,np.uint64(change+maximum_degree))
                if key not in lookup:continue
                group=lookup[key]
                for t in range(ptr[group],ptr[group+1]):
                    factor=1.;code=origin
                    for slot in range(modes.shape[1]):
                        axis=modes[t,slot]
                        if axis<0:break
                        n=cols[j,axis+1];a=aa[t,slot];b=bb[t,slot]
                        if n<b:factor=0.;break
                        for k in range(b):factor*=sqrt(n-k)
                        for k in range(a):factor*=sqrt(n-b+k+1)
                        code+=np.uint64(n-b+a)*strides[axis+1]-np.uint64(n)*strides[axis+1]
                    if factor==0:continue
                    index=t*dimension+lam
                    for c in range(cptr[index],cptr[index+1]):
                        target=cr[c];fingerprint=code+np.uint64(target)*strides[0]-np.uint64(lam)*strides[0]
                        found=np.searchsorted(codes,fingerprint)
                        while found<len(codes) and codes[found]==fingerprint:
                            i=indices[found];matches=rows[i,0]==target
                            for axis in range(1,cols.shape[1]):
                                expected=cols[j,axis]
                                for slot in range(modes.shape[1]):
                                    if modes[t,slot]==axis-1:expected+=aa[t,slot]-bb[t,slot]
                                if rows[i,axis]!=expected:matches=False;break
                            if matches:ii.append(i);jj.append(j);vv.append(factor*cv[c]);break
                            found+=1
            if subset==0:break
            subset=(subset-np.uint64(1))&mask
    return np.asarray(ii,np.int64),np.asarray(jj,np.int64),np.asarray(vv,np.complex128)


def rectangular_matrix_coefficients(polynomial,rows,cols,*,workers=None,row_index=None):
    """Project all finite-block entries with one native SAM traversal."""
    from .runtime import worker_count
    workers=worker_count(workers)
    from scipy import sparse
    packed=polynomial._matrix_native
    if packed is None:return None
    if not polynomial.coefficients:return sparse.csr_matrix((len(rows),len(cols)))
    if row_index is None:row_index=prepare_normal_rows(rows,polynomial.nmodes)
    elif rows is not row_index.states and tuple(rows)!=row_index.states:
        raise ValueError('prepared row index belongs to different states')
    if row_index.rows.shape[1]!=polynomial.nmodes:raise ValueError('prepared row dimension differs')
    index=row_index
    columns=np.ascontiguousarray(cols,dtype=np.int64)
    totals=index.rows[:,1:].sum(axis=1);low,high=int(totals.min()),int(totals.max())
    arguments=(index.codes,index.order,index.strides,*packed,low,high,polynomial.lam_dimension)
    _matrix_rectangular(index.rows,columns[:0],*arguments)
    def batch(start):
        stop=min(start+256,len(columns));i,j,v=_matrix_rectangular(index.rows,columns[start:stop],*arguments)
        if not np.any(v.imag):v=v.real.copy()
        return sparse.coo_matrix((v,(i,j)),shape=(len(rows),stop-start)).tocsc()
    starts=range(0,len(columns),256)
    if workers>1 and len(columns)>256:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:blocks=list(pool.map(batch,starts))
    else:blocks=[batch(start) for start in starts]
    return sparse.hstack(blocks,format='csc').tocsr()


@njit(cache=True,nogil=True)
def _quadratic_occupation_values(rows,constant,linear,quadratic):
    out=np.empty(len(rows),dtype=linear.dtype)
    for j in range(len(rows)):
        value=constant
        for i in range(rows.shape[1]):
            n=rows[j,i]
            if not n:continue
            value+=linear[i]*n
            for k in range(i,rows.shape[1]):
                m=rows[j,k]
                if m:value+=quadratic[i,k]*n*m
        out[j]=value
    return out


def quadratic_occupation_diagonal(polynomial,states):
    """Exact diagonal of degree <=4 without one full-domain array per term."""
    if polynomial._maximum_degree>4:raise ValueError('quadratic occupation diagonal requires total degree <=4')
    if not len(states):return np.empty(0)
    nmodes=polynomial.nmodes;constant=0j
    linear=np.zeros(nmodes,complex);quadratic=np.zeros((nmodes,nmodes),complex)
    for (a,b),value in polynomial.coefficients.items():
        if a!=b:continue
        active=[(i,n) for i,n in enumerate(a) if n]
        if not active:constant+=value
        elif len(active)==1:
            i,n=active[0]
            if n==1:linear[i]+=value
            else:quadratic[i,i]+=value;linear[i]-=value
        else:
            (i,_),(j,_)=active;quadratic[i,j]+=value
    if not (constant.imag or np.any(linear.imag) or np.any(quadratic.imag)):
        constant=constant.real;linear=linear.real.copy();quadratic=quadratic.real.copy()
    return _quadratic_occupation_values(np.asarray(states),constant,linear,quadratic)
