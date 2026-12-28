"""Portable numerical coefficient packs, with no serialized machine code."""
from functools import lru_cache
import hashlib
import inspect
import numpy as np
from numba import njit,types
from numba.typed import Dict

_KEY=types.UniTuple(types.uint64,2)
_LAYOUT='pdvci-native-coefficients-v1'


def polynomials(reference):
    for name,op in [('bare',reference.bare),('normal',reference.transformed)]:
        for grade,p in enumerate(op.components):yield f'{name}{grade}',p
    yield 's1',reference.generator_first;yield 's2',reference.generator_second
    for i,name in enumerate(reference.bare_properties):
        for prefix,operators in [('prop',reference.properties),('rawprop',reference.bare_properties)]:
            for grade,p in enumerate(operators[name].components):yield f'{prefix}{i}_{grade}',p


@lru_cache(maxsize=1)
def layout_signature():
    from .boson_native import grouped_polynomial,grouped_matrix_polynomial
    from .product_native import pack_product_polynomial
    text=_LAYOUT+''.join(inspect.getsource(f) for f in (grouped_polynomial,grouped_matrix_polynomial,pack_product_polynomial))
    return hashlib.sha256(text.encode()).hexdigest()


def targets(poly):
    from .algebraic import BosonPolynomial
    from .mixed_algebraic import MatrixBosonPolynomial
    if isinstance(poly,BosonPolynomial):
        return [('projection',poly,'_grouped_native','scalar'),('action',poly,'_adjoint_native','scalar')]
    if isinstance(poly,MatrixBosonPolynomial):
        product=poly._action_product
        return [('projection',poly,'_matrix_native','matrix'),('product',product,'_product_native','product'),('action',product,'_adjoint_native','product')]
    return [('projection',poly,'_product_native','product'),('action',poly,'_adjoint_native','product')]


def save_native(reference,arrays):
    blocks={}
    for label,poly in polynomials(reference):
        slots={}
        for slot,owner,attribute,kind in targets(poly):
            packed=getattr(owner,attribute)
            if packed is None:continue
            prefix=f'{label}_native_{slot}_'
            keys=list(packed[0]);arrays[prefix+'keys']=np.asarray(keys,np.uint64).reshape(-1,2)
            arrays[prefix+'groups']=np.asarray([packed[0][np.uint64(k[0]),np.uint64(k[1])] for k in keys],np.int64)
            for i,value in enumerate(packed[1:]):arrays[prefix+str(i)]=np.asarray(value)
            slots[slot]=dict(kind=kind,length=len(packed),prefix=prefix)
        blocks[label]=slots
    return dict(layout=_LAYOUT,producer_signature=layout_signature(),blocks=blocks)


@njit(cache=True,nogil=True)
def _lookup(keys,groups):
    result=Dict.empty(key_type=_KEY,value_type=types.int64)
    for i in range(len(keys)):result[keys[i,0],keys[i,1]]=groups[i]
    return result


def _validate(parts,keys,groups,kind,owner):
    length={'scalar':7,'matrix':9,'product':12}[kind]
    if len(parts)!=length-1 or keys.dtype!=np.uint64 or keys.shape!=(len(groups),2) or groups.dtype!=np.int64:
        raise ValueError('invalid native coefficient lookup')
    ptr,modes,aa,bb=parts[:4];degree=parts[-1]
    if degree.shape!=() or degree.dtype.kind not in 'iu' or not 0<=int(degree)<=12:raise ValueError('invalid native polynomial degree')
    sam=getattr(owner,'sam_modes',owner.nmodes)
    if (ptr.dtype!=np.int64 or ptr.shape!=(len(keys)+1,) or ptr[0]!=0 or np.any(np.diff(ptr)<0)
        or modes.dtype!=np.int64 or modes.ndim!=2 or aa.dtype!=np.int64 or bb.dtype!=np.int64
        or aa.shape!=modes.shape or bb.shape!=modes.shape or ptr[-1]!=len(modes)
        or np.any(modes < -1) or np.any(modes>=sam) or np.any(aa<0) or np.any(bb<0)
        or not np.array_equal(np.sort(groups),np.arange(len(keys))) or len(np.unique(keys,axis=0))!=len(keys)
        or np.any(keys[:,1]>2*int(degree))):raise ValueError('invalid native coefficient support')
    terms=len(modes)
    if kind=='scalar':
        if parts[4].dtype!=np.complex128 or parts[4].shape!=(terms,) or not np.all(np.isfinite(parts[4])):raise ValueError('invalid native scalar coefficients')
        return
    if kind=='matrix':cptr,rows,values=parts[4:7];columns=np.full(terms,owner.lam_dimension,np.int64)
    else:
        local,dims,offsets,cptr,rows,values=parts[4:10]
        if (local.dtype!=np.int64 or local.ndim!=2 or len(local)!=terms or dims.dtype!=np.int64 or dims.shape!=local.shape
            or np.any(local < -1) or np.any(local>=owner.finite_modes) or np.any(dims<1)
            or offsets.dtype!=np.int64 or offsets.shape!=(terms,)):
            raise ValueError('invalid native local supports')
        for slot in range(local.shape[1]):
            ids=local[:,slot];expected=np.ones(terms,np.int64);active=ids>=0
            expected[active]=np.asarray(owner.finite_dimensions)[ids[active]]
            if not np.array_equal(dims[:,slot],expected):raise ValueError('native local dimensions differ')
        columns=np.prod(dims,axis=1,dtype=np.int64)
        if not np.array_equal(offsets,np.cumsum(columns)-columns):raise ValueError('invalid native local offsets')
    if (cptr.dtype!=np.int64 or cptr.shape!=(int(columns.sum())+1,) or cptr[0]!=0 or cptr[-1]!=len(values)
        or np.any(np.diff(cptr)<0) or rows.dtype!=np.int64 or rows.shape!=values.shape
        or values.dtype!=np.complex128 or not np.all(np.isfinite(values)) or np.any(rows<0)):
        raise ValueError('invalid native matrix entries')
    offset=0
    for count in columns:
        if np.any(rows[cptr[offset]:cptr[offset+count]]>=count):raise ValueError('native matrix row outside support')
        offset+=int(count)


def restore_native(meta,data,label,poly):
    if not meta or meta.get('layout')!=_LAYOUT or meta.get('producer_signature')!=layout_signature():return
    for slot,owner,attribute,kind in targets(poly):
        info=meta['blocks'].get(label,{}).get(slot)
        if info is None:continue
        if info['kind']!=kind:raise ValueError('native coefficient kind mismatch')
        prefix=info['prefix']
        if prefix!=f'{label}_native_{slot}_':raise ValueError('invalid native coefficient prefix')
        parts=[data[prefix+str(i)] for i in range(info['length']-1)]
        keys=data[prefix+'keys'];groups=data[prefix+'groups'];_validate(parts,keys,groups,kind,owner)
        for value in parts:value.flags.writeable=False
        packed=(_lookup(keys,groups),*parts[:-1],int(parts[-1]))
        object.__setattr__(owner,attribute,packed)
