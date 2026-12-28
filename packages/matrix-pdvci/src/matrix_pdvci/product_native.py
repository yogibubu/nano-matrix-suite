"""Native projection of finite local supports and harmonic SAM monomials."""
from math import sqrt
import numpy as np
from numba import njit,types
from numba.typed import Dict
from scipy import sparse
from .boson_native import prepare_normal_rows


def pack_product_diagonal(poly):
    """Only occupation-preserving monomials contribute to a diagonal."""
    items=[((a,s),m) for (a,b,s),m in poly.coefficients.items() if a==b]
    powers=np.asarray([a for (a,s),m in items],dtype=np.int64).reshape(len(items),poly.sam_modes)
    width=max((len(s) for (a,s),m in items),default=0)
    support=np.full((len(items),width),-1,np.int64);dims=np.ones_like(support)
    offsets=[0];values=[]
    for t,((a,s),m) in enumerate(items):
        for k,i in enumerate(s):support[t,k]=i;dims[t,k]=poly.finite_dimensions[i]
        values.extend(m.diagonal());offsets.append(len(values))
    return powers,support,dims,np.asarray(offsets,np.int64),np.asarray(values,np.complex128)


@njit(cache=True,nogil=True)
def product_diagonal(states,finite_count,powers,support,dims,offsets,values):
    result=np.zeros(len(states),np.complex128)
    for j in range(len(states)):
        for t in range(len(powers)):
            index=0
            for k in range(support.shape[1]):
                axis=support[t,k]
                if axis<0:break
                index=index*dims[t,k]+states[j,axis]
            value=values[offsets[t]+index]
            for axis in range(powers.shape[1]):
                n=states[j,finite_count+axis]
                for k in range(powers[t,axis]):value*=n-k
            result[j]+=value
    return result


def pack_product_polynomial(poly):
    degree=max((sum(a)+sum(b) for a,b,s in poly.coefficients),default=0)
    if degree>12 or poly.sam_modes>63:return None
    groups={}
    for key,matrix in poly.coefficients.items():
        a,b,s=key;mask=sum(1<<i for i,n in enumerate(b) if n)
        groups.setdefault((mask,sum(a)-sum(b)),[]).append((key,matrix))
    lookup=Dict.empty(key_type=types.UniTuple(types.uint64,2),value_type=types.int64);ptr=[0];items=[]
    for key,values in groups.items():
        lookup[np.uint64(key[0]),np.uint64(key[1]+degree)]=len(ptr)-1;items.extend(values);ptr.append(len(items))
    width=max((sum(bool(x or y) for x,y in zip(a,b)) for (a,b,s),v in items),default=0)
    local_width=max((len(s) for (a,b,s),v in items),default=0)
    modes=np.full((len(items),width),-1,np.int64);aa=np.zeros_like(modes);bb=np.zeros_like(modes)
    local=np.full((len(items),local_width),-1,np.int64);dims=np.ones_like(local)
    offsets=[];cptr=[0];cr=[];cv=[]
    for t,((a,b,s),matrix) in enumerate(items):
        slot=0
        for i,(x,y) in enumerate(zip(a,b)):
            if x or y:modes[t,slot]=i;aa[t,slot]=x;bb[t,slot]=y;slot+=1
        for k,i in enumerate(s):local[t,k]=i;dims[t,k]=poly.finite_dimensions[i]
        offsets.append(len(cptr)-1)
        m=sparse.csc_matrix(matrix);base=len(cv)
        cr.extend(m.indices);cv.extend(m.data);cptr.extend(base+m.indptr[1:])
    return (lookup,np.asarray(ptr,np.int64),modes,aa,bb,local,dims,np.asarray(offsets,np.int64),
            np.asarray(cptr,np.int64),np.asarray(cr,np.int64),np.asarray(cv,np.complex128),degree)


@njit(cache=True,nogil=True)
def _project(rows,cols,codes,indices,strides,lookup,ptr,modes,aa,bb,local,dims,offsets,cptr,cr,cv,degree,lower,upper,finite_count):
    ii=[];jj=[];vv=[];targetstate=np.empty(cols.shape[1],np.int64)
    for j in range(len(cols)):
        mask=np.uint64(0);total=0;origin=np.uint64(0)
        for i in range(cols.shape[1]):
            n=cols[j,i];origin+=np.uint64(n)*strides[i]
            if i>=finite_count:
                total+=n
                if n:mask|=np.uint64(1)<<np.uint64(i-finite_count)
        subset=mask
        while True:
            for change in range(max(-degree,lower-total),min(degree,upper-total)+1):
                key=(subset,np.uint64(change+degree))
                if key not in lookup:continue
                group=lookup[key]
                for t in range(ptr[group],ptr[group+1]):
                    factor=1.;code=origin;targetstate[:]=cols[j]
                    for k in range(modes.shape[1]):
                        axis=modes[t,k]
                        if axis<0:break
                        axis+=finite_count;n=cols[j,axis];a=aa[t,k];b=bb[t,k]
                        if n<b:factor=0.;break
                        for h in range(b):factor*=sqrt(n-h)
                        for h in range(a):factor*=sqrt(n-b+h+1)
                        targetstate[axis]=n-b+a
                        code+=np.uint64(n-b+a)*strides[axis]-np.uint64(n)*strides[axis]
                    if factor==0:continue
                    ket=0;width=0
                    for k in range(local.shape[1]):
                        axis=local[t,k]
                        if axis<0:break
                        ket=ket*dims[t,k]+cols[j,axis];width+=1
                    offset=offsets[t]+ket
                    for p in range(cptr[offset],cptr[offset+1]):
                        remaining=cr[p];fingerprint=code
                        for k in range(width-1,-1,-1):
                            axis=local[t,k];n=remaining%dims[t,k];remaining//=dims[t,k]
                            targetstate[axis]=n
                            fingerprint+=np.uint64(n)*strides[axis]-np.uint64(cols[j,axis])*strides[axis]
                        found=np.searchsorted(codes,fingerprint)
                        while found<len(codes) and codes[found]==fingerprint:
                            i=indices[found];matches=True
                            for axis in range(cols.shape[1]):
                                if rows[i,axis]!=targetstate[axis]:matches=False;break
                            if matches:ii.append(i);jj.append(j);vv.append(factor*cv[p]);break
                            found+=1
            if subset==0:break
            subset=(subset-np.uint64(1))&mask
    return np.asarray(ii,np.int64),np.asarray(jj,np.int64),np.asarray(vv,np.complex128)


def rectangular_product_matrix(poly,rows,cols,*,workers=None):
    from .runtime import worker_count
    workers=worker_count(workers)
    if not rows or not cols:return sparse.csr_matrix((len(rows),len(cols)))
    packed=poly._product_native
    if packed is None:return None
    if not poly.coefficients:return sparse.csr_matrix((len(rows),len(cols)))
    index=prepare_normal_rows(rows,poly.nmodes);columns=np.ascontiguousarray(cols,dtype=np.int64)
    totals=index.rows[:,poly.finite_modes:].sum(axis=1);lower,upper=int(totals.min()),int(totals.max())
    args=(index.codes,index.order,index.strides,*packed,lower,upper,poly.finite_modes)
    _project(index.rows,columns[:0],*args)
    def batch(start):
        stop=min(start+256,len(columns));i,j,v=_project(index.rows,columns[start:stop],*args)
        if not np.any(v.imag):v=v.real.copy()
        return sparse.coo_matrix((v,(i,j)),shape=(len(rows),stop-start)).tocsc()
    starts=range(0,len(columns),256)
    if workers>1 and len(columns)>256:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:blocks=list(pool.map(batch,starts))
    else:blocks=[batch(i) for i in starts]
    return sparse.hstack(blocks,format='csc').tocsr()
