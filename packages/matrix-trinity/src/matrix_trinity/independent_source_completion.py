"""Exact Gaussian optical-source completion of independent-state bases.

The reference thermofield optical vector is a vacuum plus one-quantum packet.
Its Gram matrix and H matrix elements are exact finite polynomial moments in
that reference. Projection into each surface eigenbasis uses Gaussian
recurrences, including exterior contributions analytically. No missing optical
strength is scaled and no electronic calculation is performed.
"""
from dataclasses import replace
import numpy as np
from numba import njit,prange
from scipy.sparse import csc_matrix,eye
from scipy.sparse.linalg import LinearOperator
from .independent_state_basis import _source_generator,gaussian_source_coefficients
from .vibronic_selection import PackedHermiteCache
from .thermofield_lvc import _counts,_rank
from .quadratic_thermofield import quadratic_thermofield_parameters
from .optical_source_completion import quadratic_source_polynomial,polynomial_source_action


@njit(cache=True,parallel=True)
def _lower_neighbors(words,weights,budget,dp):
    out=np.full(words.shape,-1,np.int32)
    for row in prange(len(words)):
        for k in range(words.shape[1]):
            if words[row,k]:out[row,k]=_rank(words[row],weights,budget,dp,k,-1)
    return out


@njit(cache=True,parallel=True)
def _quadratic_gaussian_coefficients(words,lower,values,constant,linear,quadratic):
    result=np.empty(len(words))
    for row in prange(len(words)):
        total=constant*values[row]
        for k in range(words.shape[1]):
            if words[row,k]==0:continue
            child=lower[row,k];root=np.sqrt(float(words[row,k]))
            total+=linear[k]*root*values[child]
            for j in range(k+1):
                count=words[row,j]-(1 if j==k else 0)
                if count:total+=(1 if j==k else 2)*quadratic[k,j]*root*np.sqrt(float(count))*values[lower[child,j]]
        result[row]=total
    return result


@njit(cache=True,parallel=True)
def _linear_times_gaussian_polynomial(words,lower,gaussian,applied,constant,insertion,extra_constant,extra_linear):
    result=np.empty((len(words),len(constant)))
    for row in prange(len(words)):
        for axis in range(len(constant)):
            value=constant[axis]*applied[row]+extra_constant[axis]*gaussian[row]
            for k in range(words.shape[1]):
                if words[row,k]:
                    child=lower[row,k];root=np.sqrt(float(words[row,k]))
                    value+=root*(insertion[axis,k]*applied[child]+extra_linear[k,axis]*gaussian[child])
            result[row,axis]=value
    return result


def gaussian_hamiltonian_source(words,weights,budget,generator,frequency,constant,linear,potential,kinetic,*,maximum_integrals):
    """Project H[(c+h.z)G] by exact polynomial differentiation of G.

    H is normal ordered before projection. H G / G is only quadratic, so its
    coefficients are contracted once and then multiplied by the linear
    optical polynomial. This avoids a cubic tensor and avoids enumerating
    exterior Fock states for every Gaussian coefficient.
    """
    m=np.asarray(generator['matrix']).real;r=np.asarray(generator['linear']).real
    c=np.asarray(generator['constant']).real;h=np.asarray(generator['insertion']).real
    q=np.asarray(potential);p=np.asarray(kinetic);f=np.asarray(frequency)
    aa=np.diag(f)+.5*(q+p);bb=.5*(q-p);dd=np.asarray(linear)/np.sqrt(2)
    zero=constant+.25*np.trace(q+p)+dd@r+.5*r@bb@r+.5*np.trace(bb@m)
    first=dd+aa@r+m.T@dd+m.T@bb@r
    second=aa@m+.5*bb+.5*m.T@bb@m;second=(second+second.T)/2
    cache=PackedHermiteCache(generator,np.zeros_like(h),maximum_integrals,int(np.max(words,initial=0)))
    ids,exhausted=cache.evaluate(words)
    if exhausted:raise MemoryError('Gaussian Hamiltonian source exceeds recurrence budget')
    values=cache.values[ids[:,0]]
    lower=_lower_neighbors(words,np.asarray(weights,np.int64),budget,_counts(np.asarray(weights,np.int64),budget))
    applied=_quadratic_gaussian_coefficients(words,lower,values,zero,first,second)
    extra_constant=(dd+bb@r)@h.T
    extra_linear=(aa+m.T@bb)@h.T
    return _linear_times_gaussian_polynomial(words,lower,values,applied,c,h,extra_constant,extra_linear)


class CompletedIndependentOperator(LinearOperator):
    def __init__(self,primary,within,cross,source,limits):
        self.primary=primary;self.within=within;self.cross=cross
        self.counts=np.diff(primary.starts);self.starts=np.r_[0,np.cumsum([n+len(rr) for n,(_,rr) in zip(self.counts,within)])]
        required=primary.reserved_bytes+sum(a.nbytes+b.nbytes for a,b in within)+source.nbytes+24*self.starts[-1]*8
        required+=sum(sum(a.nbytes for a in matrices) for matrices in cross.values())
        if required>limits['maximum_bytes'] or self.starts[-1]>limits['maximum_states']:
            raise MemoryError('completed independent basis exceeds declared resources')
        self.reserved_bytes=int(required)
        super().__init__(dtype=np.dtype(float),shape=(int(self.starts[-1]),)*2)

    def _matvec(self,vector):
        if np.iscomplexobj(vector):return self._matvec(vector.real)+1j*self._matvec(vector.imag)
        x=np.asarray(vector).reshape(-1);y=np.zeros_like(x)
        px=np.concatenate([x[a:a+n] for a,n in zip(self.starts[:-1],self.counts)])
        py=self.primary@px
        for s,(coupling,residual) in enumerate(self.within):
            a,b=self.starts[s:s+2];n=self.counts[s];left,right=self.primary.starts[s:s+2]
            y[a:a+n]=py[left:right]+coupling@x[a+n:b]
            y[a+n:b]=coupling.T@x[a:a+n]+residual@x[a+n:b]
        for (s,t),(pr,rp,rr) in self.cross.items():
            a,b=self.starts[s:s+2];c,d=self.starts[t:t+2];ns,nt=self.counts[s],self.counts[t]
            y[a:a+ns]+=pr@x[c+nt:d];y[c+nt:d]+=pr.T@x[a:a+ns]
            y[a+ns:b]+=rp@x[c:c+nt]+rr@x[c+nt:d]
            y[c:c+nt]+=rp.T@x[a+ns:b];y[c+nt:d]+=rr.T@x[a+ns:b]
        return y


def complete_independent_sources(primary,primary_sources,initial,final,optical,temperature,plan,budget,limits,*,basis_optical=None,coupled=True):
    """Retain the complete common-reference FC/HT span as explicit residuals."""
    f=np.asarray(initial['frequencies_cm']);g0=np.asarray(initial['linear_cm']);n=len(f)
    e=np.asarray(final['dvr_hamiltonian_cm']);g=np.asarray(final['linear_couplings_cm']);ne=len(e)
    q=np.asarray(final['potential_cm']);p=np.asarray(final['kinetic_cm'])
    banks=[optical] if basis_optical is None else basis_optical
    mu=np.concatenate([np.asarray(a['dvr_dipoles_au']).reshape(ne,3) for a in banks],axis=1)
    der=np.concatenate([np.asarray(a['sam_derivatives_au']) for a in banks],axis=2);nc=mu.shape[1]
    ft,et,gt,qr,pr,occupation=quadratic_thermofield_parameters(f,e,g,q,p,g0,temperature)
    zero=np.zeros((1,2*n),np.int64);source_words=np.vstack((zero,np.eye(2*n,dtype=np.int64)))
    constants=mu-np.einsum('kea,k->ea',der,g0/f)
    td=np.concatenate((der*np.sqrt(occupation+1)[:,None,None],der*np.sqrt(occupation)[:,None,None]))
    packets=[np.vstack((constants[s],td[:,s]/np.sqrt(2))) for s in range(ne)]
    # Complete the union of both optical banks. Consequently the independent
    # and coupled operators share exactly the same completed basis even when
    # subtracting retained-state HT response changes an auxiliary derivative.
    v=[]
    for s,surface in enumerate(plan):
        values=[]
        for j in range(len(banks)):
            generator=surface['generators'][j]
            values.append(gaussian_source_coefficients(generator,primary.occupation_words[s],maximum_integrals=min(3000000,max(1,(limits['maximum_bytes']-primary.reserved_bytes)//1024))))
        v.append(np.concatenate(values,axis=1))
    transform=[];residual_source=[];grams=[];reports=[]
    for s,a in enumerate(packets):
        gram=a.T@a;residual=gram-v[s].T@v[s];residual=(residual+residual.T)/2
        value,vectors=np.linalg.eigh(residual);floor=256*np.finfo(float).eps*max(float(np.trace(gram)),np.finfo(float).tiny)
        if value.min(initial=0)<-max(floor,1e-10*float(np.trace(gram))):
            raise ArithmeticError('independent source residual Gram matrix is not positive')
        take=value>floor;transform.append(vectors[:,take]/np.sqrt(value[take]))
        residual_source.append(np.sqrt(value[take])[:,None]*vectors[:,take].T);grams.append(gram)
        reports.append(dict(rank=int(np.count_nonzero(take)),residual_eigenvalues=value.tolist(),linear_dependency_floor=float(floor)))
    def small(s,t,subtract=0.):
        diagonal=s==t
        polynomial=quadratic_source_polynomial(ft if diagonal else np.zeros(2*n),et[s,t]-subtract,
            gt[:,s,t],qr[s] if diagonal else np.zeros((2*n,2*n)),pr[s] if diagonal else np.zeros((2*n,2*n)))
        rows,values=polynomial_source_action(polynomial,source_words,packets[t],maximum_bytes=limits['maximum_bytes']-primary.reserved_bytes)
        lookup={tuple(row):j for j,row in enumerate(rows)};hs=np.zeros((nc,nc))
        for row,a in zip(source_words,packets[s]):
            index=lookup.get(tuple(row))
            if index is not None:hs+=a[:,None]*values[index]
        return hs
    def projection(s,t,subtract=0.):
        diagonal=s==t;surface=plan[s];a=surface['transform'];d=surface['center'];wf=surface['frequencies'];inverse=np.linalg.inv(a)
        if diagonal:
            frequency=np.r_[-f,wf];linear=np.r_[np.zeros(n),a.T@(g[:,s,s]+q[s]@d)]
            potential=np.zeros((2*n,2*n));kinetic=potential.copy()
            potential[n:,n:]=a.T@q[s]@a-np.diag(wf);kinetic[n:,n:]=inverse@p[s]@inverse.T-np.diag(wf)
            constant=e[s,s]+g[:,s,s]@d+.5*d@q[s]@d+.5*(wf.sum()-f.sum())+.5*np.sum(g0*g0/f)-subtract
        else:
            frequency=np.zeros(2*n);linear=np.r_[np.zeros(n),a.T@g[:,s,t]]
            potential=np.zeros((2*n,2*n));kinetic=potential.copy();constant=e[s,t]+g[:,s,t]@d
        generators=[]
        for k in range(0,nc,3):
            model=replace(surface['model'],transition_dipole_au=mu[t,k:k+3]-der[:,t,k:k+3].T@(g0/f),transition_gradient_dimensionless_au=der[:,t,k:k+3].T)
            generators.append(_source_generator(model,temperature))
        generator=dict(generators[0],constant=np.concatenate([a['constant'] for a in generators]),insertion=np.concatenate([a['insertion'] for a in generators]))
        return gaussian_hamiltonian_source(primary.occupation_words[s],surface['weights'],budget,generator,
            frequency,constant,linear,potential,kinetic,maximum_integrals=min(3000000,max(1,(limits['maximum_bytes']-primary.reserved_bytes)//1024)))
    within=[];cross={}
    for s in range(ne):
        origin=float(et[s,s]);h=primary.diagonal[s]-origin*eye(len(v[s]),format='csr')
        hp=projection(s,s,origin);hs=small(s,s,origin);u=transform[s]
        coupling=(hp-h@v[s])@u
        residual=u.T@(hs-v[s].T@hp-hp.T@v[s]+v[s].T@(h@v[s]))@u
        residual=(residual+residual.T)/2+origin*np.eye(len(residual_source[s]));within.append((coupling,residual))
    for s in range(ne):
        for t in range(s+1,ne):
            if not np.any(g[:,s,t]) and e[s,t]==0:continue
            hvt=np.zeros_like(v[s]);htvs=np.zeros_like(v[t])
            for left,right,value in primary.interactions:
                if primary.starts[s]<=left[0]<primary.starts[s+1] and primary.starts[t]<=right[0]<primary.starts[t+1]:
                    ii=left-primary.starts[s];jj=right-primary.starts[t]
                    hvt[ii]+=value@v[t][jj];htvs[jj]+=value.T@v[s][ii]
            hp=projection(s,t);back=projection(t,s);hs=small(s,t);us,ut=transform[s],transform[t]
            cross[s,t]=((hp-hvt)@ut,us.T@(back-htvs).T,
                us.T@(hs-v[s].T@hp-back.T@v[t]+v[s].T@hvt)@ut)
    starts=np.r_[0,np.cumsum([len(x)+len(a) for x,a in zip(v,residual_source)])];source=np.zeros((starts[-1],nc))
    for s,a in enumerate(residual_source):
        left,right=starts[s:s+2];source[left:left+len(v[s])]=v[s];source[left+len(v[s]):right]=a
    operator=CompletedIndependentOperator(primary,within,cross,source,limits)
    selection=slice(3,6) if coupled and len(banks)==2 else slice(0,3)
    source=source[:,selection]
    expected=float(sum(np.trace(a[selection,selection]) for a in grams));actual=float(np.sum(source*source))
    return operator,csc_matrix(source),dict(source_completion='exact Gaussian optical residuals',source_strength_au2=actual,
        expected_source_strength_au2=expected,relative_source_strength_omission=abs(expected-actual)/max(expected,1e-300),
        reserved_bytes=operator.reserved_bytes,states=reports,hamiltonian_changed=False,optical_operator_changed=False,
        source_normalization_changed=False,joint_states=operator.shape[0],shared_union_optical_basis=len(banks)==2)
