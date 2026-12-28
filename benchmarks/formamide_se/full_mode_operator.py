"""Sparse tensor operator for three contracted LAM and all nine SAM.

Primitive LAM derivative moments use the same flux-v3 weak form as the DVR.
Oscillator words are evaluated with exterior closure before restriction to a
finite total-quanta space. No dense twelve-mode matrix is formed.
"""
from collections import Counter,OrderedDict
from itertools import product,combinations_with_replacement
from math import factorial
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator
from mixed_NH_kinetic import WeakLAMProjection

LAM=(0,2,3)
SAM=tuple(i for i in range(12) if i not in LAM)
ACTIVE=LAM+SAM


def occupations(modes,maximum):
    out=[]
    def fill(prefix,remaining):
        if len(prefix)==modes:
            out.append(tuple(prefix));return
        for n in range(remaining+1):fill(prefix+[n],remaining-n)
    fill([],maximum)
    return np.array(sorted(out,key=lambda s:(sum(s),s)),dtype=int)


class BathSpace:
    def __init__(self,modes,maximum):
        self.occupations=occupations(modes,maximum);self.maximum=maximum;self.modes=modes
        self.size=len(self.occupations);self.radix=maximum+5
        self.strides=self.radix**np.arange(modes,dtype=np.int64)
        self.keys=self.occupations@self.strides;self.order=np.argsort(self.keys);self.sorted_keys=self.keys[self.order]
        dim=maximum+5;self.dim=dim
        q=np.diag(np.sqrt(np.arange(1,dim)/2),1);self.q=q+q.T
        self.p=1j*(np.diag(np.sqrt(np.arange(1,dim)/2),-1)-np.diag(np.sqrt(np.arange(1,dim)/2),1))
        self.local_cache={};self.cache=OrderedDict()
    def word(self,words):
        words=tuple(words)
        if words in self.cache:
            self.cache.move_to_end(words);return self.cache[words]
        local=[]
        for axis,word in enumerate(words):
            if not word:continue
            if word not in self.local_cache:
                a=np.eye(self.dim,dtype=complex)
                for token in word:a=a@({'q':self.q,'p':self.p}[token])
                rows,cols=np.nonzero(a);self.local_cache[word]=(a,np.unique(rows-cols))
            local.append((axis,*self.local_cache[word]))
        if not local:value=sparse.eye(self.size,format='csr',dtype=complex)
        else:
            rows=[];cols=[];data=[]
            for shifts in product(*(x[2] for x in local)):
                amplitude=np.ones(self.size,dtype=complex);valid=np.ones(self.size,bool);keys=self.keys.copy()
                for (axis,matrix,_),shift in zip(local,shifts):
                    n=self.occupations[:,axis];target=n+shift
                    valid&=(target>=0)&(target<=self.maximum)
                    amplitude*=matrix[np.clip(target,0,self.dim-1),n]
                    keys+=shift*self.strides[axis]
                locations=np.searchsorted(self.sorted_keys,keys);inside=locations<self.size
                locations=np.minimum(locations,self.size-1)
                valid&=inside&(self.sorted_keys[locations]==keys)&(amplitude!=0)
                col=np.flatnonzero(valid)
                rows.extend(self.order[locations[col]]);cols.extend(col);data.extend(amplitude[col])
            value=sparse.coo_matrix((data,(rows,cols)),shape=(self.size,self.size)).tocsr()
            value.sum_duplicates();value.eliminate_zeros()
        self.cache[words]=value
        if len(self.cache)>128:self.cache.popitem(last=False)
        return value


def real_factors(a,b):
    a=np.asarray(a);b=b.tocsr()
    def split(x):
        if not np.any(x.imag):return 1.,x.real
        if not np.any(x.real):return 1j,x.imag
        raise RuntimeError('A real or purely imaginary factor is required')
    pa,aa=split(a);pb,bb=split(b.data)
    if abs(complex(pa*pb).imag)>0:raise RuntimeError('Odd total momentum parity')
    b=b.copy();b.data=bb
    return float(np.real(pa*pb))*aa,b


class TensorOperator(LinearOperator):
    def __init__(self,terms,nlam,nbath):
        self.terms=tuple(real_factors(a,b) for a,b in terms if b.nnz and np.any(a))
        self.nlam=nlam;self.nbath=nbath
        self.diagonal=sum((np.outer(a.diagonal(),b.diagonal()).ravel() for a,b in self.terms),start=np.zeros(nlam*nbath))
        super().__init__(dtype=np.dtype(float),shape=(nlam*nbath,nlam*nbath))
    def _matvec(self,v):
        x=np.asarray(v).reshape(self.nlam,self.nbath);out=np.zeros_like(x)
        for a,b in self.terms:out+=(b@(a@x).T).T
        return out.ravel()
    def _matmat(self,v):return np.column_stack([self._matvec(x) for x in np.asarray(v).T])


class FullModeBanks:
    def __init__(self,field,jets,vectors,coordinates,energies,frequencies,maximum,projection=None,bath=None):
        self.projection=projection if projection is not None else WeakLAMProjection(vectors,coordinates);self.bath=BathSpace(len(SAM),maximum) if bath is None else bath
        self.nlam=len(energies);self.maximum=maximum;self.energies=np.asarray(energies);self.freq=np.asarray(frequencies)
        self.left={};self.groups={name:{} for name in ('cubic','paired_quartic','repeated_quartic','four_distinct','kinetic')}
        self.counts={name:0 for name in self.groups};self.counts.update(pure_LAM_potential_terms_excluded=0)
        self._potential(field['cubic_cm'],3);self._potential(field['quartic_cm'],4)
        self._kinetic(jets)
    def _add(self,group,left,right,powers,words,coefficient):
        if coefficient==0:return
        key=(left,right,tuple(powers));words=tuple(words)
        if key not in self.left:self.left[key]=self.projection.project(left,right,powers)
        b=coefficient*self.bath.word(words)
        bank=self.groups[group]
        bank[key]=bank.get(key,sparse.csr_matrix(b.shape,dtype=complex))+b
        self.counts[group]+=1
    def _potential(self,tensor,degree):
        for ids in combinations_with_replacement(range(12),degree):
            coefficient=float(tensor[ids])
            if coefficient==0:continue
            counts=Counter(ids);coefficient/=np.prod([factorial(n) for n in counts.values()])
            if all(i in LAM for i in ids):self.counts['pure_LAM_potential_terms_excluded']+=1;continue
            powers=tuple(counts.get(i,0) for i in LAM);words=tuple('q'*counts.get(i,0) for i in SAM)
            group='cubic' if degree==3 else ('four_distinct' if len(counts)==4 else 'repeated_quartic' if len(counts)==3 else 'paired_quartic')
            self._add(group,None,None,powers,words,coefficient)
    def _kinetic(self,jets):
        n=12
        def add(i,j,coordinates,c):
            powers=tuple(coordinates.count(k) for k in range(3))
            left=i if i<3 else None;right=j if j<3 else None
            words=tuple(('p' if i==k else '')+'q'*coordinates.count(k)+('p' if j==k else '') for k in range(3,n))
            self._add('kinetic',left,right,powers,words,c)
        for i,j in product(range(n),repeat=2):
            add(i,j,(),.5*jets['g0'][i,j])
            for k in range(n):
                add(i,j,(k,),.5*jets['g1'][i,j,k])
                for l in range(k,n):add(i,j,(k,l),jets['g2'][i,j,k,l]*(.25 if k==l else .5))
    def operator(self,enabled):
        merged={}
        for name in enabled:
            for key,b in self.groups[name].items():merged[key]=merged.get(key,sparse.csr_matrix(b.shape,dtype=complex))+b
        terms=[(np.diag(self.energies-self.energies[0]),sparse.eye(self.bath.size,format='csr')),
               (np.eye(self.nlam),sparse.diags(self.bath.occupations@self.freq[list(SAM)],format='csr'))]
        for key,b in merged.items():
            b.sum_duplicates();b.eliminate_zeros();terms.append((self.left[key],b))
        return TensorOperator(terms,self.nlam,self.bath.size)


class SharedWeakMoments:
    """Reuse primitive projections across all contractions and electronic steps."""
    def __init__(self,vectors,coordinates,path):
        from pathlib import Path
        self.vectors=vectors;self.coordinates=coordinates;self.path=Path(path);self.backend=None;self.cache={}
        if self.path.exists():
            z=np.load(self.path)
            for key,value in zip(z['keys'],z['values']):
                self.cache[(None if key[0]<0 else int(key[0]),None if key[1]<0 else int(key[1]),tuple(map(int,key[2:])) )]=value
    def project(self,left,right,powers):
        key=(left,right,tuple(powers))
        if key not in self.cache:
            if self.backend is None:self.backend=WeakLAMProjection(self.vectors,self.coordinates)
            self.cache[key]=self.backend.project(left,right,powers)
        return self.cache[key]
    def save(self):
        keys=list(self.cache)
        encoded=np.array([[-1 if a is None else a,-1 if b is None else b,*powers] for a,b,powers in keys],dtype=int)
        import os
        temporary=self.path.with_name(self.path.stem+f'.tmp.{os.getpid()}.npz')
        np.savez_compressed(temporary,keys=encoded,values=np.array([self.cache[k] for k in keys]))
        temporary.replace(self.path)
    def slice(self,count):
        parent=self
        class View:
            n=count
            def project(self,left,right,powers):return parent.project(left,right,powers)[:count,:count]
        return View()
