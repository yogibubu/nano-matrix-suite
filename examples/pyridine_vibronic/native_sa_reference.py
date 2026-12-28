"""Identify native CAS roots from their CI symmetry, not their energy order."""
import re
from pathlib import Path
import numpy as np


def read_native_state(path):
    with Path(path).open() as stream:
        n,ncore,m,nstates,state,ne,nstr=map(int,stream.readline().split())
        energy,descriptor,kos,weight,s2=map(float,stream.readline().replace('D','E').split())
        values=np.fromstring(stream.read().replace('D','E'),sep=' ')
    sizes=[n*n,m*m,m**4,(m*(m+1)//2)*(m*(m+1)//2+1)//2,nstr*nstr,nstr]
    if len(values)!=sum(sizes) or not np.isfinite(values).all():
        raise ValueError('Complete finite native state export required')
    arrays=np.split(values,np.cumsum(sizes)[:-1])
    strings=arrays[-1].astype(np.int64)
    if (np.any(strings!=arrays[-1]) or len(set(strings))!=nstr
            or any(int(s).bit_count()!=ne or not 0<=s<2**m for s in strings)):
        raise ValueError('Native active-orbital determinant strings are inconsistent')
    ci=arrays[-2].reshape(nstr,nstr,order='F')
    if abs(np.sum(ci*ci)-1)>1e-8 or abs(s2)>1e-7:
        raise ValueError('A normalized pure-singlet CI reference is required')
    return dict(n=n,ncore=ncore,ncas=m,nstates=nstates,state=state,ne=ne,nstr=nstr,
        energy_hartree=energy,descriptor=descriptor,kos=kos,weight=weight,s2=s2,
        mo=arrays[0].reshape(n,n),ci=ci,strings=strings)


def native_orbital_irreps(text,count):
    block=text.rsplit('Orbital symmetries:',1)[-1].split('The electronic state',1)[0]
    labels=re.findall(r'\((A1|A2|B1|B2)\)',block)
    if len(labels)!=count:
        raise ValueError('A complete native C2v orbital-symmetry assignment is required')
    return labels


def ci_symmetry_probabilities(ci,strings,active_irreps):
    """Sum determinant probabilities in each C2v many-electron irrep."""
    names=['A1','A2','B1','B2'];codes={name:i for i,name in enumerate(names)}
    orbital=np.array([codes[name] for name in active_irreps],int)
    c=np.asarray(ci,float);strings=np.asarray(strings)
    if c.shape!=(len(strings),len(strings)) or not np.isfinite(c).all():
        raise ValueError('One common real alpha/beta determinant space is required')
    if abs(np.sum(c*c)-1)>1e-8:
        raise ValueError('Normalized CI coefficients required')
    signatures=[]
    for string in strings:
        value=0
        for i,irrep in enumerate(orbital):
            if int(string)&(1<<i):value^=int(irrep)
        signatures.append(value)
    product=np.bitwise_xor(np.array(signatures)[:,None],np.array(signatures)[None,:])
    return {name:float(np.sum(c[product==code]**2))for name,code in codes.items()}
