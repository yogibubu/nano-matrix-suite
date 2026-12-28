"""Independent six-coordinate inverse-distance reconstruction of a local jet.

This is a representation sensitivity control, not a fitted global ZAFF PES.
The six coordinates are three inverse distances, the symmetric HCH bend,
the antisymmetric OCH cosine difference and
the normalized signed triple product for the out-of-plane motion. No library background or bond
switch is added. The local Taylor constraint is imposed by truncated series
algebra, without fitting off-reference polynomial energies.
"""
from itertools import combinations_with_replacement
from math import factorial
import numpy as np


def powers(modes, degree=4):
    rows=[(0,)*modes]
    for n in range(1,degree+1):
        for indices in combinations_with_replacement(range(modes),n):
            rows.append(tuple(indices.count(i) for i in range(modes)))
    return np.asarray(rows,int)


class Jet:
    def __init__(self,modes=6,degree=4):
        self.powers=powers(modes,degree);self.lookup={tuple(p):i for i,p in enumerate(self.powers)}
        rows=[];left=[];right=[]
        for i,a in enumerate(self.powers):
            for j,b in enumerate(self.powers):
                if sum(a+b)<=degree:
                    rows.append(self.lookup[tuple(a+b)]);left.append(i);right.append(j)
        self.rows=np.array(rows);self.left=np.array(left);self.right=np.array(right)

    def constant(self,x):
        a=np.zeros(len(self.powers));a[0]=x;return a

    def multiply(self,a,b):
        return np.bincount(self.rows,weights=a[self.left]*b[self.right],minlength=len(self.powers))

    def power(self,a,p):
        if a[0]<=0:raise ValueError('Positive expansion center required')
        t=a/a[0];t[0]=0;term=self.constant(1.);answer=term.copy();coefficient=1.
        for n in range(1,5):
            term=self.multiply(term,t);coefficient*= (p-n+1)/n;answer+=coefficient*term
        return a[0]**p*answer

    def dot(self,a,b):return sum((self.multiply(x,y) for x,y in zip(a,b)),self.constant(0.))

    def cross(self,a,b):
        return [self.multiply(a[(i+1)%3],b[(i+2)%3])-self.multiply(a[(i+2)%3],b[(i+1)%3]) for i in range(3)]


def coordinate_jets(xyz,dx):
    jet=Jet();x=[]
    for atom in range(4):
        row=[]
        for cart in range(3):
            a=jet.constant(xyz[atom,cart]);a[1:7]=dx[:,atom,cart];row.append(a)
        x.append(row)
    vectors=[[a-b for a,b in zip(x[i],x[0])] for i in (1,2,3)]
    norms2=[jet.dot(v,v) for v in vectors]
    inverse=[jet.power(r,-.5) for r in norms2]
    coords=[]
    for inv in inverse:
        r0=1/inv[0];coords.append(r0*r0*(jet.constant(inv[0])-inv))
    och=[]
    for h in (1,2):
        cosine=jet.multiply(jet.dot(vectors[0],vectors[h]),jet.multiply(inverse[0],inverse[h]))
        och.append(cosine)
    cosine=jet.multiply(jet.dot(vectors[1],vectors[2]),jet.multiply(inverse[1],inverse[2]))
    coords.append((jet.constant(cosine[0])-cosine)/np.sqrt(1-cosine[0]**2))
    if abs(och[0][0]-och[1][0])>1e-9:raise ValueError('This benchmark requires equivalent CH bonds')
    coords.append((och[1]-och[0])/np.sqrt(2*(1-och[0][0]**2)))
    normal=jet.cross(vectors[0],vectors[1])
    # Symmetric denominator preserves H exchange exactly off reference.
    oop=-jet.multiply(jet.dot(vectors[2],normal),jet.multiply(inverse[0],jet.multiply(inverse[1],inverse[2])))
    assert abs(oop[0])<1e-10
    coords.append(oop)
    scales=np.linalg.norm(np.asarray(coords)[:,1:7],axis=1)
    return jet,np.asarray(coords)/scales[:,None],scales


def reconstruct(xyz,dx,w,cubic,quartic):
    jet,coords,scales=coordinate_jets(xyz,dx)
    degree=jet.powers.sum(axis=1);active=np.flatnonzero(degree>=2)
    columns=[]
    for p in jet.powers[active]:
        term=jet.constant(1.)
        for i,n in enumerate(p):
            for _ in range(n):term=jet.multiply(term,coords[i])
        columns.append(term)
    design=np.column_stack(columns);target=np.zeros(len(jet.powers))
    for j,p in enumerate(jet.powers):
        ix=tuple(i for i,n in enumerate(p) for _ in range(n));d=len(ix)
        if d==2:target[j]=(.5*w[ix[0]] if ix[0]==ix[1] else 0.)
        elif d in (3,4):target[j]=(cubic if d==3 else quartic)[ix]/np.prod([factorial(int(n)) for n in p])
    coefficients=np.linalg.solve(design[active],target[active])
    error=float(np.max(abs(design@coefficients-target)))
    if error>1e-7:raise ArithmeticError('Inverse-coordinate local reconstruction failed')
    return dict(powers=jet.powers[active],coefficients_cm=coefficients,scales=scales,
                local_series_maximum_error_cm=np.array(error))


def values(xyz,reference,scales):
    vectors=xyz[:,1:,:]-xyz[:,None,0,:]
    lengths=np.linalg.norm(vectors,axis=2);r0=np.linalg.norm(reference[1:]-reference[0],axis=1)
    coordinates=[r0[i]**2*(1/r0[i]-1/lengths[:,i]) for i in range(3)]
    och=[]
    for i in (1,2):
        cosine=np.einsum('bi,bi->b',vectors[:,0],vectors[:,i])/(lengths[:,0]*lengths[:,i])
        och.append(cosine)
    c0=np.dot(reference[2]-reference[0],reference[3]-reference[0])/(r0[1]*r0[2])
    cosine=np.einsum('bi,bi->b',vectors[:,1],vectors[:,2])/(lengths[:,1]*lengths[:,2])
    coordinates.append((c0-cosine)/np.sqrt(1-c0*c0))
    c0=np.dot(reference[1]-reference[0],reference[2]-reference[0])/(r0[0]*r0[1])
    coordinates.append((och[1]-och[0])/np.sqrt(2*(1-c0*c0)))
    normal=np.cross(vectors[:,0],vectors[:,1])
    coordinates.append(-np.einsum('bi,bi->b',vectors[:,2],normal)/np.prod(lengths,axis=1))
    return np.asarray(coordinates).T/scales


def evaluate(xyz,reference,record):
    s=values(xyz,reference,record['scales']);answer=np.zeros(len(s))
    for p,c in zip(record['powers'],record['coefficients_cm']):
        if abs(c)<1e-10:continue
        term=np.full(len(s),c)
        for i,n in enumerate(p):
            if n:term*=s[:,i]**n
        answer+=term
    return answer
