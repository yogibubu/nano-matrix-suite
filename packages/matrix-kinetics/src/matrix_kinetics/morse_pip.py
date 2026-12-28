"""Conservative intermolecular polynomials in Morse distance variables.

Monomial symmetrization follows the PIP construction. Connected distance
clusters and four-edge cycles retain local angular couplings. Every term
contains intermolecular distances and vanishes on fragment separation.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


def _compositions(total,size):
    if size==1:
        yield (total,)
    else:
        for first in range(1,total-size+2):
            for rest in _compositions(total-first,size-1):yield (first,)+rest


def connected_morse_orbits(pairs,degree,permutations):
    """Enumerate symmetry orbits from the frozen pair graph, without data."""
    pairs=tuple(tuple(p) for p in pairs);n=len(pairs)
    permutations=tuple(tuple(p) for p in permutations)
    if type(degree) is not int or degree<1 or not permutations:
        raise ValueError('positive degree and complete molecular permutation group required')
    supports=[]
    for size in range(1,min(4,n,degree)+1):
        for support in combinations(range(n),size):
            atoms=set(sum((pairs[k] for k in support),()))
            reached={next(iter(atoms))}
            for _ in range(size):
                for k in support:
                    a,b=pairs[k]
                    if a in reached or b in reached:reached.update((a,b))
            if reached!=atoms:continue
            if size==4:
                counts={a:sum(a in pairs[k] for k in support) for a in atoms}
                if len(atoms)!=4 or set(counts.values())!={2}:continue
            supports.append(support)
    found={}
    for total in range(1,degree+1):
        for support in supports:
            if len(support)>total:continue
            for powers in _compositions(total,len(support)):
                exponent=np.zeros(n,int);exponent[list(support)]=powers
                orbit=tuple(sorted({tuple(exponent[list(p)].tolist()) for p in permutations}))
                found[orbit[0]]=orbit
    return tuple(found[k] for k in sorted(found,key=lambda k:(sum(k),k)))


def complete_morse_orbits(pairs,degree,permutations,*,maximum_monomials=100000):
    """Complete PIP basis through one degree; no system-specific term removal."""
    from math import comb
    n=len(pairs)
    if type(degree) is not int or degree<1 or comb(n+degree,degree)-1>maximum_monomials:
        raise ValueError('complete monomial enumeration exceeds its explicit finite budget')
    permutations=tuple(tuple(p) for p in permutations);found={}
    for total in range(1,degree+1):
        for size in range(1,min(n,total)+1):
            for support in combinations(range(n),size):
                for powers in _compositions(total,size):
                    exponent=np.zeros(n,int);exponent[list(support)]=powers
                    orbit=tuple(sorted({tuple(exponent[list(p)].tolist()) for p in permutations}))
                    found[orbit[0]]=orbit
    return tuple(found[k] for k in sorted(found,key=lambda k:(sum(k),k)))


@dataclass
class MorsePIPResidual:
    exponent_orbits: tuple
    coefficients: np.ndarray
    length_angstrom: float
    shifts_angstrom: np.ndarray
    symmetry_permutations: tuple

    envelope_feature_power=1

    def __post_init__(self):
        self.shifts_angstrom=np.array(self.shifts_angstrom,float,copy=True)
        self.coefficients=np.array(self.coefficients,float,copy=True)
        n=len(self.shifts_angstrom)
        self.exponent_orbits=tuple(tuple(tuple(e) for e in orbit) for orbit in self.exponent_orbits)
        group={tuple(p) for p in self.symmetry_permutations};identity=tuple(range(n))
        if (not n or not self.exponent_orbits or self.coefficients.shape!=(len(self.exponent_orbits),)
                or not np.isfinite(self.length_angstrom) or self.length_angstrom<=0
                or not np.isfinite(self.shifts_angstrom).all() or not np.isfinite(self.coefficients).all()
                or identity not in group or any(sorted(p)!=list(identity) for p in group)
                or any(tuple(p[i] for i in q) not in group for p in group for q in group)):
            raise ValueError('finite Morse polynomial and closed molecular permutation group required')
        for p in group:
            if not np.allclose(self.shifts_angstrom,self.shifts_angstrom[list(p)],atol=1.e-12,rtol=0):
                raise ValueError('Morse shifts must preserve molecular equivalences')
        for orbit in self.exponent_orbits:
            if (not orbit or len(set(orbit))!=len(orbit)
                    or any(len(e)!=n or sum(e)<1 or any(type(v) is not int or v<0 for v in e) for e in orbit)
                    or any(tuple(e[i] for i in p) not in orbit for e in orbit for p in group)):
                raise ValueError('nonconstant complete monomial orbits required')
        self.symmetry_permutations=tuple(sorted(group))
        self._counts=np.array([len(o) for o in self.exponent_orbits])
        self._starts=np.r_[0,np.cumsum(self._counts)[:-1]]
        self._exponents=np.array([e for orbit in self.exponent_orbits for e in orbit],float)

    def _monomials(self,points):
        q=np.asarray(points,float)
        if q.ndim!=2 or q.shape[1]!=len(self.shifts_angstrom) or not np.isfinite(q).all() or np.any(q<=0):
            raise ValueError('finite positive intermolecular distances required')
        values=np.exp(((self.shifts_angstrom-q)/self.length_angstrom)@self._exponents.T)
        if not np.isfinite(values).all():raise FloatingPointError('Morse polynomial is outside its finite domain')
        return values

    def design_jets(self,points,directions):
        q=np.asarray(points,float);directions=np.asarray(directions,float)
        if (directions.ndim!=3 or directions.shape[0]!=len(q)
                or directions.shape[2]!=len(self.shifts_angstrom) or not np.isfinite(directions).all()):
            raise ValueError('matching finite physical distance derivatives required')
        mono=self._monomials(q)
        result=np.empty((len(q),1+directions.shape[1],len(self.exponent_orbits)))
        result[:,0]=np.add.reduceat(mono,self._starts,axis=1)/self._counts
        for k in range(directions.shape[1]):
            derivative=mono*(-directions[:,k]@self._exponents.T/self.length_angstrom)
            result[:,k+1]=np.add.reduceat(derivative,self._starts,axis=1)/self._counts
        return result

    def energy_values(self,points):
        weights=np.repeat(self.coefficients/self._counts,self._counts)
        return self._monomials(points)@weights

    def predict(self,points,directions=None):
        q=np.asarray(points,float);weights=np.repeat(self.coefficients/self._counts,self._counts)
        weighted=self._monomials(q)*weights
        value=weighted.sum(1);gradient=-weighted@self._exponents/self.length_angstrom
        if directions is not None:
            gradient=np.einsum('np,nkp->nk',gradient,np.asarray(directions,float))
        return value,gradient

    def to_dict(self):
        return dict(schema='matrix.bane.morse_pip_residual.v1',exponent_orbits=self.exponent_orbits,
            coefficients=self.coefficients.tolist(),length_angstrom=self.length_angstrom,
            shifts_angstrom=self.shifts_angstrom.tolist(),symmetry_permutations=self.symmetry_permutations)

    @classmethod
    def from_dict(cls,record):
        if record.get('schema')!='matrix.bane.morse_pip_residual.v1':raise ValueError('unsupported Morse PIP residual')
        return cls(**{k:record[k] for k in ('exponent_orbits','coefficients','length_angstrom',
                                         'shifts_angstrom','symmetry_permutations')})
