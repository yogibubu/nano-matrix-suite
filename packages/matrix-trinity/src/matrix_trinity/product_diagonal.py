"""Newton coefficients of a quadratic product-state energy diagonal.

A Hermitian cubic operator at second order and a quartic operator at first
order give an occupation-quadratic diagonal when exclusions are fixed and
symmetric under reversal of virtual shifts. This statement concerns the
unmixed diagonal, not resonant eigenvalues or transition moments. Callers
must verify the operator/exclusions and independent higher-quantum values.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class ProductDiagonalPolynomial:
    origin: float
    linear: np.ndarray
    same_mode: np.ndarray
    mixed: np.ndarray

    @classmethod
    def from_samples(cls, states, values):
        occupations=np.asarray(states)
        energies=np.asarray(values,float)
        if (occupations.ndim!=2 or energies.shape!=(len(occupations),)
                or not np.all(np.isfinite(occupations)) or not np.all(np.isfinite(energies))
                or np.any(occupations<0) or np.any(occupations!=np.floor(occupations))
                or np.any(occupations.sum(axis=1)>2)):
            raise ValueError('finite nonnegative integer product states through degree two required')
        n=occupations.shape[1]
        samples={tuple(map(int,s)):float(e) for s,e in zip(occupations,energies)}
        if len(samples)!=len(occupations):raise ValueError('duplicate diagonal samples')
        zero=(0,)*n
        if zero not in samples:raise ValueError('ground product diagonal is required')
        origin=samples[zero];linear=np.empty(n);same=np.full(n,np.nan);mixed=np.full((n,n),np.nan)
        unit=np.eye(n,dtype=int)
        for i in range(n):
            if tuple(unit[i]) not in samples:raise ValueError('every one-quantum diagonal is required')
            linear[i]=samples[tuple(unit[i])]-origin
        for i in range(n):
            double=tuple(2*unit[i])
            if double in samples:same[i]=samples[double]-origin-2*linear[i]
            mixed[i,i]=0.
        for i,j in combinations(range(n),2):
            pair=tuple(unit[i]+unit[j])
            if pair in samples:mixed[i,j]=mixed[j,i]=samples[pair]-origin-linear[i]-linear[j]
        return cls(origin,linear,same,mixed)

    def evaluate(self, state):
        state=np.asarray(state)
        if (state.shape!=self.linear.shape or not np.all(np.isfinite(state))
                or np.any(state<0) or np.any(state!=np.floor(state))):
            raise ValueError('matching nonnegative integer occupation required')
        active=np.flatnonzero(state);value=self.origin+float(state@self.linear)
        for i in active:
            if state[i]>=2:
                if not np.isfinite(self.same_mode[i]):raise ValueError('unacquired two-quantum diagonal needed')
                value+=state[i]*(state[i]-1)/2*self.same_mode[i]
        for i,j in combinations(active,2):
            if not np.isfinite(self.mixed[i,j]):raise ValueError('unacquired mixed diagonal needed')
            value+=state[i]*state[j]*self.mixed[i,j]
        return float(value)
