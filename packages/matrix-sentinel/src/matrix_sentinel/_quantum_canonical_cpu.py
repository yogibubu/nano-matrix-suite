"""Compiled independent canonical batches; exact effective X/Y reweighting."""
import numpy as np
from numba import njit,prange


@njit(cache=True,parallel=True)
def canonical_batches(nu,x,a,beta,cutoff,samples,batches,seed,keys,coefficients):
    out = np.zeros((batches,len(beta),3))
    extrema = np.zeros((batches,len(beta),2))
    for task in prange(batches*len(beta)):
        b,t = task//len(beta),task%len(beta)
        np.random.seed((seed+104729*b+15485863*t)%4294967295)
        active_ids = np.empty(len(nu),np.int64)
        state = np.zeros(len(nu),np.int64)
        for draw in range(samples):
            total,active,energy,envelope = 0,0,0.,0.
            for i in range(len(nu)):
                ni = int(-np.log(max(np.random.random(),1e-300))/(beta[t]*a[i]))
                state[i] = ni; total += ni
                if ni:
                    active_ids[active] = i; active += 1
                    envelope += a[i]*ni
                    energy += nu[i]*ni+x[i,i]*ni*(ni-1)
            if total > cutoff:
                continue
            for j in range(active):
                i = active_ids[j]
                for k in range(j):
                    l = active_ids[k]
                    energy += x[i,l]*state[i]*state[l]
            for k in range(len(coefficients)):
                i,j,l = keys[k]
                energy += coefficients[k]*state[i]*(state[j]-int(i==j))*(state[l]-int(i==l)-int(j==l))
            remainder = energy-envelope
            extrema[b,t,0] = max(extrema[b,t,0],-remainder)
            w = np.exp(-beta[t]*remainder)
            extrema[b,t,1] = max(extrema[b,t,1],w)
            for order in range(3):
                out[b,t,order] += w
                w *= energy
    return out,extrema
