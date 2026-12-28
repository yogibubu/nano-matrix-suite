"""Positive sampling proxy from acquired Fermi pole residues.

This guides sampling only. Every accepted background still receives the full
coherent native property calculation; no proxy value is emitted as a rate.
"""
import numpy as np
from continued_operators import energies


def fermi_residues(result):
    states=np.asarray(result.states);w=np.asarray(result.frequencies_cm);ch=w>2800
    unit=np.flatnonzero((states.sum(1)==1)&((states*w).sum(1)>2800));terms={}
    for block in result.blocks:
        ix=np.asarray(block['indices'])
        if not np.intersect1d(ix,unit).size:continue
        H=np.asarray(block['hamiltonian_cm'])
        for i,j in zip(*np.nonzero(np.triu(H!=0,1))):
            left=states[ix[i]];right=states[ix[j]];shift=right-left
            changed=np.flatnonzero(shift[ch])
            if len(changed)!=1:continue
            mode=np.flatnonzero(ch)[changed[0]]
            if abs(shift[mode])!=1:continue
            source=left
            if shift[mode]>0:shift=-shift;source=right
            if np.any(shift[~ch]<0) or shift[~ch].sum()!=2:continue
            factor=float(source[mode])
            for k in np.flatnonzero(shift>0):
                for step in range(1,int(shift[k])+1):factor*=source[k]+step
            coefficient=float(np.real(H[i,j]))/np.sqrt(factor)
            key=tuple(shift);gap=float(shift@w)
            if abs(gap)<=1e-6:raise ValueError('exact Fermi denominator requires an explicit resonant treatment')
            if key in terms:np.testing.assert_allclose(terms[key][2],coefficient,rtol=1e-7,atol=1e-9)
            else:terms[key]=(int(mode),shift.copy(),coefficient,gap)
    return list(terms.values())


def hot_proxy(n,linear,quadratic,continuation,first,frequencies,terms,energy):
    n=np.asarray(n);ch=np.flatnonzero(np.asarray(frequencies)>2800);positions={int(k):i for i,k in enumerate(ch)}
    amplitude=np.ones((len(n),len(ch)))
    for mode,shift,coefficient,gap in terms:
        plus=np.ones(len(n));minus=np.ones(len(n))
        for k in np.flatnonzero(shift>0):
            for step in range(1,int(shift[k])+1):plus*=n[:,k]+step
            for step in range(int(shift[k])):minus*=np.maximum(n[:,k]-step,0)
        amplitude[:,positions[mode]]+=.5*(coefficient/gap)**2*(minus-n[:,mode]*plus)
    lower=energies(n,linear,quadratic,continuation);power=np.zeros(len(n))
    strengths=np.sum(np.asarray(first)[:,ch]**2,axis=0)/2.
    for j,k in enumerate(ch):
        upper=n.copy();upper[:,k]+=1;gap=energies(upper,linear,quadratic,continuation)-lower
        shell=.1+np.exp(-.5*((lower+gap-energy)/200.)**2)
        power+=strengths[j]*(n[:,k]+1)*amplitude[:,j]**2*gap**4*shell
    return np.maximum(power,np.max(power)*1e-14)
