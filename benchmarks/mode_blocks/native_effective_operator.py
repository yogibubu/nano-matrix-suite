"""Exact native virtual-path contractions for the fixed GDV Hamiltonian.

Use the same primitive tensor shifts as native dipole acquisition. Screening
and special GDV remainders remain those of GVPT2EffectiveOperator.
"""
from collections.abc import Mapping
import numpy as np
from numba import njit

from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.curvilinear_vpt2 import _compiled_operator_matrix_element,_operator_terms_by_changed_modes
from matrix_trinity.native_resonant_property import NativeResonantProperty,_product_groups,_field_value,_find,_valid_step
from matrix_trinity.reduced_resonant_transitions import PairReducedField


@njit(nogil=True)
def selected_leg_inverse(gap, excluded, numerator_magnitude, zero, tolerance):
    """One leg of the canonical symmetric second-order resolvent."""
    if excluded:
        return 0.0
    if abs(gap) <= tolerance:
        if numerator_magnitude > zero**2:
            raise ValueError('Unresolved native effective-Hamiltonian denominator')
        return 0.0
    return 1.0 / gap


@njit(nogil=True)
def second_native(a,b,data,resonant,zero,tolerance,memo):
    shift=b-a;counter=np.zeros(1,np.int64);value=0j
    for group in _product_groups(0,0,shift,data,memo):
        dr=data.shifts[group]
        if not _valid_step(a,dr):continue
        other=dr-shift;index=_find(0,other,data)
        if index<0:continue
        va=_field_value(0,a,dr,data,counter,1000000000,memo)
        vb=_field_value(0,b,other,data,counter,1000000000,memo)
        da=-np.dot(data.omega,dr.astype(np.float64));db=-np.dot(data.omega,other.astype(np.float64))
        magnitude=abs(va*vb)
        inverse=selected_leg_inverse(da,resonant[group] and abs(va)>=zero,magnitude,zero,tolerance)
        inverse+=selected_leg_inverse(db,resonant[index] and abs(vb)>=zero,magnitude,zero,tolerance)
        value+=.5*np.conjugate(va)*vb*inverse
    return value


@njit(nogil=True)
def quartic_diagonal_native(a,data,memo):
    return _field_value(1,a,np.zeros(len(a),np.int64),data,np.zeros(1,np.int64),1000000000,memo).real


@njit(nogil=True)
def quartic_expectation_indexed(state, f4, g2, scalar):
    """Exact diagonal q^4 and divergence-form p q q p contractions."""
    value=scalar
    for i in range(len(state)):
        ni=state[i]
        value+=f4[i,i,i,i]*(2*ni*ni+2*ni+1)/32
        value+=g2[i,i,i,i]*(.5*ni*ni+.5*ni+.75)/4
        for j in range(i+1,len(state)):
            product=(ni+.5)*(state[j]+.5)
            value+=f4[i,i,j,j]*product/4
            value+=(g2[i,i,j,j]+g2[j,j,i,i])*product/4
            value+=(g2[i,j,i,j]+g2[i,j,j,i]+g2[j,i,i,j]+g2[j,i,j,i])/16
    return value


class CubicProxy:
    def __init__(self,state,terms,index):self.state,self.terms,self.index=state,terms,index
    def get(self,target,default=0j):
        value=_compiled_operator_matrix_element(self.state,target,self.terms,self.index)
        return value if value else default


class LazyCubicCache(Mapping):
    """Fermi scalar lookups without retaining all virtual-state dictionaries."""
    def __init__(self,terms):self.terms=terms;self.index=_operator_terms_by_changed_modes(terms)
    def __contains__(self,key):return True
    def __getitem__(self,key):return CubicProxy(key,self.terms,self.index)
    def __iter__(self):return iter(())
    def __len__(self):return 0


class NativeEffectiveOperator(GVPT2EffectiveOperator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.policy not in {'gdv', 'gdv_legacy'}:
            raise ValueError('Native Hamiltonian requires a fixed GDV screening policy')
        n=len(self.frequencies)
        # Virtual second-order paths use only the cubic operator. Compiling
        # every normal-ordered quartic monomial here is unnecessary; the
        # diagonal is evaluated by exact indexed contractions below, and the
        # inherited DD path retains the complete supplied quartic tensors.
        zero4=np.zeros_like(self.f4)
        self.native=NativeResonantProperty(PairReducedField(self.frequencies,self.f3,zero4,self.g1,zero4,{}),
            np.zeros((1,n)),np.zeros((1,n,n)),np.zeros((1,n,n,n)),moment_cache_bytes=0)
        data=self.native.data;flags=np.zeros(len(data.shifts),bool)
        for first in range(int(data.offsets[0]),int(data.offsets[1]),16384):
            changes=data.shifts[first:min(first+16384,int(data.offsets[1]))]
            added=np.maximum(changes,0).sum(axis=1)
            removed=np.maximum(-changes,0).sum(axis=1)
            # GDV accepts only 1:2 patterns inside its declared window. Avoid
            # constructing reduced couplings for structurally excluded paths.
            gap=np.abs(changes@self.frequencies)
            roundoff=8*np.finfo(float).eps*len(self.frequencies)*(np.abs(changes)@np.abs(self.frequencies))
            eligible=(((added==1)&(removed==2))|((added==2)&(removed==1))) & (gap<=self.fermi_window+roundoff)
            for local in np.flatnonzero(eligible):
                shift=changes[local]
                a=tuple(map(int,np.maximum(-shift,0)));b=tuple(map(int,np.maximum(shift,0)))
                flags[first+local]=self.resonant_fermi(a,b,1.)
        self.resonant_groups=flags

    def diagonal(self,state):
        if state not in self.diagonal_cache:
            self.diagonal_cache[state]=(self.harmonic(state)+
                quartic_expectation_indexed(np.asarray(state,np.int64),self.f4,self.g2,self.field.pseudopotential_cm)+
                self.second_order(state,state).real)
        return self.diagonal_cache[state]

    def second_order(self,a,b):
        cache=self.workspace.setdefault('second_order',{})
        if (a,b) not in cache:
            if (b,a) in cache:return np.conjugate(cache[b,a])
            cache[a,b]=complex(second_native(np.asarray(a,np.int64),np.asarray(b,np.int64),self.native.data,
                self.resonant_groups,self.zero,self.denominator_tolerance,self.native._field_cache()))
        return cache[a,b]
