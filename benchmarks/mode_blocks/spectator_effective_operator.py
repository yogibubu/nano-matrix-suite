"""Exact spectator reuse of the fixed-mask cubic contact-transformation operator.

The fixed reversal-symmetric virtual partition gives a quartic operator.
After the ladder factor is divided out, distance-four elements are constant
and distance-two elements are affine in occupations. Numerical amplitude-cutoff
exceptions are evaluated explicitly with the original virtual-path rule.
"""
import numpy as np
from numba import njit
from native_effective_operator import NativeEffectiveOperator,second_native,selected_leg_inverse
from native_diagonal_remainder import threshold_sensitive_groups
from cubic_shift_join import cubic_product_groups
from matrix_trinity.native_resonant_property import _find,_valid_step,_field_value


@njit(nogil=True)
def partition_virtual_pairs(shift,data,resonant,sensitive,tolerance,memo):
    groups=cubic_product_groups(shift,data,memo)
    fixed=np.empty((len(groups),2),np.int64);exceptional=np.empty_like(fixed);nf=0;ne=0
    for group in groups:
        other=data.shifts[group]-shift;index=_find(0,other,data)
        if index<0:continue
        da=-np.dot(data.omega,data.shifts[group].astype(np.float64));db=-np.dot(data.omega,other.astype(np.float64))
        if (resonant[group] and not sensitive[group]) and (resonant[index] and not sensitive[index]):continue
        if (resonant[group] and sensitive[group]) or (resonant[index] and sensitive[index]) or abs(da)<=tolerance or abs(db)<=tolerance:
            exceptional[ne,0]=group;exceptional[ne,1]=index;ne+=1
        else:
            fixed[nf,0]=group;fixed[nf,1]=index;nf+=1
    return fixed[:nf].copy(),exceptional[:ne].copy()


@njit(nogil=True)
def virtual_pair_sum(a,shift,pairs,data,resonant,zero,tolerance,memo,exceptions):
    b=a+shift;counter=np.zeros(1,np.int64);value=0j
    for row in range(len(pairs)):
        group,index=pairs[row];dr=data.shifts[group];other=data.shifts[index]
        if not _valid_step(a,dr):continue
        va=_field_value(0,a,dr,data,counter,1000000000,memo)
        vb=_field_value(0,b,other,data,counter,1000000000,memo)
        da=-np.dot(data.omega,dr.astype(np.float64));db=-np.dot(data.omega,other.astype(np.float64))
        magnitude=abs(va*vb)
        left=resonant[group] and (not exceptions or abs(va)>=zero)
        right=resonant[index] and (not exceptions or abs(vb)>=zero)
        inverse=selected_leg_inverse(da,left,magnitude,zero,tolerance)
        inverse+=selected_leg_inverse(db,right,magnitude,zero,tolerance)
        value+=.5*np.conjugate(va)*vb*inverse
    return value


@njit(cache=True)
def ladder_factor(a,shift):
    value=1.
    for n,change in zip(a,shift):
        for k in range(int(max(change,0))):value*=n+k+1
        for k in range(int(max(-change,0))):value*=n-k
    return np.sqrt(value)


@njit(nogil=True)
def fixed_spectator_coefficients(base,shift,pairs,data,memo,resonant):
    """Exact affine samples, updating only modes present in each path.

    A cubic group with a one-quantum shift can contain spectator powers;
    inspect every primitive term, not only its net shift. This retains those
    modes as well as all force/metric contributions and cancellation paths.
    """
    origin=0j;linear=np.zeros(len(base),np.complex128)
    counter=np.zeros(1,np.int64);ladder=ladder_factor(base,shift)
    for row in range(len(pairs)):
        group,index=pairs[row];dr=data.shifts[group];other=data.shifts[index]
        da=-np.dot(data.omega,dr.astype(np.float64));db=-np.dot(data.omega,other.astype(np.float64))
        factor=.5*((0.0 if resonant[group] else 1/da)+(0.0 if resonant[index] else 1/db))
        value=0j
        if _valid_step(base,dr):
            va=_field_value(0,base,dr,data,counter,1000000000,memo)
            vb=_field_value(0,base+shift,other,data,counter,1000000000,memo)
            value=np.conjugate(va)*vb*factor/ladder
        origin+=value
        active=np.zeros(len(base),np.bool_)
        for selected in (group,index):
            for term in range(data.terms[selected],data.terms[selected+1]):
                for k in range(data.modes.shape[1]):
                    mode=data.modes[term,k]
                    if mode<0:break
                    active[mode]=True
        # Include the normalization support explicitly.
        for mode in range(len(base)):
            if shift[mode]:active[mode]=True
        for mode in range(len(base)):
            if not active[mode]:continue
            state=base.copy();state[mode]+=1
            sample=0j
            if _valid_step(state,dr):
                va=_field_value(0,state,dr,data,counter,1000000000,memo)
                vb=_field_value(0,state+shift,other,data,counter,1000000000,memo)
                sample=np.conjugate(va)*vb*factor/ladder_factor(state,shift)
            linear[mode]+=sample-value
    return origin,linear


class SpectatorEffectiveOperator(NativeEffectiveOperator):
    """Retain the native diagonal and exact occupation-dependent cutoff remainder."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.spectator_patterns={};self.sensitive_groups=None
        self.spectator_statistics=dict(patterns=0,direct_verifications=0,maximum_check_error_cm=0.,reused_pairs=0)

    def second_order(self,a,b):
        if a==b:return super().second_order(a,b)
        shift=np.subtract(b,a);distance=int(np.abs(shift).sum())
        if distance not in (2,4):return super().second_order(a,b)
        # One orientation per Hermitian pair of changes.
        if shift[np.flatnonzero(shift)[0]]<0:return np.conjugate(self.second_order(b,a))
        data=self.native.data;memo=self.native._field_cache();key=tuple(map(int,shift))
        if self.sensitive_groups is None:
            groups,_=threshold_sensitive_groups(self);self.sensitive_groups=np.zeros(len(data.shifts),bool);self.sensitive_groups[groups]=True
        if key not in self.spectator_patterns:
            fixed,exceptional=partition_virtual_pairs(shift,data,self.resonant_groups,self.sensitive_groups,self.denominator_tolerance,memo)
            base=np.maximum(-shift,0)
            if distance==2:
                origin,linear=fixed_spectator_coefficients(base,shift,fixed,data,memo,self.resonant_groups)
            else:
                origin=virtual_pair_sum(base,shift,fixed,data,self.resonant_groups,self.zero,self.denominator_tolerance,memo,False)/ladder_factor(base,shift)
                linear=np.zeros(len(base),complex)
            self.spectator_patterns[key]=(base,origin,linear,exceptional)
            self.spectator_statistics['patterns']+=1
            check=True
        else:check=False
        base,origin,linear,exceptional=self.spectator_patterns[key];state=np.asarray(a,np.int64)
        value=(origin+np.dot(state-base,linear))*ladder_factor(state,shift)
        value+=virtual_pair_sum(state,shift,exceptional,data,self.resonant_groups,self.zero,self.denominator_tolerance,memo,True)
        if check:
            direct=second_native(state,np.asarray(b,np.int64),data,self.resonant_groups,self.zero,self.denominator_tolerance,memo)
            error=float(abs(value-direct));self.spectator_statistics['direct_verifications']+=1
            self.spectator_statistics['maximum_check_error_cm']=max(self.spectator_statistics['maximum_check_error_cm'],error)
            if error>1e-7:raise ValueError('Spectator reconstruction failed direct verification: '+str(error))
        else:self.spectator_statistics['reused_pairs']+=1
        return complex(value)
