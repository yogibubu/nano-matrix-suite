"""Retained-polyad adapter to the existing canonical perturbative owners.

All virtual paths through two H1 insertions and one H2 are kept. Only
normal-polynomial connected columns are stored; no oscillator cutoff, new
selection algorithm or variational full-space solution is introduced.
"""
from dataclasses import dataclass
from itertools import combinations_with_replacement, permutations
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, kron
from .normal_rovib import NormalRovibOperators, _occupations
from .occupation_operators import OccupationTransitionOperator


def point_map_contact_generators(second_map,third_map,*,coordinate_id):
    """Half-density Lie generators of q_C=f(q_R) with unit linear tangent.

    f=q+lambda*a+lambda^2*b, a=A2:qq/2, b=A3:qqq/6.
    S1=a.d+div(a)/2 and S2=c.d+div(c)/2, c=b-(a.d)a/2.
    These are coordinate transport, not fitted spectroscopic interactions.
    """
    from .occupation_operators import ladder_polynomial_from_qp
    a2,a3=np.asarray(second_map),np.asarray(third_map)
    n=a2.shape[0] if a2.ndim==3 else 0
    if (a2.shape!=(n,n,n) or not n or a3.shape!=(n,n,n,n)
            or not np.isrealobj(a2) or not np.isrealobj(a3)
            or not np.all(np.isfinite(a2)) or not np.all(np.isfinite(a3))):
        raise ValueError('finite ordinary second/third point-map derivatives required')
    fields=(a2/2,a3/6-.25*np.einsum('ajk,ial->ijkl',a2,a2))
    result=[]
    for degree,field in zip((2,3),fields):
        terms=[]
        for axis in range(n):
            for ids in combinations_with_replacement(range(n),degree):
                value=sum(field[(axis,)+p] for p in set(permutations(ids)))
                if value==0:continue
                word=tuple(('q',i) for i in ids)
                terms.extend(((.5j*value,word+(('p',axis),)),
                              (.5j*value,(('p',axis),)+word)))
        result.append(ladder_polynomial_from_qp(n,terms,coordinate_id=coordinate_id))
    return tuple(result)


def retained_coordinate_unitary(first_projected,second_projected,first_squared_projected,
        first_to_selected,rectilinear_first,curvilinear_first):
    """Project the same coordinate unitary between canonical wave images.

    U_eff=Omega_R^dagger U_coordinate Omega_C. Intermediate occupation
    shifts in S1^2 must be contracted BEFORE projecting onto the small P.
    The two first-wave tables and S1 columns use the same union ordering.
    No internal resonance denominator is divided.
    """
    a,b,aa,s,x,y=map(np.asarray,(first_projected,second_projected,first_squared_projected,
                                first_to_selected,rectilinear_first,curvilinear_first))
    n=a.shape[0] if a.ndim==2 else 0
    if (not n or any(z.shape!=(n,n) for z in (a,b,aa)) or s.ndim!=2
            or s.shape[1]!=n or x.shape!=s.shape or y.shape!=s.shape
            or any(not np.all(np.isfinite(z)) for z in (a,b,aa,s,x,y))):
        raise ValueError('compatible finite selected generators and common first-wave columns required')
    second=(b+.5*aa+x.conj().T@s-s.conj().T@y+x.conj().T@y
            -.5*x.conj().T@x-.5*y.conj().T@y)
    return np.eye(n),a,second


def reduce_retained_taylor_orders(lower_orders,upper_orders,moment_orders,
        lower_blocks,upper_blocks,*,gap_tolerance_cm=.01):
    """Existing canonical contact applied INSIDE a fixed small retained P.

    Only declared resonant subblocks are diagonalized downstream. Other
    internal P couplings are dressed to order two, not resummed. P never grows.
    """
    from matrix_pdvci.effective import (CanonicalWaveOperator,canonical_wave_operator,
                                       second_order_transition_property_orders)
    waves=[];hamiltonians=[]
    for orders,blocks in zip((lower_orders,upper_orders),(lower_blocks,upper_blocks)):
        h=tuple(np.asarray(o) for o in orders);size=len(h[0])
        blocks=tuple(tuple(block) for block in blocks)
        if sorted(i for block in blocks for i in block)!=list(range(size)):
            raise ValueError('disjoint internal contact blocks must cover the unchanged P')
        energy=np.diag(h[0]).real
        if np.max(abs(h[0]-np.diag(energy)),initial=0)>1e-8:
            raise ValueError('internal contact requires the declared diagonal harmonic/rotor reference')
        endpoint=[];out=[np.zeros_like(h[0],dtype=complex) for _ in range(3)]
        for block in blocks:
            pp=np.array(block,int);qq=np.setdiff1d(np.arange(size),pp)
            den=energy[pp][None]-energy[qq,None]
            if np.min(abs(den),initial=np.inf)<=gap_tolerance_cm:
                raise ValueError('internal contact pole: revise the declared small resonance partition')
            wave=canonical_wave_operator(h[0]+h[1],pp,qq,denominator_floor=gap_tolerance_cm)
            wave=CanonicalWaveOperator(wave.selected,wave.external,wave.first,
                                      wave.second+h[2][np.ix_(qq,pp)]/den)
            hd=second_order_transition_property_orders(h,wave,wave)
            for target,value in zip(out,hd):target[np.ix_(pp,pp)]=value
            endpoint.append(wave)
        waves.append(endpoint);hamiltonians.append(tuple(out))
    moments=[np.zeros_like(moment_orders[0],dtype=complex) for _ in range(3)]
    for left in waves[0]:
        for right in waves[1]:
            transformed=second_order_transition_property_orders(moment_orders,left,right)
            for target,value in zip(moments,transformed):
                target[np.ix_(left.selected,right.selected)]=value
    return (*hamiltonians,tuple(moments))


@dataclass(frozen=True)
class PolyadTaylorDipoleOrders:
    moment_orders: tuple
    lower_hamiltonian_orders_cm: tuple
    upper_hamiltonian_orders_cm: tuple
    occupations: tuple
    lower_selected: tuple
    upper_selected: tuple
    first_mixing: tuple
    second_mixing: tuple
    endpoint_waves: tuple = ()
    endpoint_rotations: tuple = ()


def _transitions(polynomials, states, budget):
    owner=OccupationTransitionOperator(polynomials,units='caller-owned')
    # Reuse its exact coherent shift contraction, with bounded batches.
    for start in range(0,len(states),16):
        value=owner.transitions(np.asarray(states[start:start+16],np.int64),
            maximum_channels=1000000,maximum_dense_bytes=budget)
        yield start,value


def polyad_taylor_dipole_orders(operators, lower_states, upper_states,
        lower_angular, upper_angular, direction_cosines, *,
        gap_tolerance_cm=.01, maximum_states=50000,
        maximum_bytes=4*1024**3, progress=None,
        reference_linear_potential=None, reference_curvature_correction=None):
    """Explicit second-order Taylor H and dipole for two retained polyads.

    Internal denominators are excluded, not floored. Endpoint angular
    matrices share the supplied direction-cosine convention. Returned
    operators are in retained product bases, before polyad diagonalization.
    """
    from matrix_pdvci.effective import (CanonicalWaveOperator,
        canonical_wave_operator, second_order_transition_property_orders)
    if not isinstance(operators,NormalRovibOperators):
        raise TypeError('bare NormalRovibOperators required')
    n=len(operators.frequencies_cm)
    lower=_occupations(lower_states,n);upper=_occupations(upper_states,n)
    angular=tuple(np.asarray(a,complex) for a in (lower_angular,upper_angular))
    for a in angular:
        if a.ndim!=3 or a.shape[0]!=3 or a.shape[1]!=a.shape[2] or not np.allclose(a,a.conj().swapaxes(-1,-2)):
            raise ValueError('three Hermitian angular matrices required')
    nl,nu=(a.shape[1] for a in angular)
    phi=np.asarray(direction_cosines,complex)
    if phi.shape!=(3,nl,nu):raise ValueError('incompatible endpoint direction cosines')
    if not np.isfinite(gap_tolerance_cm) or gap_tolerance_cm<=0:
        raise ValueError('positive denominator tolerance required')
    # Explicit force-retained reference terms belong to the perturbation
    # grades, not to the polynomial-degree labels H30 and H40 themselves.
    h_first=operators.h30 if reference_linear_potential is None else operators.h30+reference_linear_potential
    h_second=operators.h40 if reference_curvature_correction is None else operators.h40+reference_curvature_correction
    first=(h_first,*operators.c21,*operators.rotational_orders[1])
    second=(h_second,*operators.c31_bare,*operators.rotational_orders[2])
    parents=tuple(sorted(set(lower)|set(upper)))
    def neighbors(polys,states):
        out=set()
        for _,t in _transitions(polys,states,maximum_bytes):
            out.update(map(tuple,t.final_occupations))
            if len(out)>maximum_states:raise MemoryError('Taylor closure exceeds frozen state budget')
        return out
    one=tuple(sorted(set(parents)|neighbors(first,parents)))
    if progress is not None:progress('first-connected occupations',len(one))
    states=tuple(sorted(set(one)|neighbors(first,one)|neighbors(second,parents)))
    if len(states)>maximum_states:raise MemoryError('Taylor closure exceeds frozen state budget')
    if progress is not None:progress('complete finite Taylor closure',len(states))
    count=len(states);index={s:i for i,s in enumerate(states)}
    # Only columns touched by a wave image through this perturbative order
    # are needed. Every omitted Q2--Q2 element multiplies order >= 3.
    np.array([index[s] for s in one])
    def project(polys,columns=one):
        rr=[];cc=[];values=[[] for _ in polys]
        for start,t in _transitions(polys,columns,maximum_bytes):
            for col,target,amps in zip(t.initial_rows,t.final_occupations,t.amplitudes):
                row=index.get(tuple(target))
                if row is None:continue
                rr.append(row);cc.append(index[columns[start+col]])
                for k,value in enumerate(amps):values[k].append(value)
        result=[]
        mask=np.zeros(count);mask[[index[s] for s in columns]]=1
        projector=diags(mask)
        for vals in values:
            a=coo_matrix((vals,(rr,cc)),shape=(count,count)).tocsr()
            a=a+a.conj().T-projector@a@projector
            a.eliminate_zeros();result.append(a)
        return tuple(result)
    h1=project(first);h2=project(second,parents)
    if progress is not None:progress('sparse Hamiltonian blocks projected',len(states))
    energies=(np.asarray(states)+.5)@operators.frequencies_cm
    waves=[];horders=[];selected=[];rotations=[];norm1=[];norm2=[]
    for a,parents_j in zip(angular,(lower,upper)):
        nr=a.shape[1]
        rot0=np.array([next(iter(p.terms.values()),0) for p in operators.rotational_orders[0]]).reshape(3,3)
        er,u=np.linalg.eigh(np.einsum('ab,akm,bml->kl',rot0,a,a))
        aj=np.einsum('ik,akl,lj->aij',u.conj().T,a,u)
        def assemble(matrices):
            result=kron(matrices[0],np.eye(nr),format='csr')
            for k in range(3):result+=kron(matrices[1+k],aj[k],format='csr')
            for k in range(3):
                for l in range(3):result+=kron(matrices[4+3*k+l],aj[k]@aj[l],format='csr')
            return result
        v1=assemble(h1);v2=assemble(h2)
        if np.max(abs(v1.diagonal()),initial=0)>1e-8:
            raise ValueError('nonzero H1 diagonal requires an explicit reference partition')
        e0=(energies[:,None]+er).reshape(-1);h0=diags(e0)
        p=np.array([nr*index[s]+j for s in parents_j for j in range(nr)],int)
        q=np.setdiff1d(np.arange(count*nr),p)
        den=e0[p][None,:]-e0[q,None]
        # A vanishing numerator does not justify an unresolved second path.
        if np.min(abs(den),initial=np.inf)<=gap_tolerance_cm:
            raise ValueError('external Taylor pole: retain its complete vibrational parent')
        if 16*(count*nr*len(p)*12)>maximum_bytes:
            raise MemoryError('canonical endpoint waves exceed frozen memory budget')
        wave=canonical_wave_operator(h0+v1,p,q,denominator_floor=gap_tolerance_cm)
        wave=CanonicalWaveOperator(wave.selected,wave.external,wave.first,
            wave.second+v2[np.ix_(q,p)].toarray()/den)
        horders.append(second_order_transition_property_orders((h0,v1,v2),wave,wave))
        norm1.append(float(np.linalg.norm(wave.first,2)))
        norm2.append(float(np.linalg.norm(wave.second,2)))
        waves.append(wave);selected.append(tuple(p));rotations.append(u)
    phij=np.einsum('ik,akl,lj->aij',rotations[0].conj().T,phi,rotations[1])
    ds=[]
    for polys in operators.dipole_orders:
        matrices=project(polys)
        ds.append(sum((kron(m,phij[a],format='csr') for a,m in enumerate(matrices)),
                      csr_matrix((count*nl,count*nu),dtype=complex)))
    moments=second_order_transition_property_orders(tuple(ds),waves[0],waves[1])
    return PolyadTaylorDipoleOrders(moments,*horders,states,*selected,tuple(norm1),tuple(norm2),
                                   tuple(waves),tuple(rotations))
