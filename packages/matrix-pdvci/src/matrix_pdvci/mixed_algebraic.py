"""Algebraic SAM operators with finite matrix coefficients for a DVR LAM block.

Only creation/annihilation coefficients are contracted for the SAMs. Finite
matrix products act on the retained LAM block. The reference Liouvillian
includes both SAM frequency combinations and LAM energy differences.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property,lru_cache
from itertools import product
from math import comb,factorial
from time import perf_counter
from types import MappingProxyType
import hashlib
import numpy as np
from scipy import sparse
from .algebraic import (BosonPolynomial,GradedBosonOperator,_state,
                        coordinate_terms,_forward,_retained_neighbors)


@dataclass(frozen=True)
class MatrixBosonPolynomial:
    sam_modes: int
    lam_dimension: int
    coefficients: object

    def __post_init__(self):
        if self.sam_modes<1 or self.lam_dimension<1:
            raise ValueError('positive SAM and LAM dimensions are required')
        checked={}
        for (a,b),value in self.coefficients.items():
            key=(_state(a,self.sam_modes),_state(b,self.sam_modes))
            value=np.array(value,dtype=complex,copy=True)
            if value.shape!=(self.lam_dimension,self.lam_dimension) or not np.all(np.isfinite(value)):
                raise ValueError('each SAM coefficient must be a finite square LAM matrix')
            if np.any(value!=0):
                value.flags.writeable=False;checked[key]=value
        object.__setattr__(self,'coefficients',MappingProxyType(checked))

    @property
    def nmodes(self):return self.sam_modes+1

    @classmethod
    def zero(cls,sam_modes,lam_dimension):return cls(sam_modes,lam_dimension,{})

    def _compatible(self,other):
        if (self.sam_modes,self.lam_dimension)!=(other.sam_modes,other.lam_dimension):
            raise ValueError('mixed operator dimensions differ')

    def __add__(self,other):
        self._compatible(other);out=dict(self.coefficients)
        for key,value in other.coefficients.items():out[key]=out.get(key,0)+value
        return MatrixBosonPolynomial(self.sam_modes,self.lam_dimension,out)

    def __sub__(self,other):return self+(-1.)*other

    def __rmul__(self,value):
        return MatrixBosonPolynomial(self.sam_modes,self.lam_dimension,{k:value*v for k,v in self.coefficients.items()})

    def adjoint(self):
        return MatrixBosonPolynomial(self.sam_modes,self.lam_dimension,{(b,a):v.conj().T for (a,b),v in self.coefficients.items()})

    def _assert_adjoint(self,sign=1):
        if hasattr(self.coefficients,'assert_adjoint'):
            self.coefficients.assert_adjoint(sign);return
        scale=max((float(np.max(abs(v))) for v in self.coefficients.values()),default=1.)
        error=max((float(np.max(abs(v-sign*self.coefficients.get((b,a),np.zeros_like(v)).conj().T)))
                   for (a,b),v in self.coefficients.items()),default=0.)
        if error>1e-10*max(1.,scale):raise ValueError('operator does not have the required adjoint symmetry')

    def __matmul__(self,other):
        self._compatible(other);out={}
        for (alpha,beta),left in self.coefficients.items():
            for (gamma,delta),right in other.coefficients.items():
                coefficient=left@right
                if not np.any(coefficient):continue
                active=[i for i in range(self.sam_modes) if min(beta[i],gamma[i])]
                for counts in product(*(range(min(beta[i],gamma[i])+1) for i in active)):
                    aa=[a+g for a,g in zip(alpha,gamma)];bb=[b+d for b,d in zip(beta,delta)];factor=1
                    for i,h in zip(active,counts):
                        aa[i]-=h;bb[i]-=h;factor*=comb(beta[i],h)*comb(gamma[i],h)*factorial(h)
                    key=(tuple(aa),tuple(bb));out[key]=out.get(key,0)+factor*coefficient
        return MatrixBosonPolynomial(self.sam_modes,self.lam_dimension,out)

    def commutator(self,other):
        # Matrix coefficients need not commute. Zero SAM contractions must
        # therefore be retained; they can generate degrees above four.
        self._compatible(other)
        # Scalar identities have empty finite support. Keeping that analytic
        # support avoids generating cancelling zero-contraction high-degree
        # terms merely because a scalar was stored as a dense DVR matrix.
        left=self._identity_factorized;right=other._identity_factorized
        if left[1] or right[1]:
            product=left[0].commutator(right[0]);out={};eye=np.eye(self.lam_dimension)
            for (a,b,s),value in product.coefficients.items():
                matrix=value if s else value[0,0]*eye
                out[a,b]=out.get((a,b),0)+matrix
            return MatrixBosonPolynomial(self.sam_modes,self.lam_dimension,out)
        if len(self.coefficients)*len(other.coefficients)>=64:
            from .matrix_contractions import matrix_commutator
            from .runtime import coefficient_memory_limit
            result=matrix_commutator(self,other,maximum_bytes=coefficient_memory_limit())
            if result is not None:return MatrixBosonPolynomial(self.sam_modes,self.lam_dimension,result)
        return self.commutator_reference(other)

    @cached_property
    def _identity_factorized(self):
        from .product_algebraic import ProductBosonPolynomial
        eye=np.eye(self.lam_dimension);coeff={};count=0
        for (a,b),value in self.coefficients.items():
            scalar=value[0,0]
            if np.array_equal(value,scalar*eye):
                coeff[a,b,()]=np.array([[scalar]]);count+=1
            else:coeff[a,b,(0,)]=value
        return ProductBosonPolynomial(self.sam_modes,(self.lam_dimension,),coeff),count

    def commutator_reference(self,other):return self@other-other@self

    @cached_property
    def _contraction_native(self):
        from .matrix_contractions import pack_matrix_coefficients
        return pack_matrix_coefficients(self)

    @cached_property
    def scalar_blocks(self):
        blocks={}
        for a in range(self.lam_dimension):
            for b in range(self.lam_dimension):
                coefficients={key:complex(value[a,b]) for key,value in self.coefficients.items() if value[a,b]!=0}
                if coefficients:blocks[a,b]=BosonPolynomial(self.sam_modes,coefficients)
        return blocks

    def connected_column(self,state,*,selection_bounds=None):
        state=_state(state,self.nmodes)
        if state[0]>=self.lam_dimension:raise ValueError('LAM state outside the retained DVR block')
        if not self.coefficients:return {}
        if len(self.coefficients)*self.lam_dimension**2>=64 and self._matrix_native is not None:
            from .boson_native import rectangular_matrix_coefficients
            index=self._connected_row_index(state[1:],selection_bounds)
            if index is None:return {}
            column=rectangular_matrix_coefficients(self,index.states,(state,),workers=1,row_index=index).tocoo()
            return {index.states[int(i)]:complex(v)for i,v in zip(column.row,column.data)if v!=0}
        column=self.connected_column_reference(state)
        if selection_bounds is not None:
            limits,frequencies,levels,ceiling=selection_bounds
            column={n:v for n,v in column.items()if (limits is None or all(q<=m for q,m in zip(n[1:],limits)))
                and (ceiling is None or np.dot(n[1:],frequencies)+levels[n[0]]-levels[0]<ceiling+1e-9)}
        return column

    @cached_property
    def _connected_row_index(self):
        from .boson_native import prepare_normal_rows
        # Positive placeholder coefficients enumerate the existing SAM
        # monomial support without cancelling any possible neighbor. Actual
        # amplitudes, including all cancellations, use the native matrix owner.
        support=BosonPolynomial(self.sam_modes,{key:1. for key in self.coefficients})
        @lru_cache(maxsize=8)
        def prepared(sam,bounds=None):
            targets=support.connected_column(sam)
            if not targets:return None
            if bounds is None:rows=tuple((a,*n)for n in targets for a in range(self.lam_dimension))
            else:
                limits,frequencies,levels,ceiling=bounds;levels=np.asarray(levels)-levels[0]
                rows=[]
                for n in targets:
                    if limits is not None and any(q>m for q,m in zip(n,limits)):continue
                    labels=range(self.lam_dimension)if ceiling is None else np.flatnonzero(levels+np.dot(n,frequencies)<ceiling+1e-9)
                    rows.extend((int(a),*n)for a in labels)
                rows=tuple(rows)
            if not rows:return None
            return prepare_normal_rows(rows,self.nmodes)
        return prepared

    def connected_column_reference(self,state):
        """Independent scalar-block column for unsupported sizes and controls."""
        state=_state(state,self.nmodes)
        lam,sam=state[0],state[1:]
        if lam>=self.lam_dimension:raise ValueError('LAM state outside the retained DVR block')
        out={}
        for a in range(self.lam_dimension):
            block=self.scalar_blocks.get((a,lam))
            if block is not None:
                for n,value in block.connected_column(sam).items():out[(a,*n)]=value
        return out

    @cached_property
    def _matrix_native(self):
        from .boson_native import grouped_matrix_polynomial
        return grouped_matrix_polynomial(self)

    @cached_property
    def _action_product(self):
        from .deferred_reference import matrix_action_product
        return matrix_action_product(self)

    def rectangular_matrix(self,rows,cols):
        rows,cols=tuple(rows),tuple(cols)
        if not rows or not cols:return sparse.csr_matrix((len(rows),len(cols)),dtype=complex)
        from .boson_native import rectangular_matrix_coefficients
        result=rectangular_matrix_coefficients(self,rows,cols)
        return self.rectangular_matrix_reference(rows,cols) if result is None else result

    def rectangular_matrix_reference(self,rows,cols):
        """Independent scalar-block evaluation for numerical controls."""
        rows,cols=tuple(rows),tuple(cols)
        if not rows or not cols:return sparse.csr_matrix((len(rows),len(cols)),dtype=complex)
        from .boson_native import rectangular_normal_matrix
        rowgroups={a:[] for a in range(self.lam_dimension)};colgroups={a:[] for a in range(self.lam_dimension)}
        for i,n in enumerate(rows):rowgroups[n[0]].append(i)
        for j,n in enumerate(cols):colgroups[n[0]].append(j)
        ii=[];jj=[];vv=[]
        for (a,b),block in self.scalar_blocks.items():
            r,c=rowgroups[a],colgroups[b]
            if not r or not c:continue
            localrows=tuple(rows[i][1:] for i in r);localcols=tuple(cols[j][1:] for j in c)
            matrix=rectangular_normal_matrix(block,localrows,localcols,workers=1)
            if matrix is None:
                index={n:i for i,n in enumerate(localrows)};ri=[];ci=[];values=[]
                for j,n in enumerate(localcols):
                    for m,v in block.connected_column(n).items():
                        if m in index:ri.append(index[m]);ci.append(j);values.append(v)
                matrix=sparse.coo_matrix((values,(ri,ci)),shape=(len(r),len(c)))
            matrix=matrix.tocoo()
            ii.extend(np.asarray(r)[matrix.row]);jj.extend(np.asarray(c)[matrix.col]);vv.extend(matrix.data)
        return sparse.csr_matrix((vv,(ii,jj)),shape=(len(rows),len(cols)),dtype=complex)

    def matrix(self,states):return self.rectangular_matrix(states,states)


def matrix_coordinate_terms(sam_modes,lam_dimension,terms):
    """Build ordered SAM words times LAM matrices; grades remain explicit."""
    out={}
    for coefficient,factors in terms:
        scalar=coordinate_terms(sam_modes,[(1.,factors)])
        for key,value in scalar.coefficients.items():out[key]=out.get(key,0)+value*np.asarray(coefficient)
    return MatrixBosonPolynomial(sam_modes,lam_dimension,out)


@dataclass(frozen=True)
class MixedVP2TDReference:
    frequencies_cm: tuple
    lam_energies_cm: tuple
    bare: GradedBosonOperator
    transformed: GradedBosonOperator
    generator_first: MatrixBosonPolynomial
    generator_second: MatrixBosonPolynomial
    properties: object
    resonance_window_cm: float
    preparation_seconds: float
    bare_properties: object
    variational_sam_modes: tuple = ()
    partition_name='sam-harmonic-lam-dvr-fixed'

    @property
    def state_dimension(self):return len(self.frequencies_cm)+1

    def energy_values(self,states):
        if not states:return np.empty(0)
        states=np.asarray(states,dtype=int)
        if np.any(states[:,0]>=len(self.lam_energies_cm)):raise ValueError('LAM state outside the retained DVR block')
        return (np.asarray(self.lam_energies_cm)[states[:,0]]+
                (states[:,1:]+.5)@np.asarray(self.frequencies_cm))

    @cached_property
    def partition_signature(self):
        digest=hashlib.sha256(b'sam-lam-matrix-v1')
        digest.update(repr((len(self.frequencies_cm),len(self.lam_energies_cm))).encode())
        digest.update(np.asarray(self.frequencies_cm,dtype='<f8').tobytes())
        digest.update(np.asarray(self.lam_energies_cm,dtype='<f8').tobytes())
        digest.update(np.asarray(self.resonance_window_cm,dtype='<f8').tobytes())
        if self.variational_sam_modes:
            digest.update(b'variational-sam-modes')
            digest.update(np.asarray(self.variational_sam_modes,dtype='<i8').tobytes())
        operators=[('h',self.bare),*sorted(self.bare_properties.items())]
        for name,graded in operators:
            digest.update(name.encode())
            for poly in graded.components:
                for key,value in sorted(poly.coefficients.items()):
                    digest.update(repr(key).encode());digest.update(value.astype('<c16').tobytes())
        return digest.hexdigest()

    @cached_property
    def _retained_closure_operators(self):
        # Exact diagonal terms cannot add a product to a resonance closure.
        # Avoid evaluating their columns again for every selected product.
        return tuple(poly for poly in (self.transformed.first,self.transformed.second)
            if any(a!=b or np.any(value-np.diag(np.diag(value)))for (a,b),value in poly.coefficients.items()))

    @cached_property
    def _strong_first_order_neighbors(self):
        @lru_cache(maxsize=8192)
        def column(state,threshold):
            return tuple(n for n,value in self.generator_first.connected_column(state).items()if abs(value)>=threshold)
        return column

    def resonance_closure(self,states,*,max_states=10000,allowed_states=None,first_order_mixing_threshold=None,coupling_tolerance_cm=0.,mixing_threshold=None):
        """Close retained polyads, optionally also strong saved-S1 couplings.

        The optional dimensionless criterion uses the ALREADY SAVED contact
        generator, not a new perturbative calculation or an energy window.
        A callable allowed_states bounds connected candidates without ever
        enumerating the external space. Promotion still uses the unchanged
        PDVCI internal counterterms and transition-property dressing.
        """
        if first_order_mixing_threshold is not None and (
                not np.isfinite(first_order_mixing_threshold) or first_order_mixing_threshold<=0):
            raise ValueError('first-order mixing threshold must be positive and finite')
        ordered=list(dict.fromkeys(_state(n,self.state_dimension) for n in states));seen=set(ordered)
        if not ordered or len(ordered)>max_states:raise ValueError('nonempty selected space within max_states is required')
        pos=0
        if callable(allowed_states):allowed=allowed_states
        else:
            domain=None if allowed_states is None else frozenset(_state(n,self.state_dimension) for n in allowed_states)
            allowed=(lambda state:True)if domain is None else domain.__contains__
        if not all(allowed(n)for n in seen):raise ValueError('initial states must belong to the finite resonance domain')
        while pos<len(ordered):
            neighbors=_retained_neighbors(self,self._retained_closure_operators,ordered[pos],coupling_tolerance_cm,mixing_threshold)
            if first_order_mixing_threshold is not None:
                neighbors.update(dict.fromkeys(self._strong_first_order_neighbors(ordered[pos],first_order_mixing_threshold)))
            for n in neighbors:
                if n not in seen and allowed(n):
                    if len(ordered)>=max_states:raise ValueError('resonance closure exceeds max_states')
                    seen.add(n);ordered.append(n)
            pos+=1
        return tuple(ordered)


def mixed_vp2td_reference(frequencies_cm,lam_energies_cm,first,second,*,properties=None,resonance_window_cm=1e-8,
                          variational_sam_modes=(),defer_properties=False,progress=None):
    started=perf_counter();w=np.asarray(tuple(frequencies_cm),float);e=np.asarray(tuple(lam_energies_cm),float)
    if w.ndim!=1 or not len(w) or np.any(w<=0) or not np.all(np.isfinite(w)):
        raise ValueError('positive finite SAM frequencies are required')
    if e.ndim!=1 or not len(e) or not np.all(np.isfinite(e)):
        raise ValueError('finite LAM reference energies are required')
    if not np.isfinite(resonance_window_cm) or resonance_window_cm<0:raise ValueError('invalid resonance window')
    active=tuple(sorted(set(map(int,variational_sam_modes))))
    if any(i<0 or i>=len(w) for i in active):raise ValueError('Variational SAM mode outside the reference')
    tuple(i for i in range(len(w)) if i not in active)
    if (first.sam_modes,first.lam_dimension)!=(len(w),len(e)):raise ValueError('reference and operator dimensions differ')
    first._compatible(second)
    first._assert_adjoint();second._assert_adjoint()
    # Rotations of DVR profiles can leave roundoff-sized asymmetries. Make
    # the exact input adjoint relation explicit before small-gap division.
    first=.5*(first+first.adjoint());second=.5*(second+second.adjoint())
    zeros=(0,)*len(w);identity=np.eye(len(e));coefficients={(zeros,zeros):np.diag(e)+.5*w.sum()*identity}
    for i,frequency in enumerate(w):
        unit=tuple(int(j==i) for j in range(len(w)));coefficients[unit,unit]=frequency*identity
    h0=MatrixBosonPolynomial(len(w),len(e),coefficients)
    def split(poly):
        return _mixed_resonance_split(poly,w,e,resonance_window_cm,active)
    r1,s1=split(first)
    if progress is not None:progress('first_generator',retained=len(r1.coefficients),generator=len(s1.coefficients))
    k2=second+r1.commutator(s1)+.5*(first-r1).commutator(s1)
    if progress is not None:progress('second_order_contractions',terms=len(k2.coefficients))
    k2._assert_adjoint();k2=.5*(k2+k2.adjoint())
    r2,s2=split(k2)
    bare=GradedBosonOperator(h0,first,second);transformed=GradedBosonOperator(h0,r1,r2)
    s1._assert_adjoint(-1);s2._assert_adjoint(-1)
    if defer_properties:
        from .algebraic import DeferredPropertyTransformations
        transformed_properties=DeferredPropertyTransformations(properties or {},s1,s2)
    else:transformed_properties=MappingProxyType({name:_forward(op,s1,s2) for name,op in (properties or {}).items()})
    return MixedVP2TDReference(tuple(w),tuple(e),bare,transformed,s1,s2,
        transformed_properties,float(resonance_window_cm),perf_counter()-started,
        MappingProxyType(dict(properties or {})),active)


def mixed_reference_from_dvr(frequencies_cm,lam_hamiltonian,first,second,*,
                             properties=None,lam_keep=None,resonance_window_cm=1e-8,
                             defer_properties=False):
    """Diagonalize a supplied DVR block and rotate every SAM coefficient.

    An optional LAM contraction is applied to H and all properties together.
    Return the reference and the common DVR-to-eigenstate transformation.
    """
    h=np.asarray(lam_hamiltonian,dtype=complex)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or not len(h) or not np.all(np.isfinite(h)):
        raise ValueError('a finite square DVR Hamiltonian is required')
    if np.max(abs(h-h.conj().T))>1e-10*max(1.,float(np.max(abs(h)))):
        raise ValueError('DVR Hamiltonian must be Hermitian')
    keep=len(h) if lam_keep is None else lam_keep
    if isinstance(keep,bool) or not isinstance(keep,(int,np.integer)) or not 1<=keep<=len(h):
        raise ValueError('LAM contraction dimension must lie within the supplied DVR block')
    from scipy.linalg import eigh
    e,u=eigh(h,subset_by_index=(0,keep-1))
    def rotate(poly):
        if poly.lam_dimension!=len(h):raise ValueError('SAM coefficients and DVR block differ')
        eye=np.eye(len(h))
        return MatrixBosonPolynomial(poly.sam_modes,keep,
            {key:(value[0,0]*np.eye(keep) if np.array_equal(value,value[0,0]*eye)
                  else u.conj().T@value@u) for key,value in poly.coefficients.items()})
    props={name:GradedBosonOperator(*(rotate(p) for p in graded.components))
           for name,graded in (properties or {}).items()}
    reference=mixed_vp2td_reference(frequencies_cm,e,rotate(first),rotate(second),
                                    properties=props,resonance_window_cm=resonance_window_cm,
                                    defer_properties=defer_properties)
    return reference,u


def vacuum_dressed_mixed_reference(frequencies_cm,lam_energies_cm,first,second,*,
                                    properties=None,resonance_window_cm=1e-8,
                                    defer_properties=False):
    """Dress the finite DVR block by the SAM-vacuum mean force exactly once.

    Inputs are the physical bare grades, not a previously truncated SAM
    normal form. The vacuum parts of both grades are promoted into the finite
    reference and subtracted before its contact transformation. Nonresonant
    SAM response remains algebraic; retained resonances are variational.
    This is an explicitly chosen reference resummation, not a globally valid
    variational continuation of a truncated perturbative Hamiltonian.
    """
    first._compatible(second)
    e=np.asarray(lam_energies_cm,float)
    if e.shape!=(first.lam_dimension,):raise ValueError('DVR energies and operator dimension differ')
    zero=(0,)*first.sam_modes;key=(zero,zero)
    v1=np.asarray(first.coefficients.get(key,np.zeros((len(e),len(e)))))
    v2=np.asarray(second.coefficients.get(key,np.zeros((len(e),len(e)))))
    c1=MatrixBosonPolynomial(first.sam_modes,len(e),{key:v1})
    c2=MatrixBosonPolynomial(first.sam_modes,len(e),{key:v2})
    ref,u=mixed_reference_from_dvr(frequencies_cm,np.diag(e)+v1+v2,first-c1,second-c2,
        properties=properties,resonance_window_cm=resonance_window_cm,
        defer_properties=defer_properties)
    defect=float(np.max(abs(u.conj().T@(np.diag(e)+v1+v2)@u-np.diag(ref.lam_energies_cm))))
    if defect>1e-8:raise ValueError('Vacuum-dressed DVR reference reconstruction failed')
    audit=dict(vacuum_reference_reconstruction_error_cm=defect,
        first_vacuum_counterterm_norm_cm=float(np.linalg.norm(v1)),
        second_vacuum_counterterm_norm_cm=float(np.linalg.norm(v2)),
        vacuum_terms_subtracted_exactly_once=True,
        input_frame='Bare physical Hamiltonian grades',
        SAM_treatment='Algebraic nonresonant response plus variational retained resonances',
        unrestricted_quartic_SAM_variation=False)
    return ref,u,audit


def _mixed_resonance_split(poly,frequencies,energies,window,active=()):
    retained={};generator={}
    passive=tuple(i for i in range(len(frequencies)) if i not in active)
    for (a,b),value in poly.coefficients.items():
        gaps=float(frequencies@np.subtract(a,b))+(energies[:,None]-energies[None,:])
        keep=(np.ones_like(gaps,dtype=bool) if active and all(a[i]==b[i] for i in passive)
              else abs(gaps)<=window)
        retained[a,b]=np.where(keep,value,0)
        generator[a,b]=np.divide(-value,gaps,out=np.zeros_like(value),where=~keep)
    return (MatrixBosonPolynomial(poly.sam_modes,poly.lam_dimension,retained),
            MatrixBosonPolynomial(poly.sam_modes,poly.lam_dimension,generator))


def update_mixed_second_grade(reference,second_increment,*,defer_properties=False):
    """Update an acquired H2 correction with fixed H0/H1 and exact counterterms.

    H2 enters the second-order normal form and S2 linearly. S1, the DVR frame,
    and existing first-order contractions are reused; changed properties are
    regenerated with the updated S2. No experimental information is used.
    This does not change the declared zeroth-order reference resummation.
    """
    from dataclasses import replace
    started=perf_counter()
    reference.bare.second._compatible(second_increment)
    second_increment._assert_adjoint()
    retained,generator=_mixed_resonance_split(second_increment,
        np.asarray(reference.frequencies_cm),np.asarray(reference.lam_energies_cm),
        reference.resonance_window_cm,reference.variational_sam_modes)
    bare=GradedBosonOperator(reference.bare.zero,reference.bare.first,
                            reference.bare.second+second_increment)
    normal=GradedBosonOperator(reference.transformed.zero,reference.transformed.first,
                              reference.transformed.second+retained)
    s2=reference.generator_second+generator;s2._assert_adjoint(-1)
    if defer_properties:
        from .algebraic import DeferredPropertyTransformations
        properties=DeferredPropertyTransformations(reference.bare_properties,reference.generator_first,s2)
    else:
        properties=MappingProxyType({name:_forward(op,reference.generator_first,s2)
            for name,op in reference.bare_properties.items()})
    return replace(reference,bare=bare,transformed=normal,generator_second=s2,
                   properties=properties,preparation_seconds=perf_counter()-started)

