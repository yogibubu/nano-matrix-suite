"""Algebraic SAMs with factorized accurate finite one-mode coefficients.

Finite matrices cover only the participating local modes. Neither reference
construction nor projection forms the product of all local-mode spaces.
"""
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from math import comb,factorial,prod
from time import perf_counter
from types import MappingProxyType
import hashlib
import numpy as np
from scipy import sparse
from .algebraic import BosonPolynomial,GradedBosonOperator,coordinate_terms,_state,_forward,_retained_neighbors


def _embed(matrix,support,union,dimensions):
    if support==union:return matrix
    missing=tuple(i for i in union if i not in support);order=support+missing
    extra=prod(int(dimensions[i]) for i in missing)
    values=np.kron(matrix,np.eye(extra))
    dims=tuple(dimensions[i] for i in order);axes=[order.index(i) for i in union]
    return values.reshape(dims+dims).transpose(axes+[i+len(order) for i in axes]).reshape(prod(map(int,dims)),-1)


@dataclass(frozen=True)
class ProductBosonPolynomial:
    sam_modes: int
    finite_dimensions: tuple
    coefficients: object

    def __post_init__(self):
        dims=tuple(map(int,self.finite_dimensions))
        if isinstance(self.sam_modes,bool) or not isinstance(self.sam_modes,int) or self.sam_modes<0 or not dims or any(d<1 for d in dims):raise ValueError('nonnegative SAM count and positive finite dimensions required')
        checked={}
        for (a,b,support),value in self.coefficients.items():
            support=tuple(support)
            if tuple(sorted(set(support)))!=support or any(i<0 or i>=len(dims) for i in support):raise ValueError('ordered distinct local support required')
            size=prod(int(dims[i]) for i in support);matrix=np.array(value,complex,copy=True)
            if matrix.shape!=(size,size) or not np.all(np.isfinite(matrix)):raise ValueError('coefficient matrix differs from its active local support')
            if np.any(matrix):
                matrix.flags.writeable=False;checked[_state(a,self.sam_modes),_state(b,self.sam_modes),support]=matrix
        object.__setattr__(self,'finite_dimensions',dims);object.__setattr__(self,'coefficients',MappingProxyType(checked))

    @property
    def finite_modes(self):return len(self.finite_dimensions)
    @property
    def nmodes(self):return self.sam_modes+self.finite_modes
    @classmethod
    def zero(cls,sam_modes,dimensions):return cls(sam_modes,dimensions,{})
    def _compatible(self,other):
        if (self.sam_modes,self.finite_dimensions)!=(other.sam_modes,other.finite_dimensions):raise ValueError('incompatible local/SAM operators')
    def __add__(self,other):
        self._compatible(other);out=dict(self.coefficients)
        for k,v in other.coefficients.items():out[k]=out.get(k,0)+v
        return ProductBosonPolynomial(self.sam_modes,self.finite_dimensions,out)
    def __rmul__(self,x):return ProductBosonPolynomial(self.sam_modes,self.finite_dimensions,{k:x*v for k,v in self.coefficients.items()})
    def __sub__(self,other):return self+(-1)*other
    def adjoint(self):return ProductBosonPolynomial(self.sam_modes,self.finite_dimensions,{(b,a,s):v.conj().T for (a,b,s),v in self.coefficients.items()})
    def _assert_adjoint(self,sign=1):
        if hasattr(self.coefficients,'assert_adjoint'):
            self.coefficients.assert_adjoint(sign);return
        scale=max((float(abs(v).max()) for v in self.coefficients.values()),default=1.)
        error=max((float(abs(v-sign*self.coefficients.get((b,a,s),np.zeros_like(v)).conj().T).max()) for (a,b,s),v in self.coefficients.items()),default=0.)
        if error>1e-10*max(1,scale):raise ValueError('local/SAM operator has incorrect adjoint symmetry')

    def _multiply(self,other,commutator=False,indexed=True):
        self._compatible(other);out={};cache={}
        def expanded(matrix,support,union):
            key=(id(matrix),support,union)
            if key not in cache:cache[key]=_embed(matrix,support,union,self.finite_dimensions)
            return cache[key]
        def accumulate(alpha,beta,gamma,delta,coefficient,support):
            active=[i for i in range(self.sam_modes) if min(beta[i],gamma[i])]
            for counts in product(*(range(min(beta[i],gamma[i])+1) for i in active)):
                a=[x+y for x,y in zip(alpha,gamma)];b=[x+y for x,y in zip(beta,delta)];factor=1
                for i,h in zip(active,counts):
                    a[i]-=h;b[i]-=h;factor*=comb(beta[i],h)*comb(gamma[i],h)*factorial(h)
                key=(tuple(a),tuple(b),support);out[key]=out.get(key,0)+factor*coefficient
        left_terms=tuple(self.coefficients.items());right_terms=tuple(other.coefficients.items())
        if commutator and indexed:
            from .contraction_index import contraction_pairs
            pairs=contraction_pairs(self.coefficients,other.coefficients,finite_support=True)
        else:pairs=product(range(len(left_terms)),range(len(right_terms)))
        for i,j in pairs:
                (a,b,s),left=left_terms[i];(g,d,t),right=right_terms[j]
                if commutator and not set(s).intersection(t) and not any((b[i] and g[i]) or (d[i] and a[i]) for i in range(self.sam_modes)):continue
                union=tuple(sorted(set(s)|set(t)));l=expanded(left,s,union);r=expanded(right,t,union)
                accumulate(a,b,g,d,l@r,union)
                if commutator:accumulate(g,d,a,b,-r@l,union)
        return ProductBosonPolynomial(self.sam_modes,self.finite_dimensions,out)
    def __matmul__(self,other):return self._multiply(other)
    def commutator(self,other):
        self._compatible(other)
        if len(self.coefficients)*len(other.coefficients)>=64:
            from .matrix_contractions import matrix_commutator
            from .runtime import coefficient_memory_limit
            result=matrix_commutator(self,other,maximum_bytes=coefficient_memory_limit())
            if result is not None:return ProductBosonPolynomial(self.sam_modes,self.finite_dimensions,result)
        return self._multiply(other,True)
    def commutator_reference(self,other):return self._multiply(other,True,False)

    @cached_property
    def _contraction_native(self):
        from .matrix_contractions import pack_matrix_coefficients
        return pack_matrix_coefficients(self)

    @cached_property
    def _prepared_terms(self):
        return [(s,BosonPolynomial(self.sam_modes,{(a,b):1.}) if self.sam_modes else None,matrix)
                for (a,b,s),matrix in self.coefficients.items()]
    def connected_column(self,state):
        state=_state(state,self.nmodes);local=state[:self.finite_modes];sam=state[self.finite_modes:];out={}
        if any(n>=d for n,d in zip(local,self.finite_dimensions)):raise ValueError('local occupation outside retained basis')
        for support,polynomial,matrix in self._prepared_terms:
            dims=tuple(self.finite_dimensions[i] for i in support)
            ket=int(np.ravel_multi_index(tuple(local[i] for i in support),dims)) if support else 0
            paths=polynomial.connected_column(sam) if polynomial is not None else {():1.}
            for bra in np.flatnonzero(matrix[:,ket]):
                changed=list(local)
                if support:
                    for i,n in zip(support,np.unravel_index(bra,dims)):changed[i]=int(n)
                for occupation,value in paths.items():
                    key=tuple(changed)+occupation;out[key]=out.get(key,0)+matrix[bra,ket]*value
        return {k:v for k,v in out.items() if v!=0}
    def rectangular_matrix_reference(self,rows,cols):
        rows,cols=tuple(rows),tuple(cols);lookup={n:i for i,n in enumerate(rows)};ii=[];jj=[];vv=[]
        for j,n in enumerate(cols):
            for m,v in self.connected_column(n).items():
                if m in lookup:ii.append(lookup[m]);jj.append(j);vv.append(v)
        return sparse.csr_matrix((vv,(ii,jj)),shape=(len(rows),len(cols)))
    @cached_property
    def _product_native(self):
        from .product_native import pack_product_polynomial
        return pack_product_polynomial(self)
    @cached_property
    def _adjoint_native(self):
        return self.adjoint()._product_native
    def rectangular_matrix(self,rows,cols):
        # Native dispatch is installed below; the independent support control
        # remains available for numerical verification.
        from .product_native import rectangular_product_matrix
        result=rectangular_product_matrix(self,tuple(rows),tuple(cols))
        return self.rectangular_matrix_reference(rows,cols) if result is None else result
    def matrix(self,states):return self.rectangular_matrix(states,states)
    @cached_property
    def _diagonal_native(self):
        from .product_native import pack_product_diagonal
        return pack_product_diagonal(self)
    def diagonal_values(self,states):
        from .product_native import product_diagonal
        rows=tuple(_state(n,self.nmodes) for n in states)
        if not rows:return np.empty(0)
        if any(any(n>=d for n,d in zip(state,self.finite_dimensions)) for state in rows):raise ValueError('local occupation outside retained basis')
        result=product_diagonal(np.asarray(rows,np.int64),self.finite_modes,*self._diagonal_native)
        return result.real if not np.any(result.imag) else result


@dataclass(frozen=True)
class ProductVP2TDReference:
    frequencies_cm: tuple
    local_energies_cm: tuple
    bare: GradedBosonOperator
    transformed: GradedBosonOperator
    generator_first: ProductBosonPolynomial
    generator_second: ProductBosonPolynomial
    properties: object
    resonance_window_cm: float
    preparation_seconds: float
    bare_properties: object
    @property
    def partition_name(self):
        return 'harmonic-SAM-accurate-local-fixed' if self.frequencies_cm else 'finite-modal-fixed'
    @property
    def state_dimension(self):return len(self.frequencies_cm)+len(self.local_energies_cm)
    def energy_values(self,states):
        if not states:return np.empty(0)
        count=len(self.local_energies_cm);states=np.asarray(states,int)
        return ((states[:,count:]+.5)@np.asarray(self.frequencies_cm)+
                sum(np.asarray(e)[states[:,i]] for i,e in enumerate(self.local_energies_cm)))
    @cached_property
    def partition_signature(self):
        digest=hashlib.sha256(b'product-accurate-local-v1');digest.update(repr((self.frequencies_cm,self.local_energies_cm,self.resonance_window_cm)).encode())
        for name,g in [('h',self.bare),*sorted(self.bare_properties.items())]:
            digest.update(name.encode())
            for poly in g.components:
                for k,v in sorted(poly.coefficients.items()):digest.update(repr(k).encode());digest.update(v.astype('<c16').tobytes())
        return digest.hexdigest()
    def resonance_closure(self,states,*,max_states=10000,allowed_states=None,coupling_tolerance_cm=0.,mixing_threshold=None):
        ordered=list(dict.fromkeys(_state(n,self.state_dimension) for n in states));seen=set(ordered);i=0
        if not ordered or len(ordered)>max_states:raise ValueError('invalid selected-space size')
        allowed=None if allowed_states is None else frozenset(_state(n,self.state_dimension) for n in allowed_states)
        if allowed is not None and not seen<=allowed:raise ValueError('initial states must belong to the finite resonance domain')
        while i<len(ordered):
            for n in _retained_neighbors(self,(self.transformed.first,self.transformed.second),ordered[i],coupling_tolerance_cm,mixing_threshold):
                if n not in seen and (allowed is None or n in allowed):
                    if len(ordered)>=max_states:raise ValueError('resonance closure exceeds max_states')
                    ordered.append(n);seen.add(n)
            i+=1
        return tuple(ordered)


def product_coordinate_terms(frequencies_cm,modes,terms):
    modes=tuple(getattr(m,'basis',m) for m in modes);dimensions=tuple(m.dimension for m in modes);out={}
    from .runtime import coefficient_memory_limit
    finite_cache={};sam_cache={};cached_bytes=0
    cache_limit=min(64*1024**2,coefficient_memory_limit()//8)
    for coefficient,local_words,sam_words in terms:
        combined={}
        for i,word in local_words:
            if not isinstance(i,(int,np.integer)) or not 0<=i<len(modes):raise ValueError('local mode index out of range')
            combined.setdefault(i,[]).append(word)
        support=tuple(sorted(combined));words=[]
        for i in support:
            word='_'.join(combined[i]);operators=modes[i].operators
            if word not in operators and set(word.split('_'))=={'q'}:
                # Reuse the primitive-before-contraction power integral;
                # never manufacture q^N by multiplying pruned q matrices.
                word='q'+str(len(word.split('_')))
            words.append((i,word))
        finite_key=tuple(words);matrix=finite_cache.get(finite_key)
        if matrix is None:
            matrix=np.ones((1,1),complex)
            for i,word in words:matrix=np.kron(matrix,modes[i].operators[word])
            if cached_bytes+matrix.nbytes<=cache_limit:
                finite_cache[finite_key]=matrix;cached_bytes+=matrix.nbytes
        if frequencies_cm:
            # Different coordinates commute; preserve the q/p order within
            # each coordinate while sharing identical ordered SAM words.
            ordered={}
            for i,word in sam_words:ordered.setdefault(i,[]).append(word)
            sam_key=tuple((i,'_'.join(ordered[i]))for i in sorted(ordered))
            if sam_key not in sam_cache:
                sam_cache[sam_key]=tuple(coordinate_terms(len(frequencies_cm),[(1.,sam_key)]).coefficients.items())
            items=sam_cache[sam_key]
        else:
            if sam_words:raise ValueError('SAM words supplied to a purely finite reference')
            items=[(((),()),1.)]
        for (a,b),value in items:
            key=(a,b,support);out[key]=out.get(key,0)+(coefficient*value)*matrix
    return ProductBosonPolynomial(len(frequencies_cm),dimensions,out)


def product_bare_hamiltonian(frequencies_cm,modes,first_terms=(),second_terms=()):
    modes=tuple(getattr(m,'basis',m) for m in modes);w=tuple(frequencies_cm);z=(0,)*len(w)
    h0={(z,z,()):np.array([[.5*sum(w)]])}
    for i,m in enumerate(modes):h0[z,z,(i,)]=np.diag(m.energies_cm)
    for i,f in enumerate(w):
        unit=tuple(int(j==i) for j in range(len(w)));h0[unit,unit,()]=np.array([[f]])
    return GradedBosonOperator(ProductBosonPolynomial(len(w),tuple(m.dimension for m in modes),h0),
        product_coordinate_terms(w,modes,first_terms),product_coordinate_terms(w,modes,second_terms))


def _product_resonance_split(poly,frequencies,energies,window):
    w=np.asarray(frequencies);dimensions=poly.finite_dimensions
    retained={};generator={}
    for (a,b,s),value in poly.coefficients.items():
        levels=np.array([sum(energies[i][n] for i,n in zip(s,state)) for state in np.ndindex(*(dimensions[i] for i in s))]) if s else np.zeros(1)
        # Form the finite energy difference first. This makes adjoint gaps
        # exactly opposite in floating point even when a SAM gap nearly
        # cancels a finite-mode gap with a large common energy offset.
        gap=float(np.asarray(w)@np.subtract(a,b))+(levels[:,None]-levels[None,:])
        keep=abs(gap)<=window;key=(a,b,s)
        retained[key]=np.where(keep,value,0);generator[key]=np.divide(-value,gap,out=np.zeros_like(value),where=~keep)
    return ProductBosonPolynomial(len(w),dimensions,retained),ProductBosonPolynomial(len(w),dimensions,generator)


def product_reference_with_accurate_modes(frequencies_cm,modes,first_terms=(),second_terms=(),*,properties=None,resonance_window_cm=1e-8):
    """Accurate terminal bonds plus normal SAMs, with explicit quadratic couplings.

    Term format: (coefficient, local ordered words, SAM ordered words).
    Quadratic potential q_i q_j and kinetic p_i p_j terms enter the chosen
    residual grade; diagonal local potentials belong exclusively to H0.
    """
    started=perf_counter();w=tuple(map(float,frequencies_cm));modes=tuple(getattr(m,'basis',m) for m in modes)
    if any(not np.isfinite(x) or x<=0 for x in w) or not modes:raise ValueError('positive supplied SAM frequencies and finite local modes required')
    if not np.isfinite(resonance_window_cm) or resonance_window_cm<0:raise ValueError('invalid resonance window')
    dimensions=tuple(m.dimension for m in modes);energies=tuple(tuple(map(float,m.energies_cm)) for m in modes);z=(0,)*len(w)
    def assemble(terms):
        return product_coordinate_terms(w,modes,terms)
    h0={(z,z,()):np.array([[.5*sum(w)]])}
    for i,e in enumerate(energies):h0[z,z,(i,)]=np.diag(e)
    for i,f in enumerate(w):
        unit=tuple(int(j==i) for j in range(len(w)));h0[unit,unit,()]=np.array([[f]])
    h0=ProductBosonPolynomial(len(w),dimensions,h0);first=assemble(first_terms);second=assemble(second_terms)
    first._assert_adjoint();second._assert_adjoint();first=.5*(first+first.adjoint());second=.5*(second+second.adjoint())
    split=lambda poly:_product_resonance_split(poly,w,energies,resonance_window_cm)
    r1,s1=split(first);k2=second+r1.commutator(s1)+.5*(first-r1).commutator(s1)
    k2._assert_adjoint();k2=.5*(k2+k2.adjoint());r2,s2=split(k2)
    props={name:GradedBosonOperator(*(assemble(terms) for terms in grades)) for name,grades in (properties or {}).items()}
    if any(len(grades)!=3 for grades in (properties or {}).values()):raise ValueError('three property grades required')
    transformed={name:_forward(g,s1,s2) for name,g in props.items()}
    s1._assert_adjoint(-1);s2._assert_adjoint(-1)
    return ProductVP2TDReference(w,energies,GradedBosonOperator(h0,first,second),GradedBosonOperator(h0,r1,r2),s1,s2,
        MappingProxyType(transformed),float(resonance_window_cm),perf_counter()-started,MappingProxyType(props))


def update_product_reference(reference,first_increment,second_increment,*,defer_properties=True,increment_resonance_window_cm=None):
    """Extend the fixed reference by new acquired interactions, reusing its X.

    This is the first/second-grade extension of update_mixed_second_grade.
    Only new generators and their cross contractions with saved generators
    are formed. Existing H2 contractions and the external normal form are
    carried forward unchanged. Increments must use the reference's physical
    frame; a protected diagonal contact therefore acts on new H1 at grade 2.
    No selected space, external-state enumeration, or new denominators enter.
    """
    from dataclasses import replace
    from .algebraic import DeferredPropertyTransformations
    started=perf_counter()
    window=reference.resonance_window_cm if increment_resonance_window_cm is None else float(increment_resonance_window_cm)
    if not np.isfinite(window) or window<0:raise ValueError('Finite nonnegative increment resonance window required')
    reference.bare.first._compatible(first_increment)
    reference.bare.second._compatible(second_increment)
    first_increment._assert_adjoint();second_increment._assert_adjoint()
    # Match the original reference constructor: remove only roundoff already
    # accepted by the unchanged Hermiticity checks, before small denominators
    # can amplify it in the anti-Hermitian contact generator.
    first_increment=.5*(first_increment+first_increment.adjoint())
    second_increment=.5*(second_increment+second_increment.adjoint())
    if not first_increment.coefficients and not second_increment.coefficients:return reference
    if hasattr(reference,'local_energies_cm'):
        split=lambda p:_product_resonance_split(p,reference.frequencies_cm,reference.local_energies_cm,window)
    else:
        from .mixed_algebraic import _mixed_resonance_split
        split=lambda p:_mixed_resonance_split(p,np.asarray(reference.frequencies_cm),np.asarray(reference.lam_energies_cm),window)
    dr1,ds1=split(first_increment)
    s1=reference.generator_first+ds1
    s1._assert_adjoint(-1)
    dk2=second_increment
    if ds1.coefficients:
        dk2=dk2+.5*(reference.bare.first+reference.transformed.first).commutator(ds1)
    if first_increment.coefficients:
        dh=first_increment+dr1
        dk2=dk2+.5*dh.commutator(reference.generator_first)
        if ds1.coefficients:dk2=dk2+.5*dh.commutator(ds1)
    dk2=.5*(dk2+dk2.adjoint());dk2._assert_adjoint()
    dr2,ds2=split(dk2)
    s2=reference.generator_second+ds2
    s2._assert_adjoint(-1)
    properties=DeferredPropertyTransformations(reference.bare_properties,s1,s2,
        increment=(reference.properties,reference.generator_first,ds1,ds2))
    if not defer_properties:properties=MappingProxyType(dict(properties))
    result=replace(reference,
        bare=GradedBosonOperator(reference.bare.zero,reference.bare.first+first_increment,reference.bare.second+second_increment),
        transformed=GradedBosonOperator(reference.transformed.zero,reference.transformed.first+dr1,reference.transformed.second+dr2),
        generator_first=s1,generator_second=s2,properties=properties,resonance_window_cm=window,
        preparation_seconds=reference.preparation_seconds+perf_counter()-started)
    # The original protected diagonal contact stays outside the promotable
    # generators. New mixed-family mean forces remain part of that family.
    for name in ('protected_stretch_modes','diagonal_protection_version'):
        if hasattr(reference,name):object.__setattr__(result,name,getattr(reference,name))
    return result



def contract_product_polynomial(poly,transform,*,workspace=None):
    """Primitive-before-pruning matrix contraction of one saved operator."""
    from .mixed_algebraic import MatrixBosonPolynomial
    dims=poly.finite_dimensions;n=int(np.prod(dims));u=np.asarray(transform,complex)
    if u.ndim!=2 or len(u)!=n:
        raise ValueError('An orthonormal finite-mode contraction is required')
    workspace={} if workspace is None else workspace
    if 'transform' in workspace:
        if workspace['dimensions']!=dims or not np.array_equal(workspace['transform'],u):
            raise ValueError('Contraction workspace belongs to another finite basis')
    else:
        if not np.allclose(u.conj().T@u,np.eye(u.shape[1]),atol=1e-10,rtol=0):
            raise ValueError('An orthonormal finite-mode contraction is required')
        frozen=u.copy();frozen.flags.writeable=False
        workspace.update(transform=frozen,dimensions=dims,adjoint=frozen.conj().T,layouts={})
    keep=u.shape[1];out={};eye=np.eye(keep);groups={}
    for (a,b,support),matrix in poly.coefficients.items():
        groups.setdefault((a,b),[]).append((support,matrix))
    for key,terms in groups.items():
        scalar=0j;action_sum=None
        for support,matrix in terms:
            if not support:scalar+=matrix[0,0];continue
            if support not in workspace['layouts']:
                passive=tuple(i for i in range(len(dims))if i not in support);order=support+passive
                active=int(np.prod([dims[i]for i in support]))
                shape=tuple(dims[i]for i in order)+(keep,)
                restore=tuple(order.index(i)for i in range(len(dims)))+(len(dims),)
                shaped=np.ascontiguousarray(u.reshape(dims+(keep,)).transpose(order+(len(dims),)).reshape(active,-1))
                workspace['layouts'][support]=(shape,restore,shaped)
            shape,restore,shaped=workspace['layouts'][support]
            action=(matrix@shaped).reshape(shape).transpose(restore).reshape(n,keep)
            if action_sum is None:action_sum=action.copy()
            else:action_sum+=action
        # Linearity permits one final left projection per SAM coefficient,
        # rather than one per finite support. Ordered operators are unchanged.
        out[key]=scalar*eye+(workspace['adjoint']@action_sum if action_sum is not None else 0)
    return MatrixBosonPolynomial(poly.sam_modes,keep,out)


def embed_saved_sam_reference(reference,local_energies_cm,properties):
    """Reuse the unchanged SAM X while replacing the independent LAM block.

    This is applicable only to a SAM/LAM-separable starting Hamiltonian.
    Pure finite interactions are replaced by the already solved coupled DVR;
    mixed interactions must subsequently enter the fixed-reference increment.
    """
    from .mixed_algebraic import MatrixBosonPolynomial,MixedVP2TDReference
    from .algebraic import DeferredPropertyTransformations
    energies=tuple(map(float,local_energies_cm));keep=len(energies);eye=np.eye(keep);z=(0,)*len(reference.frequencies_cm)
    def sam(poly):
        out={}
        for key,matrix in poly.coefficients.items():
            if len(key)==2:
                a,b=key;support=();value=matrix
            else:
                a,b,support=key;value=matrix[0,0]
            if support and any(a+b):
                raise ValueError('The saved starting Hamiltonian is not SAM/LAM separable')
            if not support:out[a,b]=out.get((a,b),0)+value*eye
        return MatrixBosonPolynomial(len(z),keep,out)
    finite=MatrixBosonPolynomial(len(z),keep,{(z,z):np.diag(energies)})
    bare=GradedBosonOperator(sam(reference.bare.zero)+finite,sam(reference.bare.first),sam(reference.bare.second))
    normal=GradedBosonOperator(sam(reference.transformed.zero)+finite,sam(reference.transformed.first),sam(reference.transformed.second))
    s1=sam(reference.generator_first);s2=sam(reference.generator_second)
    result=MixedVP2TDReference(reference.frequencies_cm,energies,bare,normal,s1,s2,
        DeferredPropertyTransformations(properties,s1,s2),reference.resonance_window_cm,reference.preparation_seconds,
        MappingProxyType(properties))
    for name in ('protected_stretch_modes','diagonal_protection_version'):
        if hasattr(reference,name):object.__setattr__(result,name,getattr(reference,name))
    return result
