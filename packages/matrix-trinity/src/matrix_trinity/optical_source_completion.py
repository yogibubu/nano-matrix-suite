"""Exact FC/HT source completion of a displaced oscillator Galerkin space.

The missing optical vectors are retained as additional basis vectors, rather
than rescaling their projected norm. Hamiltonian matrix elements include the
complete exterior polynomial produced by applying H to the source. This is a
numerical basis extension of the supplied quadratic field, not a correction
to the optical operator or its spectrum.
"""
import numpy as np
from scipy.sparse import csr_matrix, csc_matrix, eye
from scipy.sparse.linalg import LinearOperator
from .occupation_operators import LadderPolynomial, ladder_polynomial_from_qp, OccupationTransitionOperator
from .state_displaced_oscillators import displaced_linear_product


def quadratic_source_polynomial(frequency, constant, linear, potential, kinetic):
    """Use the shared normal-order algebra before projecting any products."""
    f=np.asarray(frequency,float);g=np.asarray(linear,float)
    q=np.asarray(potential,float);p=np.asarray(kinetic,float);n=len(f)
    if g.shape!=(n,) or q.shape!=(n,n) or p.shape!=q.shape:
        raise ValueError('matching complete quadratic coefficient arrays required')
    zero=(0,)*n;terms={(zero,zero):complex(constant)}
    for k,value in enumerate(f):
        row=list(zero);row[k]=1;terms[tuple(row),tuple(row)]=complex(value)
    coordinate_id='state_displaced_thermofield'
    qp=[(value,(('q',k),)) for k,value in enumerate(g) if value!=0]
    for k in range(n):
        for j in range(k,n):
            factor=.5 if k==j else 1.
            if q[k,j]!=0:qp.append((factor*q[k,j],(('q',k),('q',j))))
            if p[k,j]!=0:qp.append((factor*p[k,j],(('p',k),('p',j))))
    # Normal-order each short monomial through the shared owner, then merge
    # its coefficients once. Repeated addition of the growing polynomial
    # would revalidate all 54-component exponent tuples at every step.
    for monomial in qp:
        part=ladder_polynomial_from_qp(n,[monomial],coordinate_id=coordinate_id)
        for key,value in part.terms.items():terms[key]=terms.get(key,0j)+value
    return LadderPolynomial(n,terms,coordinate_id)


def polynomial_source_action(polynomial, words, coefficients, *, maximum_bytes):
    """Retain all connected exterior words; combine signed amplitudes first."""
    a=np.asarray(coefficients,float);words=np.asarray(words,np.int64)
    op=OccupationTransitionOperator([polynomial],units='cm-1')
    transition=op.transitions(words,maximum_channels=2000000,maximum_dense_bytes=maximum_bytes)
    if np.max(abs(transition.amplitudes.imag),initial=0)>1e-12:
        raise ArithmeticError('real quadratic optical-source action required')
    rows,inverse=np.unique(transition.final_occupations,axis=0,return_inverse=True)
    values=np.zeros((len(rows),a.shape[1]))
    np.add.at(values,inverse,transition.amplitudes.real*a[transition.initial_rows])
    # Exact cancellations may disappear; no nonzero coefficient is pruned.
    selected=np.any(values!=0,axis=1)
    return rows[selected],values[selected]


def project_translated_packet(left,right,shift,coefficients,*,maximum_bytes):
    """Batch the existing exact Gaussian overlap without a square pair table."""
    left=np.asarray(left);right=np.asarray(right);a=np.asarray(coefficients,float)
    result=np.empty((len(left),a.shape[1]));width=len(shift)
    if not len(right):return np.zeros_like(result)
    available=maximum_bytes-result.nbytes-a.nbytes-left.nbytes-right.nbytes
    batch=min(128,max(0,available//max(1,16*len(right))))
    if batch<1:raise MemoryError('optical packet projection exceeds declared workspace')
    for start in range(0,len(left),batch):
        overlap=displaced_linear_product(left[start:start+batch],right,shift,[1.],
            np.zeros((width,1)),maximum_bytes=available)[:,:,0]
        result[start:start+batch]=overlap@a
    return result


class SourceCompletedOperator(LinearOperator):
    """A projected operator plus at most three exact source residuals per state."""
    def __init__(self,primary,within,cross,source,*,maximum_bytes,maximum_states):
        self.primary=primary;self.ne=primary.ne;self.nb=primary.nb
        self.within=within;self.cross=cross
        self.sizes=[self.nb+len(a[1]) for a in within]
        self.starts=np.r_[0,np.cumsum(self.sizes)]
        required=primary.reserved_bytes+sum(a.nbytes+b.nbytes for a,b in within)
        required+=sum(sum(x.nbytes for x in blocks) for blocks in cross.values())
        required+=source.nbytes+24*int(self.starts[-1])*8
        if required>maximum_bytes or self.starts[-1]>maximum_states:
            raise MemoryError('source-completed basis exceeds declared resources')
        self.reserved_bytes=int(required)
        super().__init__(dtype=np.dtype(float),shape=(int(self.starts[-1]),)*2)

    def _matvec(self,vector):
        if np.iscomplexobj(vector):return self._matvec(vector.real)+1j*self._matvec(vector.imag)
        x=np.asarray(vector,float).reshape(-1);primary=np.concatenate([x[a:a+self.nb] for a in self.starts[:-1]])
        applied=(self.primary@primary).reshape(self.ne,self.nb)
        y=np.zeros_like(x)
        for s,(coupling,residual) in enumerate(self.within):
            start,end=self.starts[s:s+2];xp=x[start:start+self.nb];xr=x[start+self.nb:end]
            y[start:start+self.nb]=applied[s]+coupling@xr
            y[start+self.nb:end]=coupling.T@xp+residual@xr
        for (i,j),(pr,rp,rr) in self.cross.items():
            ai,bi=self.starts[i:i+2];aj,bj=self.starts[j:j+2]
            y[ai:ai+self.nb]+=pr@x[aj+self.nb:bj]
            y[aj+self.nb:bj]+=pr.T@x[ai:ai+self.nb]
            y[ai+self.nb:bi]+=rp@x[aj:aj+self.nb]+rr@x[aj+self.nb:bj]
            y[aj:aj+self.nb]+=rp.T@x[ai+self.nb:bi]
            y[aj+self.nb:bj]+=rr.T@x[ai+self.nb:bi]
        return y


def complete_harmonic_optical_sources(primary,primary_sources,words,offsets,
        frequencies,origins,gradients,potential,kinetic,constants,derivatives,*,limits):
    """Complete the original optical subspace using exact Gaussian moments.

    Only machine-level linear dependencies of the three Cartesian residuals
    are removed. Their remaining norm is reported independently. Scalar
    electronic origins are subtracted before residual contractions to avoid
    cancellation between large vertical energies.
    """
    ne=primary.ne;n=words.shape[1];nb=len(words)
    source_words=np.vstack((np.zeros((1,n),np.int64),np.eye(n,dtype=np.int64)))
    packets=[np.vstack((constants[s],derivatives[:,s]/np.sqrt(2))) for s in range(ne)]
    projected=np.asarray(primary_sources.toarray()).reshape(ne,nb,3)
    transforms=[];residual_sources=[];grams=[];reports=[]
    for s,a in enumerate(packets):
        gram=a.T@a;residual=gram-projected[s].T@projected[s]
        residual=(residual+residual.T)/2
        value,vectors=np.linalg.eigh(residual)
        floor=256*np.finfo(float).eps*max(float(np.trace(gram)),np.finfo(float).tiny)
        if value.min(initial=0)<-floor:raise ArithmeticError('optical residual Gram matrix is not positive')
        take=value>floor
        transforms.append(vectors[:,take]/np.sqrt(value[take]))
        residual_sources.append(np.sqrt(value[take])[:,None]*vectors[:,take].T)
        grams.append(gram)
        reports.append(dict(rank=int(np.count_nonzero(take)),residual_eigenvalues=value.tolist(),
            linear_dependency_floor=float(floor),discarded_roundoff_strength=float(np.maximum(value[~take],0).sum())))
    within=[];cross={};source=np.zeros((sum(nb+len(a) for a in residual_sources),3))
    starts=np.r_[0,np.cumsum([nb+len(a) for a in residual_sources])]
    def action(s,t,subtract=0.):
        diagonal=s==t
        polynomial=quadratic_source_polynomial(frequencies if diagonal else np.zeros(n),
            origins[s,t]-subtract,gradients[:,s,t],potential[s] if diagonal else np.zeros((n,n)),
            kinetic[s] if diagonal else np.zeros((n,n)))
        rows,values=polynomial_source_action(polynomial,source_words,packets[t],
            maximum_bytes=limits['maximum_bytes']-primary.reserved_bytes)
        hp=project_translated_packet(words,rows,-offsets[s],values,
            maximum_bytes=limits['maximum_bytes']-primary.reserved_bytes)
        lookup={tuple(row):j for j,row in enumerate(rows)}
        hs=np.zeros((3,3))
        for row,a in zip(source_words,packets[s]):
            j=lookup.get(tuple(row))
            if j is not None:hs+=a[:,None]*values[j]
        return hp,hs
    for s in range(ne):
        origin=float(origins[s,s]);h=primary.diagonal[s]-origin*eye(nb,format='csr')
        hp,hs=action(s,s,origin);v=projected[s];u=transforms[s]
        pr=(hp-h@v)@u
        rr=u.T@(hs-v.T@hp-hp.T@v+v.T@(h@v))@u
        rr=(rr+rr.T)/2+origin*np.eye(len(residual_sources[s]))
        within.append((pr,rr));a,b=starts[s:s+2]
        source[a:a+nb]=v;source[a+nb:b]=residual_sources[s]
    for (s,t),h in primary.pairs.items():
        hp,hs=action(s,t);back,_=action(t,s)
        vs,vt=projected[s],projected[t];us,ut=transforms[s],transforms[t]
        pr=(hp-h@vt)@ut;rp=us.T@(back.T-vs.T@h)
        rr=us.T@(hs-vs.T@hp-back.T@vt+vs.T@h@vt)@ut
        cross[s,t]=(pr,rp,rr)
    operator=SourceCompletedOperator(primary,within,cross,source,**limits)
    expected=np.sum([np.diag(a) for a in grams],axis=0);actual=np.sum(source*source,axis=0)
    error=float(np.sum(abs(expected-actual))/max(float(expected.sum()),1e-300))
    audit=dict(source_completion='exact residual FC/HT vectors',states=reports,
        relative_source_strength_omission=error,source_strength_au2=float(actual.sum()),
        source_normalization_changed=False,hamiltonian_changed=False,
        exterior_polynomial_words_retained=True,joint_states=operator.shape[0],
        reserved_bytes=operator.reserved_bytes)
    return operator,csc_matrix(source),audit


def assemble_source_completed_harmonic(initial,final,optical,temperature,weights,budget,limits):
    """Standard SATI adapter; preserve the v7 pilot as an independent control."""
    from .state_displaced_oscillators import assemble_state_displaced_harmonic
    from .quadratic_thermofield import quadratic_thermofield_parameters
    from .thermofield_lvc import _occupations,_counts
    primary,source,audit=assemble_state_displaced_harmonic(initial,final,optical,
        temperature,weights,budget,limits)
    f=np.asarray(initial['frequencies_cm'],float);g0=np.asarray(initial['linear_cm'],float)
    if not len(f):
        audit.update(source_completion='exact residual FC/HT vectors',states=[],
            source_normalization_changed=False,hamiltonian_changed=False,
            exterior_polynomial_words_retained=True)
        return primary,source,audit
    g=np.asarray(final['linear_couplings_cm'],float);ne=primary.ne
    origin=np.asarray(final['dvr_hamiltonian_cm'],float)-float(np.asarray(initial['dvr_hamiltonian_cm'])[0,0])*np.eye(ne)
    ft,e,gt,q,p,occupation=quadratic_thermofield_parameters(f,origin,g,
        final['potential_cm'],final['kinetic_cm'],g0,temperature)
    derivative=np.asarray(optical['sam_derivatives_au'],float)
    constants=np.asarray(optical['dvr_dipoles_au'],float).reshape(ne,3)-np.einsum('kea,k->ea',derivative,g0/f)
    thermal_derivative=np.concatenate((derivative*np.sqrt(occupation+1)[:,None,None],
        derivative*np.sqrt(occupation)[:,None,None]),axis=0)
    w=np.asarray(weights,np.int64);words=_occupations(w,int(budget),_counts(w,int(budget)))
    result,completed,report=complete_harmonic_optical_sources(primary,source,words,
        np.asarray(audit['thermal_offsets']),ft,e,gt,q,p,constants,thermal_derivative,limits=limits)
    audit['primary_basis_source_strength_omission']=audit['relative_source_strength_omission']
    audit.update(report)
    return result,completed,audit
