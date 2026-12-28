"""Coupled quadratic response in the eigenfunctions of independent surfaces.

Only the coefficient representation changes. Each physical basis uses the
complete supplied adiabatic kinetic and potential matrices and its own centre.
The auxiliary oscillator is the initial-state eigenfunction. Electronic
couplings conserve that auxiliary occupation exactly, so their storage is a
sum of rectangular sector blocks rather than a full thermofield square.
"""
import numpy as np
from scipy.sparse import csr_matrix,csc_matrix,diags
from scipy.sparse.linalg import LinearOperator
from .common_quadratic_correlation import _oscillators
from .vibronic_harmonic import HarmonicVibronicModel,harmonic_gaussian_generator,harmonic_thermal_factors
from .state_displaced_oscillators import independent_quadratic_harmonic_models
from .gaussian_operator_marginals import gaussian_operator_number_moments
from .vibronic_selection import PackedHermiteCache
from .thermofield_lvc import _counts,_occupations,weighted_thermofield_hamiltonian,gaussian_lanczos_profile
from .quadratic_thermofield import weighted_quadratic_residual
from .gaussian_moment_gram import gaussian_linear_on_lowering_closures


def _source_generator(model,temperature):
    z=harmonic_gaussian_generator(model)
    q=harmonic_thermal_factors(model.initial_frequencies_cm,temperature)
    scale=np.r_[np.sqrt(q),np.ones(len(q))]
    return dict(matrix=z['matrix']*scale[:,None]*scale[None,:],linear=z['linear']*scale,
        log_ground=float(z['log_ground']+.5*np.log1p(-q).sum()),
        constant=np.asarray(model.transition_dipole_au)+z['ht_constant'],
        insertion=z['ht_linear']*scale[None,:])


def gaussian_source_coefficients(generator,words,*,maximum_integrals):
    """Signed FC/HT amplitudes, retaining the shared compiled Hermite cache."""
    c=np.asarray(generator['constant']);h=np.asarray(generator['insertion'])
    if max(np.max(abs(c.imag),initial=0),np.max(abs(h.imag),initial=0))>1e-12:
        raise ValueError('this real quadratic solver requires real optical fields')
    cache=PackedHermiteCache(generator,h,maximum_integrals,int(np.max(words,initial=0)))
    ids,exhausted=cache.evaluate(words)
    if exhausted:raise MemoryError('independent source Gaussian recurrence exceeds workspace')
    result=cache.values[ids[:,0],None]*c.real[None,:]
    for k in range(words.shape[1]):
        take=ids[:,k+1]>=0
        result[take]+=np.sqrt(words[take,k,None].astype(np.float64))*cache.values[ids[take,k+1],None]*h.real[None,:,k]
    return result


def independent_state_basis_plan(initial,adiabatic,optical,optical_coupled,temperature):
    """One fixed set of coefficient priorities for both matched calculations."""
    models=independent_quadratic_harmonic_models(initial,adiabatic,optical)
    other=independent_quadratic_harmonic_models(initial,adiabatic,optical_coupled)
    surfaces=[]
    for s,(model,changed) in enumerate(zip(models,other)):
        frequency,transform=_oscillators(np.asarray(adiabatic['potential_cm'][s]),np.asarray(adiabatic['kinetic_cm'][s]))
        force=np.asarray(adiabatic['linear_couplings_cm'])[:,s,s]
        center=-np.linalg.solve(adiabatic['potential_cm'][s],force)
        generators=[_source_generator(m,temperature) for m in (model,changed)]
        z=generators[0]
        # Both property fields rank the same basis; neither control gets an
        # advantage from a separately selected set of vibrational functions.
        c=np.concatenate([a['constant'] for a in generators])
        h=np.concatenate([a['insertion'] for a in generators])
        moments=gaussian_operator_number_moments(z['matrix'],z['linear'],z['log_ground'],c,h)
        weights=np.maximum(1,np.minimum(8,np.rint(1-3*np.log10(np.maximum(moments['mean'],1e-30))).astype(int)))
        surfaces.append(dict(frequencies=frequency,transform=transform,center=center,
            weights=weights,generators=generators,number_means=moments['mean'],model=model))
    return surfaces


class IndependentStateThermalOperator(LinearOperator):
    """Sparse intra-surface blocks and exact equal-auxiliary Gaussian blocks."""
    def __init__(self,diagonal,interactions,*,maximum_bytes,maximum_states):
        self.diagonal=tuple(csr_matrix(a) for a in diagonal)
        self.starts=np.r_[0,np.cumsum([a.shape[0] for a in diagonal])]
        self.interactions=tuple(interactions)
        required=sum(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes for a in self.diagonal)
        required+=sum(x.nbytes+y.nbytes+a.nbytes for x,y,a in interactions)
        required+=24*int(self.starts[-1])*8
        if self.starts[-1]>maximum_states or required>maximum_bytes:
            raise MemoryError('independent-state thermal operator exceeds declared resources')
        self.reserved_bytes=int(required)
        super().__init__(dtype=np.dtype(float),shape=(int(self.starts[-1]),)*2)

    def _matvec(self,vector):
        if np.iscomplexobj(vector):return self._matvec(vector.real)+1j*self._matvec(vector.imag)
        x=np.asarray(vector).reshape(-1);y=np.empty_like(x)
        for s,a in enumerate(self.diagonal):
            left,right=self.starts[s:s+2];y[left:right]=a@x[left:right]
        for left,right,a in self.interactions:
            y[left]+=a@x[right];y[right]+=a.T@x[left]
        return y


def assemble_independent_state_thermal(initial,adiabatic,final,optical,temperature,
        plan,budget,limits,*,coupled):
    """Same Hamiltonian projected into independent-state vibrational bases.

    Momentum mixing and the retained-state response subtraction remain in the
    diagonal blocks. Sector decomposition removes only identically zero
    couplings between unequal auxiliary occupations, with no numerical cutoff.
    """
    f=np.asarray(initial['frequencies_cm'],float);n=len(f);g0=np.asarray(initial['linear_cm'])
    g=np.asarray(final['linear_couplings_cm']);e=np.asarray(final['dvr_hamiltonian_cm'])
    q=np.asarray(final['potential_cm']);p=np.asarray(final['kinetic_cm']);ne=len(e)
    words=[];diagonal=[];sources=[];sectors=[];reserved=0;reports=[]
    for s,surface in enumerate(plan):
        w=surface['weights'];count=int(_counts(w,budget)[0,budget])
        if sum(len(a) for a in words)+count>limits['maximum_states']:
            raise MemoryError('independent-state thermal basis exceeds declared state budget')
        row=_occupations(w,budget,_counts(w,budget));words.append(row)
        a=surface['transform'];d=surface['center'];wf=surface['frequencies']
        inverse=np.linalg.inv(a)
        qr=a.T@q[s]@a-np.diag(wf);pr=inverse@p[s]@inverse.T-np.diag(wf)
        residual_q=np.zeros((2*n,2*n));residual_p=residual_q.copy()
        residual_q[n:,n:]=qr;residual_p[n:,n:]=pr
        linear=np.r_[np.zeros(n),a.T@(g[:,s,s]+q[s]@d)]
        constant=float(e[s,s]+g[:,s,s]@d+.5*d@q[s]@d+.5*(wf.sum()-f.sum())+.5*np.sum(g0*g0/f))
        if coupled:
            base,_=weighted_thermofield_hamiltonian(np.r_[-f,wf],[[constant]],linear[:,None,None],w,budget,
                maximum_states=limits['maximum_states'],maximum_bytes=limits['maximum_bytes']-reserved)
            correction,_=weighted_quadratic_residual(residual_q,residual_p,w,budget,
                maximum_states=limits['maximum_states'],maximum_bytes=limits['maximum_bytes']-reserved)
            block=base+correction
        else:
            # These are the eigenfunctions of this supplied independent
            # operator. Its diagonal form is exact, without round-off-sized
            # residuals from multiplying the inverse oscillator transforms.
            block=diags(constant+row@np.r_[-f,wf],format='csr')
        diagonal.append(block)
        reserved+=block.data.nbytes+block.indices.nbytes+block.indptr.nbytes+row.nbytes
        z=surface['generators'][int(coupled)]
        src=gaussian_source_coefficients(z,row,maximum_integrals=max(1,min(3000000,(limits['maximum_bytes']-reserved)//1024)))
        sources.append(src)
        mom=gaussian_operator_number_moments(z['matrix'],z['linear'],z['log_ground'],z['constant'],z['insertion'])
        reports.append(dict(states=count,retained_strength_au2=float(np.sum(src*src)),expected_strength_au2=mom['bank_norm']))
        # Group by exact auxiliary occupations: the electronic operator acts
        # only on physical coordinates and is an identity on the auxiliary.
        groups={}
        for i,word in enumerate(row[:,:n]):groups.setdefault(tuple(word),[]).append(i)
        sectors.append({key:np.asarray(indices,np.int64) for key,indices in groups.items()})
    starts=np.r_[0,np.cumsum([len(a) for a in words])];interactions=[]
    for s in range(ne):
        for t in range(s+1,ne):
            lam=g[:,s,t];constant=e[s,t]
            if constant==0 and not np.any(lam):continue
            bra,ket=plan[s],plan[t];inverse=np.linalg.inv(bra['transform'])
            mapping=(inverse@ket['transform'])*np.sqrt(ket['frequencies'])[None,:]/np.sqrt(bra['frequencies'])[:,None]
            shift=inverse@(ket['center']-bra['center'])
            gradient=np.zeros((3,n));gradient[0]=lam@ket['transform']
            model=HarmonicVibronicModel(ket['frequencies'],bra['frequencies'],mapping,shift,0.,
                np.array([constant+lam@ket['center'],0.,0.]),gradient)
            z=harmonic_gaussian_generator(model)
            scalar=model.transition_dipole_au[0]+z['ht_constant'][0]
            for key,ii in sectors[s].items():
                jj=sectors[t].get(key)
                if jj is None:continue
                available=limits['maximum_bytes']-reserved
                entries=max(1,int(available//48))
                value=gaussian_linear_on_lowering_closures(words[t][jj,n:],words[s][ii,n:],z,
                    scalar,z['ht_linear'][0],maximum_entries=entries)
                if np.max(abs(value.imag),initial=0)>1e-10:raise ArithmeticError('real electronic coupling acquired an imaginary part')
                value=value.real.copy();left=ii+starts[s];right=jj+starts[t]
                interactions.append((left,right,value));reserved+=value.nbytes+left.nbytes+right.nbytes
    operator=IndependentStateThermalOperator(diagonal,interactions,**limits)
    operator.auxiliary_sectors=sectors
    operator.occupation_words=words
    source=csc_matrix(np.concatenate(sources));expected=sum(a['expected_strength_au2'] for a in reports)
    retained=float(source.multiply(source).sum())
    return operator,source,dict(representation='independent-state eigenfunctions; exact auxiliary sectors',
        basis_budget=budget,states=reports,joint_states=operator.shape[0],sector_blocks=len(interactions),
        reserved_bytes=operator.reserved_bytes,source_strength_au2=retained,expected_source_strength_au2=expected,
        relative_source_strength_omission=max(0.,expected-retained)/max(expected,1e-300),
        hamiltonian_changed=False,optical_operator_changed=False,coefficient_pruning_used=False)


def independent_sector_profile(operator,sources,grid_cm,*,sigma_cm,maximum_steps,
        checkpoint_steps,relative_l1_tolerance,checkpoint_directory=None,
        checkpoint_operator_sha256=None,status_callback=None):
    """Sum the exact conserved auxiliary sectors without a wide thermal spectrum.

    Every retained source is included. Each nonzero polarization obeys the
    original quadrature tolerance; summing these absolute measures preserves
    the same relative tolerance for the complete thermal trace. A common
    Krylov space spanning all negative auxiliary energies is unnecessary.
    """
    import hashlib
    from pathlib import Path
    from scipy.linalg import eigh
    source=sources.toarray();total=np.zeros(len(grid_cm));reports=[]
    all_keys=sorted(set().union(*(s.keys() for s in operator.auxiliary_sectors)))
    for number,key in enumerate(all_keys):
        rows=[s.get(key,np.empty(0,np.int64)) for s in operator.auxiliary_sectors]
        starts=np.r_[0,np.cumsum([len(x) for x in rows])]
        diagonal=[a[ix][:,ix] for a,ix in zip(operator.diagonal,rows)]
        interactions=[]
        for left,right,value in operator.interactions:
            s=int(np.searchsorted(operator.starts,left[0],side='right')-1)
            t=int(np.searchsorted(operator.starts,right[0],side='right')-1)
            if len(rows[s]) and np.array_equal(left,rows[s]+operator.starts[s]):
                interactions.append((np.arange(len(rows[s]))+starts[s],np.arange(len(rows[t]))+starts[t],value))
        block=IndependentStateThermalOperator(diagonal,interactions,
            maximum_bytes=operator.reserved_bytes,maximum_states=operator.shape[0])
        selected=np.concatenate([x+operator.starts[s] for s,x in enumerate(rows)])
        src=source[selected]
        strength=float(np.sum(src*src))
        if strength==0:continue
        if block.shape[0]<=32:
            # A complete tiny eigensystem is exact and avoids 128-step
            # checkpoints for a sector with only one or two oscillator words.
            eigenvalue,eigenvector=eigh(block@np.eye(block.shape[0]))
            line=np.sum(abs(eigenvector.T@src)**2,axis=1)
            density=np.exp(-.5*((np.asarray(grid_cm)[:,None]-eigenvalue)/sigma_cm)**2)@line/(sigma_cm*np.sqrt(2*np.pi))
            report=dict(method='complete finite-sector eigensystem',states=block.shape[0],source_strength_au2=strength)
        else:
            tag=hashlib.sha256(np.asarray(key,np.int64).tobytes()).hexdigest()
            folder=None if checkpoint_directory is None else Path(checkpoint_directory)/('aux_'+tag)
            identity=None if checkpoint_operator_sha256 is None else hashlib.sha256((checkpoint_operator_sha256+tag).encode()).hexdigest()
            def update(event):
                if status_callback:status_callback(dict(event,auxiliary_sector=number,auxiliary_sectors=len(all_keys)))
            density,report=gaussian_lanczos_profile(block,np.zeros((1,3)),grid_cm,
                sigma_cm=sigma_cm,maximum_steps=maximum_steps,checkpoint_steps=checkpoint_steps,
                relative_l1_tolerance=relative_l1_tolerance,reduce_components=False,source_vectors=csc_matrix(src),
                checkpoint_directory=folder,checkpoint_operator_sha256=identity,status_callback=update)
        total+=density;reports.append(dict(auxiliary_occupations=list(key),quadrature=report))
    return total,dict(sectors=reports,all_retained_auxiliary_sectors_included=True,
        source_strength_au2=float(np.sum(source*source)),relative_l1_tolerance=relative_l1_tolerance)
