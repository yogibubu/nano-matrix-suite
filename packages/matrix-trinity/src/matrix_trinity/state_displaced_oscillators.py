"""State-displaced thermal oscillator bases for the same quadratic LVC field.

Translations change the Galerkin subspace, not the physical Hamiltonian.
Every electronic block has an orthonormal displaced product basis. Interblock
Gaussian overlaps are projected as supplied, never made artificially unitary.
"""
import numpy as np
from numba import njit,prange
from scipy.sparse import csc_matrix,csr_matrix
from scipy.sparse.linalg import LinearOperator
from .periodic_coupled_bath import oscillator_displacement
from .thermofield_lvc import _counts,_occupations,weighted_thermofield_hamiltonian
from .quadratic_thermofield import quadratic_thermofield_parameters,weighted_quadratic_residual
from .coupled_optical import thermofield_optical_source_vectors


@njit(cache=True,parallel=True)
def _product_linear(left,right,overlap,moment,constant,linear):
    out=np.empty((len(left),len(right),len(constant)),np.float64)
    for i in prange(len(left)):
        for j in range(len(right)):
            product=1.
            for a in range(len(constant)):out[i,j,a]=constant[a]
            for k in range(left.shape[1]):
                n=left[i,k];m=right[j,k];value=overlap[k,n,m]
                inserted=moment[k,n,m]*product
                for a in range(len(constant)):
                    out[i,j,a]=out[i,j,a]*value+linear[k,a]*inserted
                product*=value
    return out


def displaced_linear_product(left,right,shift,constant,linear,*,maximum_bytes):
    """Exact <n|D(shift)[constant + linear.q]|m> for selected product words.

    Reuse the existing one-dimensional Weyl matrix and oscillator ladder
    insertion, including the m+1 exterior intermediate. Multiplication avoids
    division by zero overlaps and retains every nonzero supplied coefficient.
    """
    left=np.asarray(left);right=np.asarray(right);shift=np.asarray(shift,float)
    constant=np.atleast_1d(np.asarray(constant,float));linear=np.asarray(linear,float)
    if (left.ndim!=2 or right.ndim!=2 or left.shape[1]!=right.shape[1]
            or not len(left) or not len(right) or left.dtype.kind not in 'iu'
            or right.dtype.kind not in 'iu' or np.any(left<0) or np.any(right<0)
            or shift.shape!=(left.shape[1],) or linear.shape!=(len(shift),len(constant))
            or not all(np.isfinite(a).all() for a in (shift,constant,linear))):
        raise ValueError('finite displacement/operators and compatible integer oscillator words required')
    size=int(max(np.max(left,initial=0),np.max(right,initial=0)))+2
    required=(len(left)*len(right)*len(constant)+2*len(shift)*size*size)*8
    if required>maximum_bytes:raise MemoryError('displaced Gaussian matrix exceeds declared workspace')
    tables=np.empty((len(shift),size,size));moments=np.empty_like(tables)
    words=np.arange(size,dtype=np.int64)[:,None];phase=(-1j)**np.arange(size)
    q=np.diag(np.sqrt(np.arange(1,size)/2),1);q=q+q.T
    for k,value in enumerate(shift):
        # Quarter-period phase rotation converts exp(i*c*q) into exp(-i*c*p).
        displacement=phase[:,None]*oscillator_displacement(words,[value])*phase.conj()[None,:]
        if np.max(abs(displacement.imag),initial=0)>1e-12:
            raise ArithmeticError('real coordinate translation acquired an imaginary component')
        tables[k]=displacement.real;moments[k]=tables[k]@q
    return _product_linear(left,right,tables,moments,constant,linear)


class StateDisplacedThermalOperator(LinearOperator):
    """Sparse diagonal electronic blocks and exact dense Gaussian couplings."""
    def __init__(self,diagonal,pairs,*,maximum_states,maximum_bytes):
        self.diagonal=tuple(csr_matrix(a) for a in diagonal);self.ne=len(self.diagonal)
        self.nb=self.diagonal[0].shape[0];self.pairs=dict(pairs)
        if any(a.shape!=(self.nb,self.nb) for a in self.diagonal):
            raise ValueError('matching electronic coefficient spaces required')
        if any(not 0<=i<j<self.ne or a.shape!=(self.nb,self.nb)
                or not np.isfinite(a).all() for (i,j),a in self.pairs.items()):
            raise ValueError('finite ordered interblock coupling matrices required')
        required=sum(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes for a in self.diagonal)
        required+=sum(a.nbytes for a in self.pairs.values())+12*self.ne*self.nb*8
        if self.ne*self.nb>maximum_states or required>maximum_bytes:
            raise MemoryError('state-displaced coefficient space exceeds declared resources')
        self.reserved_bytes=int(required)
        super().__init__(dtype=np.dtype(float),shape=(self.ne*self.nb,self.ne*self.nb))

    def _matvec(self,vector):
        if np.iscomplexobj(vector):return self._matvec(vector.real)+1j*self._matvec(vector.imag)
        x=np.asarray(vector,float).reshape(self.ne,self.nb)
        result=np.array([a@x[e] for e,a in enumerate(self.diagonal)])
        for (i,j),value in self.pairs.items():
            result[i]+=value@x[j];result[j]+=value.T@x[i]
        return result.ravel()


def assemble_state_displaced_harmonic(initial,final,optical,temperature,weights,budget,limits):
    """Prepare the entirely harmonic pilot, with an exact initial Gibbs vacuum.

    The positive S0 oscillators define each numerical basis. Their centres
    balance the state-specific force against that reference curvature; no
    minimum or real frequency is inferred from an unstable final potential.
    """
    f=np.asarray(initial['frequencies_cm'],float);g0=np.asarray(initial['linear_cm'],float)
    hf=np.asarray(final['dvr_hamiltonian_cm'],float);ne=len(hf);nm=len(f)
    if (np.asarray(initial['dvr_hamiltonian_cm']).shape!=(1,1)
            or hf.shape!=(ne,ne) or any(np.any(np.asarray(packet[key]))
                for packet in (initial,final) for key in
                ('dvr_mixed_potential_cm','dvr_mixed_momentum_imag_cm'))):
        raise ValueError('harmonic pilot requires a scalar identity factor and no DVR interactions')
    g=np.asarray(final['linear_couplings_cm'],float).reshape(nm,ne,ne)
    origin=hf-float(np.asarray(initial['dvr_hamiltonian_cm'])[0,0])*np.eye(ne)
    ft,e,gt,q,p,occupation=quadratic_thermofield_parameters(f,origin,g,
        final['potential_cm'],final['kinetic_cm'],g0,temperature)
    centres=-(np.diagonal(g,axis1=1,axis2=2).T-g0)/f
    offsets=np.concatenate((centres*np.sqrt(occupation+1),-centres*np.sqrt(occupation)),axis=1)
    weights=np.asarray(weights,np.int64);count=int(_counts(weights,int(budget))[0,int(budget)])
    if ne*count>limits['maximum_states']:raise MemoryError('state-displaced basis exceeds state limit')
    words=_occupations(weights,int(budget),_counts(weights,int(budget)))
    diagonal=[];reserved=12*ne*count*8
    for s,delta in enumerate(offsets):
        fullq=np.diag(ft)+q[s]
        linear=gt[:,s,s]+fullq@delta
        constant=float(e[s,s]+gt[:,s,s]@delta+.5*delta@fullq@delta)
        base,_=weighted_thermofield_hamiltonian(ft,np.array([[constant]]),linear[:,None,None],
            weights,budget,maximum_states=limits['maximum_states'],maximum_bytes=limits['maximum_bytes']-reserved)
        residual,_=weighted_quadratic_residual(q[s],p[s],weights,budget,
            maximum_states=limits['maximum_states'],maximum_bytes=limits['maximum_bytes']-reserved)
        block=base+residual;diagonal.append(block)
        reserved+=block.data.nbytes+block.indices.nbytes+block.indptr.nbytes
    pairs={}
    for i in range(ne):
        for j in range(i+1,ne):
            if e[i,j]==0 and not np.any(gt[:,i,j]):continue
            constant=float(e[i,j]+gt[:,i,j]@offsets[j])
            value=displaced_linear_product(words,words,offsets[j]-offsets[i],[constant],
                gt[:,i,j,None],maximum_bytes=limits['maximum_bytes']-reserved)[:,:,0]
            pairs[i,j]=value;reserved+=value.nbytes
    operator=StateDisplacedThermalOperator(diagonal,pairs,**limits)
    mu=np.asarray(optical['dvr_dipoles_au'],float).reshape(ne,3)
    derivative=np.asarray(optical['sam_derivatives_au'],float).reshape(nm,ne,3)
    constants=mu-np.einsum('kea,k->ea',derivative,g0/f)
    thermal_derivative=np.concatenate((derivative*np.sqrt(occupation+1)[:,None,None],
        derivative*np.sqrt(occupation)[:,None,None]),axis=0)
    source=np.empty((ne,count,3));vacuum=np.zeros((1,2*nm),np.int64)
    for s in range(ne):
        source[s]=displaced_linear_product(words,vacuum,-offsets[s],constants[s],thermal_derivative[:,s],
            maximum_bytes=limits['maximum_bytes']-operator.reserved_bytes)[:,0]
    _,closure=thermofield_optical_source_vectors(mu,derivative,f,g0,occupation,weights,budget,count)
    expected=np.asarray(closure['expected_strength_by_polarization_au2'])
    source=source.reshape(ne*count,3);actual=np.sum(source*source,axis=0)
    if np.any(actual>expected+1e-8*np.maximum(expected,1.)):
        raise ArithmeticError('displaced sources violate the complete optical strength rule')
    audit=dict(nuclear_states=count,joint_states=ne*count,budget=budget,weights=weights.tolist(),
        reserved_bytes=operator.reserved_bytes,representation='state-displaced initial-frequency oscillators',
        centres_physical=centres.tolist(),thermal_offsets=offsets.tolist(),
        expected_strength_by_polarization_au2=expected.tolist(),retained_strength_by_polarization_au2=actual.tolist(),
        relative_source_strength_omission=float(max(0.,expected.sum()-actual.sum())/max(expected.sum(),1e-300)),
        source_strength_au2=float(actual.sum()),normalization_changed=False,
        coefficient_pruning_used=False,operator_products_projected_before_truncation=True)
    return operator,csc_matrix(source),audit


def independent_vg_harmonic_models(initial,final,optical):
    """Existing analytic harmonic models for an uncoupled VG reference.

    Complete both displaced quadratics and evaluate the optical intercept at
    the initial minimum. The diagonal-force displacement is (g_s-g_0)/omega;
    the gap between completed minima is E_s-(g_s^2-g_0^2)/(2*omega), summed
    over modes. This conversion performs no finite occupation truncation.
    """
    from .vibronic_harmonic import HarmonicVibronicModel
    f=np.asarray(initial['frequencies_cm'],float);g0=np.asarray(initial['linear_cm'],float)
    energy=np.asarray(final['dvr_hamiltonian_cm'],float);ne=len(energy)
    g=np.asarray(final['linear_couplings_cm'],float).reshape(len(f),ne,ne)
    off=g.copy();off[:,np.arange(ne),np.arange(ne)]=0.
    if (np.any(off) or not np.array_equal(energy,np.diag(np.diag(energy)))
            or not np.allclose(final['potential_cm'],np.diag(f),atol=1e-7,rtol=0)
            or not np.allclose(final['kinetic_cm'],np.diag(f),atol=1e-7,rtol=0)):
        raise ValueError('uncoupled common-curvature VG fields required')
    mu=np.asarray(optical['dvr_dipoles_au'],float).reshape(ne,3)
    derivative=np.asarray(optical['sam_derivatives_au'],float).reshape(len(f),ne,3)
    models=[]
    for s in range(ne):
        force=g[:,s,s];gap=float(energy[s,s]-np.asarray(initial['dvr_hamiltonian_cm'])[0,0]
            -.5*np.sum((force*force-g0*g0)/f))
        models.append(HarmonicVibronicModel(f,f,np.eye(len(f)),(force-g0)/f,gap,
            mu[s]-derivative[:,s].T@(g0/f),derivative[:,s].T))
    return models


def independent_quadratic_harmonic_models(initial,final,optical):
    """Exact Gaussian models for stable uncoupled common-frame quadratics.

    This is an affine change of representation, not a curvature replacement.
    It includes residual forces, both supplied metrics and the complete linear
    optical field. An explicit DVR or electronic coupling is rejected.
    """
    from .common_quadratic_correlation import _oscillators
    from .vibronic_harmonic import HarmonicVibronicModel
    f=np.asarray(initial['frequencies_cm'],float);nm=len(f)
    g0=np.asarray(initial['linear_cm'],float)
    energy=np.asarray(final['dvr_hamiltonian_cm'],float);ne=len(energy)
    g=np.asarray(final['linear_couplings_cm'],float).reshape(nm,ne,ne)
    off=g.copy();off[:,np.arange(ne),np.arange(ne)]=0.
    if (np.any(off) or not np.array_equal(energy,np.diag(np.diag(energy)))
            or np.asarray(initial['dvr_hamiltonian_cm']).shape!=(1,1)
            or any(np.any(np.asarray(packet[k])) for packet in (initial,final)
                   for k in ('dvr_mixed_potential_cm','dvr_mixed_momentum_imag_cm'))):
        raise ValueError('uncoupled entirely harmonic coefficient fields required')
    mu=np.asarray(optical['dvr_dipoles_au'],float).reshape(ne,3)
    derivative=np.asarray(optical['sam_derivatives_au'],float).reshape(nm,ne,3)
    center0=-g0/f;models=[]
    for s in range(ne):
        q=np.asarray(final['potential_cm'][s],float)
        p=np.asarray(final['kinetic_cm'][s],float)
        frequency,transform=_oscillators(q,p)
        center=-np.linalg.solve(q,g[:,s,s])
        inverse=np.linalg.inv(transform)
        mapping=(inverse*np.sqrt(f)[None,:])/np.sqrt(frequency)[:,None]
        shift=inverse@(center0-center)
        gap=float(energy[s,s]-np.asarray(initial['dvr_hamiltonian_cm'])[0,0]
            +.5*g[:,s,s]@center-.5*g0@center0)
        models.append(HarmonicVibronicModel(f,frequency,mapping,shift,gap,
            mu[s]+derivative[:,s].T@center0,derivative[:,s].T))
    return models
