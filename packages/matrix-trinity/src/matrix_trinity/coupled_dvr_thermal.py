"""Common-basis DVR/thermal-bath operators for coupled vibronic spectra.

DVR kinetic, potentials and optical operators must be prepared by their
scientific owners. This module assembles their tensor product with the
existing purified harmonic bath; it never fits a molecular potential.
"""
import numpy as np
from numba import njit, prange
from scipy.sparse import csc_matrix, coo_matrix, csr_matrix, issparse, kron
from scipy.sparse.linalg import LinearOperator
from .coupled_optical import thermofield_optical_source_vectors
from .thermofield_lvc import gaussian_lanczos_profile, KB_CM_K


def _real_hermitian(value, label):
    a=np.asarray(value)
    if (np.iscomplexobj(a) or a.ndim!=2 or a.shape[0]!=a.shape[1]
            or not len(a) or not np.isfinite(a).all()
            or not np.allclose(a,a.T,atol=1e-10,rtol=0)):
        raise ValueError(f'{label}: finite real Hermitian matrix required')
    return np.asarray(a,float)


@njit(cache=True, parallel=True)
def _parallel_csr_block(data, indices, pointers, x):
    """CSR action on contiguous DVR blocks; rows are independent work units."""
    result=np.zeros((len(pointers)-1,x.shape[1]))
    for row in prange(len(pointers)-1):
        for entry in range(pointers[row],pointers[row+1]):
            value=data[entry];column=indices[entry]
            for k in range(x.shape[1]):
                result[row,k]+=value*x[column,k]
    return result


@njit(cache=True, parallel=True)
def _right_complement_csr(data, indices, pointers, x):
    """Apply the same bath factor to independent contiguous active rows."""
    result=np.empty((x.shape[0],len(pointers)-1))
    for active in prange(x.shape[0]):
        for row in range(len(pointers)-1):
            value=0.
            for entry in range(pointers[row],pointers[row+1]):
                value+=data[entry]*x[active,indices[entry]]
            result[active,row]=value
    return result


@njit(cache=True, parallel=True)
def _right_complement_selected(data, indices, pointers, x, rows):
    """Compute only structurally nonzero output columns of one tensor term."""
    result=np.empty((x.shape[0],len(rows)))
    for active in prange(x.shape[0]):
        for k in range(len(rows)):
            row=rows[k];value=0.
            for entry in range(pointers[row],pointers[row+1]):
                value+=data[entry]*x[active,indices[entry]]
            result[active,k]=value
    return result


@njit(cache=True, parallel=True)
def _add_selected_columns(result, rows, value):
    for active in prange(result.shape[0]):
        for k in range(len(rows)):
            result[active,rows[k]]+=value[active,k]


class CoupledDVRThermalOperator(LinearOperator):
    """Electronic-major (electronic, thermal bath, DVR) tensor operator.

    The bath contains no electronic origins and no promoted coordinate.
    The full DVR electronic operator includes origins, its kinetic energy
    once, and the promoted-coordinate electronic coupling. Kronecker
    matrices are applied as factors rather than expanded into a product CSR.
    """
    def __init__(self, bath, final_dvr_hamiltonian_cm, electronic_count, *,
                 maximum_states, maximum_bytes, mixed_terms=()):
        final=_real_hermitian(final_dvr_hamiltonian_cm,'final DVR operator')
        ne=int(electronic_count)
        if (ne<1 or final.shape[0]%ne or bath.shape[0]%ne
                or bath.shape[0]!=bath.shape[1] or not issparse(bath)):
            raise ValueError('compatible electronic/bath/DVR coefficient ordering required')
        self.bath=bath.tocsr();self.final=final;self.ne=ne
        asymmetry=self.bath-self.bath.T
        if (np.iscomplexobj(self.bath.data) or not np.isfinite(self.bath.data).all()
                or (asymmetry.nnz and np.max(abs(asymmetry.data))>1e-10)):
            raise ValueError('real Hermitian thermal bath required')
        self.nb=bath.shape[0]//ne;self.nl=final.shape[0]//ne
        self.mixed=[]
        for active,complement in mixed_terms:
            if np.iscomplexobj(active):
                raise ValueError('mixed tensor phases must be factored explicitly into real coefficients')
            a=np.asarray(active,float);b=complement.tocsr()
            if (a.shape!=final.shape or b.shape!=(self.nb,self.nb)
                    or not np.isfinite(a).all() or not np.isfinite(b.data).all()
                    or np.iscomplexobj(b.data)):
                raise ValueError('mixed DVR/bath factors must use the same real coefficient spaces')
            # Two real antisymmetric factors represent the two imaginary
            # momenta; their product is as Hermitian as two symmetric factors.
            symmetric=np.allclose(a,a.T,atol=1e-10,rtol=0)
            antisymmetric=np.allclose(a,-a.T,atol=1e-10,rtol=0)
            bs=b-b.T;ba=b+b.T
            if not ((symmetric and (not bs.nnz or max(abs(bs.data))<=1e-10))
                    or (antisymmetric and (not ba.nnz or max(abs(ba.data))<=1e-10))):
                raise ValueError('mixed tensor factors do not define a Hermitian operator')
            self.mixed.append((a,b))
        dim=ne*self.nb*self.nl
        required=dim*8*12+final.nbytes+self.bath.data.nbytes+self.bath.indices.nbytes+self.bath.indptr.nbytes
        required+=sum(a.nbytes+b.data.nbytes+b.indices.nbytes+b.indptr.nbytes for a,b in self.mixed)
        if dim>maximum_states or required>maximum_bytes:
            raise MemoryError('hybrid DVR/bath coefficient space exceeds declared state or workspace limit')
        # Thermal DVR copies introduce exact Kronecker zeros. Sparse actions
        # avoid multiplying those zeros; every nonzero coefficient is retained,
        # including arbitrarily small values. Dense factors keep the BLAS path.
        def action_factor(a):
            return csr_matrix(a) if np.count_nonzero(a) <= a.size//4 else a
        self._final_action=action_factor(self.final)
        # Zero factors are exact finite-basis zeros, not screened small terms.
        # The complete physical fields remain in self.mixed and reappear as
        # soon as the declared basis permits the corresponding matrix elements.
        self._mixed_actions=[(action_factor(a),b) for a,b in self.mixed
            if np.any(a) and np.any(b.data)]
        # A sparse bath factor can have many exactly empty rows at a given
        # weighted cutoff. Only that term's zero columns are bypassed: the
        # complete coefficient basis and all other interactions are retained.
        self._mixed_rows=[]
        for a,b in self._mixed_actions:
            rows=np.flatnonzero(np.diff(b.indptr)).astype(b.indices.dtype)
            self._mixed_rows.append(None if len(rows)==self.nb else rows)
        factors=[self._final_action]+[a for a,b in self._mixed_actions]
        required+=sum(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes
            for a in factors if issparse(a))
        required+=sum(rows.nbytes for rows in self._mixed_rows if rows is not None)
        if required>maximum_bytes:
            raise MemoryError('exact sparse DVR factors exceed declared workspace limit')
        self.reserved_bytes=int(required)
        super().__init__(dtype=np.dtype(float),shape=(dim,dim))

    def _matvec(self, vector):
        if np.iscomplexobj(vector):
            return self._matvec(np.real(vector))+1j*self._matvec(np.imag(vector))
        x=np.asarray(vector,float).reshape(self.ne,self.nb,self.nl)
        # Keep the active-by-bath layout contiguous for the complete sum.
        # The two layout changes occur once per action, not twice per term.
        bath=_parallel_csr_block(self.bath.data,self.bath.indices,self.bath.indptr,
            x.reshape(self.ne*self.nb,self.nl)).reshape(x.shape)
        active=np.ascontiguousarray(x.transpose(0,2,1).reshape(self.ne*self.nl,self.nb))
        result=np.ascontiguousarray(bath.transpose(0,2,1).reshape(self.ne*self.nl,self.nb))
        def left(a,value):
            if issparse(a):return _parallel_csr_block(a.data,a.indices,a.indptr,value)
            return a@value
        result+=left(self._final_action,active)
        for (a,b),rows in zip(self._mixed_actions,self._mixed_rows):
            if rows is None:
                intermediate=_right_complement_csr(b.data,b.indices,b.indptr,active)
                result+=left(a,intermediate)
            else:
                intermediate=_right_complement_selected(b.data,b.indices,b.indptr,active,rows)
                _add_selected_columns(result,rows,left(a,intermediate))
        return result.reshape(self.ne,self.nl,self.nb).transpose(0,2,1).ravel()

    def _rmatvec(self, vector):
        return self._matvec(vector)


def hybrid_optical_source_vectors(initial_lam_vector, dipole_operators_au,
        sam_derivatives_au, frequencies_cm, initial_gradient_cm, occupations,
        weights, budget, nuclear_bath_states):
    """One signed FC/HT source for a populated initial DVR eigenstate.

    The complete DVR dipole operator contains its constant and promoted HT
    terms. Only the SAM operator is purified here, with its residual-force
    translation. Neither operator is normalized separately.
    """
    mu=np.asarray(dipole_operators_au,float);phi=np.asarray(initial_lam_vector,float)
    if (mu.ndim!=4 or mu.shape[1]!=3 or mu.shape[2:]!=(len(phi),len(phi))
            or not np.isfinite(mu).all() or not np.isfinite(phi).all()
            or not np.isclose(phi@phi,1.,atol=1e-10,rtol=0)):
        raise ValueError('normalized common-basis DVR state and complete real dipole operators required')
    ne=len(mu);nl=len(phi);nb=int(nuclear_bath_states)
    sam,audit=thermofield_optical_source_vectors(np.zeros((ne,3)),sam_derivatives_au,
        frequencies_cm,initial_gradient_cm,occupations,weights,budget,nb)
    source=kron(sam,csc_matrix(phi[:,None]),format='csc')
    rows=[];cols=[];values=[]
    for e in range(ne):
        for a in range(3):
            amplitude=mu[e,a]@phi
            for l in np.flatnonzero(amplitude):
                rows.append(e*nb*nl+l);cols.append(a);values.append(amplitude[l])
    source+=coo_matrix((values,(rows,cols)),shape=(ne*nb*nl,3)).tocsc()
    return source,audit


def coupled_dvr_thermal_profile(operator, initial_dvr_hamiltonian_cm,
        dipole_operators_au, sam_derivatives_au, frequencies_cm,
        initial_gradient_cm, occupations, weights, budget, grid_cm, *,
        temperature_K, initial_state_count, sigma_cm, maximum_steps,
        checkpoint_steps, relative_l1_tolerance):
    """Exact finite-DVR initial thermal trace with a purified harmonic bath.

    Resolve the auxiliary DVR copy into its initial eigenstates. Its blocks
    are independent: evaluating each occupied block avoids materializing
    an extra tensor dimension, and preserves the exact same thermal trace.
    Unretained initial probability is reported, never renormalized away.
    """
    if not isinstance(operator,CoupledDVRThermalOperator):
        raise TypeError('qualified common-basis hybrid operator required')
    initial=_real_hermitian(initial_dvr_hamiltonian_cm,'initial DVR operator')
    if initial.shape!=(operator.nl,operator.nl):
        raise ValueError('initial and final DVR coefficient bases differ')
    energies,vectors=np.linalg.eigh(initial)
    if temperature_K<0 or not np.isfinite(temperature_K):
        raise ValueError('finite nonnegative temperature required')
    if temperature_K:
        population=np.exp(-(energies-energies[0])/(KB_CM_K*temperature_K));population/=population.sum()
    else:
        population=np.zeros(len(energies));population[0]=1.
    if isinstance(initial_state_count,bool) or not isinstance(initial_state_count,int) or not 1<=initial_state_count<=len(energies):
        raise ValueError('explicit retained initial DVR level count required')
    grid=np.asarray(grid_cm,float);total=np.zeros(len(grid));sectors=[];strength=0.
    for i in range(initial_state_count):
        if population[i]==0:continue
        sources,optical=hybrid_optical_source_vectors(vectors[:,i],dipole_operators_au,
            sam_derivatives_au,frequencies_cm,initial_gradient_cm,occupations,
            weights,budget,operator.nb)
        sources*=np.sqrt(population[i])
        profile,checks=gaussian_lanczos_profile(operator,np.zeros((operator.ne,3)),
            grid+energies[i],sigma_cm=sigma_cm,maximum_steps=maximum_steps,
            checkpoint_steps=checkpoint_steps,relative_l1_tolerance=relative_l1_tolerance,
            source_vectors=sources,reduce_components=False)
        total+=profile;strength+=float(sources.multiply(sources).sum())
        sectors.append(dict(initial_level=i,energy_cm=float(energies[i]),population=float(population[i]),
                            optical_source_audit=optical,quadrature=checks))
    return total,dict(initial_energies_cm=energies,initial_populations=population,
        retained_initial_probability=float(population[:initial_state_count].sum()),
        all_initial_levels_retained=initial_state_count==len(energies),
        source_strength_au2=strength,sectors=sectors,
        thermal_representation='purified harmonic bath and resolved independent auxiliary DVR sectors',
        renormalized_retained_population=False,expanded_Kronecker_matrix=False)
