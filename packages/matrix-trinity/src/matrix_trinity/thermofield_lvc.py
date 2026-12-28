"""Stationary thermal LVC spectra in a complete weighted oscillator space.

The doubled-vacuum spectral measure equals the original harmonic thermal
trace. Finite occupation and Krylov spaces are numerical approximations;
convergence must be checked for the molecular application.
"""
import numpy as np
from numba import njit, prange
from scipy.sparse import csr_matrix
from scipy.linalg import eigh_tridiagonal

KB_CM_K = .6950348004861274


def thermofield_parameters(frequencies_cm, origins_cm, gradients_cm,
                          initial_gradient_cm, temperature_K):
    """Shift to the initial minimum, then purify the exact thermal density."""
    f=np.asarray(frequencies_cm,float);e=np.asarray(origins_cm,float)
    g=np.asarray(gradients_cm,float);g0=np.asarray(initial_gradient_cm,float)
    if (f.ndim!=1 or np.any(f<=0) or g.shape!=(len(f),len(e),len(e))
            or e.shape!=(len(e),len(e)) or g0.shape!=f.shape
            or not all(np.all(np.isfinite(x)) for x in (f,e,g,g0))
            or temperature_K<0 or not np.isfinite(temperature_K)):
        raise ValueError('finite positive frequencies, Hermitian fields and nonnegative temperature required')
    if not np.allclose(g,g.swapaxes(1,2),atol=1e-12,rtol=0) or not np.allclose(e,e.T,atol=1e-12,rtol=0):
        raise ValueError('real Hermitian LVC fields required')
    relative=g-g0[:,None,None]*np.eye(len(e))
    shifted=e-np.einsum('k,kij->ij',g0/f,relative)
    thermal=np.zeros_like(f) if temperature_K==0 else 1/np.expm1(f/(KB_CM_K*temperature_K))
    doubled=np.concatenate((relative*np.sqrt(thermal+1)[:,None,None],relative*np.sqrt(thermal)[:,None,None]))
    return np.r_[f,-f],shifted,doubled,thermal


@njit(cache=True)
def _counts(weights,budget):
    dp=np.ones((len(weights)+1,budget+1),np.int64)
    for a in range(len(weights)-1,-1,-1):
        for r in range(budget+1):
            dp[a,r]=dp[a+1,r]+(dp[a,r-weights[a]] if r>=weights[a] else 0)
            if dp[a,r]<0 or dp[a,r]>2000000000:
                raise ValueError('weighted oscillator space exceeds the supported count')
    return dp


@njit(cache=True)
def _unrank_row(index,weights,budget,dp):
    state=np.zeros(len(weights),np.int16);remaining=budget
    for a in range(len(weights)):
        value=0
        while index>=dp[a+1,remaining-weights[a]*value]:
            index-=dp[a+1,remaining-weights[a]*value];value+=1
        state[a]=value;remaining-=weights[a]*value
    return state


@njit(cache=True,parallel=True)
def _occupations(weights,budget,dp):
    n=dp[0,budget];states=np.zeros((n,len(weights)),np.int16)
    for row in prange(n):states[row]=_unrank_row(row,weights,budget,dp)
    return states


@njit(cache=True)
def _rank(state,weights,budget,dp,changed,increment):
    index=0;remaining=budget
    for a in range(len(weights)):
        number=state[a]+(increment if a==changed else 0)
        for value in range(number):index+=dp[a+1,remaining-weights[a]*value]
        remaining-=weights[a]*number
    return index


@njit(cache=True,parallel=True)
def _row_counts(states,weights,budget,e,g):
    n=len(states);ne=len(e);counts=np.empty(n*ne,np.int64)
    for row in prange(n):
        used=0
        for k in range(len(weights)):used+=weights[k]*states[row,k]
        for a in range(ne):
            count=1
            for b in range(ne):
                if a!=b and e[a,b]!=0:count+=1
            for k in range(len(weights)):
                degree=(1 if states[row,k]>0 else 0)+(1 if used+weights[k]<=budget else 0)
                for b in range(ne):
                    if g[k,a,b]!=0:count+=degree
            counts[a*n+row]=count
    return counts


@njit(cache=True,parallel=True)
def _fill(states,weights,budget,dp,f,e,g,pointers,indices,data):
    n=len(states);ne=len(e)
    for row in prange(n):
        used=0;harmonic=0.
        for k in range(len(weights)):
            used+=weights[k]*states[row,k];harmonic+=f[k]*states[row,k]
        for a in range(ne):
            pos=pointers[a*n+row];indices[pos]=a*n+row;data[pos]=harmonic+e[a,a];pos+=1
            for b in range(ne):
                if a!=b and e[a,b]!=0:
                    indices[pos]=b*n+row;data[pos]=e[a,b];pos+=1
            for k in range(len(weights)):
                if not np.any(g[k,a]!=0):continue
                for inc in (-1,1):
                    if inc==-1 and states[row,k]==0:continue
                    if inc==1 and used+weights[k]>budget:continue
                    target=_rank(states[row],weights,budget,dp,k,inc)
                    q=np.sqrt((states[row,k]+(1 if inc==1 else 0))/2.)
                    for b in range(ne):
                        if g[k,a,b]!=0:
                            indices[pos]=b*n+target;data[pos]=g[k,a,b]*q;pos+=1


def weighted_thermofield_hamiltonian(frequencies_cm,origins_cm,gradients_cm,weights,budget,
                                    *,maximum_states=30000000,maximum_bytes=64*1024**3):
    """Project every supplied coefficient into the declared complete basis."""
    f=np.asarray(frequencies_cm,float);e=np.asarray(origins_cm,float);g=np.asarray(gradients_cm,float)
    weights=np.asarray(weights,np.int64)
    if (weights.shape!=f.shape or np.any(weights<1) or budget<0 or int(budget)!=budget
            or g.shape!=(len(f),len(e),len(e))):raise ValueError('consistent field and positive integer weights required')
    dp=_counts(weights,int(budget));n=int(dp[0,budget]);dim=n*len(e)
    if dim>maximum_states or n*len(f)*2>maximum_bytes:raise MemoryError('declared oscillator basis exceeds resource guard')
    states=_occupations(weights,int(budget),dp)
    counts=_row_counts(states,weights,int(budget),e,g)
    ptr=np.r_[0,np.cumsum(counts)];nnz=int(ptr[-1]);index_dtype=np.int32 if max(dim,nnz)<2**31 else np.int64
    required=nnz*(8+np.dtype(index_dtype).itemsize)+ptr.nbytes+states.nbytes+dim*8*8
    if required>maximum_bytes:raise MemoryError('declared sparse construction and workspace exceed resource guard')
    indices=np.empty(nnz,index_dtype);data=np.empty(nnz,float)
    _fill(states,weights,int(budget),dp,f,e,g,ptr,indices,data)
    matrix=csr_matrix((data,indices,ptr),shape=(dim,dim));matrix.sort_indices()
    return matrix,dict(nuclear_states=n,joint_states=dim,nonzeros=nnz,budget=int(budget),weights=weights.tolist(),
        reserved_bytes=int(required),coefficient_pruning_used=False,finite_basis_convergence_certified=False)


@njit(cache=True,parallel=True)
def _csr_action(data,indices,ptr,x):
    y=np.empty(len(x),np.float64)
    for i in prange(len(x)):
        total=0.
        for j in range(ptr[i],ptr[i+1]):total+=data[j]*x[indices[j]]
        y[i]=total
    return y


@njit(cache=True,parallel=True)
def _recurrence(w,q,old,beta):
    alpha=0.
    for i in prange(len(q)):
        w[i]-=beta*old[i];alpha+=q[i]*w[i]
    norm=0.
    for i in prange(len(q)):
        w[i]-=alpha*q[i];norm+=w[i]*w[i]
    return alpha,np.sqrt(norm)


@njit(cache=True, parallel=True)
def _gaussian_spectral_grid(nodes, strengths, grid, sigma):
    """Evaluate every nonzero binary64 Gaussian without dense grid-node arrays."""
    result=np.empty(len(grid));normalization=np.sqrt(2*np.pi)*sigma
    for row in prange(len(grid)):
        # exp(-800) is exactly zero in binary64. The conservative 40-sigma
        # interval retains even subnormal tails; it is not a spectral cutoff.
        first=np.searchsorted(nodes,grid[row]-40.*sigma)
        last=np.searchsorted(nodes,grid[row]+40.*sigma,side='right')
        value=0.
        for k in range(first,last):
            z=(grid[row]-nodes[k])/sigma
            value+=np.exp(-.5*z*z)*strengths[k]
        result[row]=value/normalization
    return result


def gaussian_lanczos_profile(matrix, electronic_sources, grid_cm, *,sigma_cm=50.,
                             maximum_steps=2400,checkpoint_steps=128,relative_l1_tolerance=1e-5,
                             status_callback=None,reduce_components=True,source_vectors=None,
                             checkpoint_directory=None,checkpoint_operator_sha256=None,channel_indices=None):
    """Three-vector stationary Gauss-Lanczos quadrature over the whole grid.

    This profile counterpart uses the same recurrence and positive Gaussian
    quadrature as vibronic_sparse.lanczos_gaussian_spectral_density. Successive
    checks are numerical evidence, not a rigorous matrix-function error bound.
    Independent finite-eigensystem/Chebyshev checks and basis convergence remain
    the application's responsibility.
    """
    grid=np.asarray(grid_cm,float);sources=np.asarray(electronic_sources,float)
    if matrix.shape[0]%len(sources) or grid.ndim!=1 or np.any(np.diff(grid)<=0) or sigma_cm<=0:
        raise ValueError('matching electronic sources, increasing grid and positive linewidth required')
    n=matrix.shape[0]//len(sources);full=np.zeros(len(grid));reports=[]
    # FC uses the electronic vacuum amplitudes. HT and contracted DVR sources
    # retain arbitrary nuclear insertions in exactly the same coefficient basis.
    if source_vectors is None:
        source_positions=[np.arange(len(sources))[sources[:,a]!=0]*n for a in range(sources.shape[1])]
        source_values=[sources[sources[:,a]!=0,a] for a in range(sources.shape[1])]
    else:
        from scipy.sparse import csc_matrix
        packet=csc_matrix(source_vectors)
        if (packet.shape!=(matrix.shape[0],sources.shape[1]) or np.iscomplexobj(packet.data)
                or not np.isfinite(packet.data).all()):
            raise ValueError('real finite optical sources must use the full Hamiltonian coefficient basis')
        packet.sum_duplicates();packet.eliminate_zeros()
        source_positions=[packet.indices[packet.indptr[a]:packet.indptr[a+1]] for a in range(packet.shape[1])]
        source_values=[packet.data[packet.indptr[a]:packet.indptr[a+1]] for a in range(packet.shape[1])]
    # Independent polarizations share the complete source-bound cache identity.
    # Selection is an execution task, never a replacement of optical fields.
    selected=tuple(range(sources.shape[1])) if channel_indices is None else tuple(channel_indices)
    if (not selected or len(set(selected))!=len(selected)
            or any(isinstance(c,(bool,np.bool_)) or not isinstance(c,(int,np.integer))
                or not 0<=c<sources.shape[1] for c in selected)):
        raise ValueError('distinct in-range optical channel indices required')
    from scipy.sparse import isspmatrix_csr
    is_csr=isspmatrix_csr(matrix)
    if reduce_components and not is_csr:
        raise ValueError('matrix-free operators require an explicit unreduced spectral calculation')
    if reduce_components and matrix.shape[0]>10000:
        # Exactly disconnected symmetry/spectator sectors never communicate.
        # Restriction to their connected blocks changes no matrix element.
        from scipy.sparse.csgraph import breadth_first_order
        membership=np.full(matrix.shape[0],-1,np.int32);blocks=[]
        for channel in selected:
            positions=source_positions[channel];amplitudes=source_values[channel]
            for position in positions:
                if membership[position]<0:
                    selected=breadth_first_order(matrix,int(position),directed=True,return_predecessors=False)
                    membership[selected]=len(blocks);blocks.append(selected)
            ids=np.unique(membership[positions])
            for block_id in ids:
                selected=blocks[block_id]
                packet=np.zeros(len(selected));lookup={int(x):j for j,x in enumerate(selected)}
                for position,amplitude in zip(positions,amplitudes):
                    if membership[position]==block_id:packet[lookup[int(position)]]=amplitude
                bound=float(packet@packet)/(np.sqrt(2*np.pi)*sigma_cm)
                if bound<1e-18:
                    reports.append(dict(channel=channel,component=int(block_id),omitted_density_bound_per_cm=bound));continue
                submatrix=matrix[selected][:,selected].tocsr()
                def callback(value):
                    if status_callback:status_callback(dict(value,channel=channel,component=int(block_id)))
                density,checks=gaussian_lanczos_profile(submatrix,packet[:,None],grid,
                    sigma_cm=sigma_cm,maximum_steps=maximum_steps,checkpoint_steps=checkpoint_steps,
                    relative_l1_tolerance=relative_l1_tolerance,status_callback=callback,reduce_components=False)
                full+=density
                reports.append(dict(channel=channel,component=int(block_id),component_states=len(selected),checks=checks))
                del submatrix,packet,lookup
        return full,reports
    cache_identity=None
    if checkpoint_directory is not None:
        if reduce_components:raise ValueError('recurrence checkpoints require the explicit unreduced operator')
        from .thermal_checkpoint import checkpoint_identity,load_checkpoint,save_checkpoint
        cache_identity=checkpoint_identity(checkpoint_operator_sha256,
            dict(shape=matrix.shape,sigma_cm=sigma_cm,maximum_steps=maximum_steps,
                checkpoint_steps=checkpoint_steps,relative_l1_tolerance=relative_l1_tolerance),
            [grid]+[x for pair in zip(source_positions,source_values) for x in pair])
    for channel in selected:
        source=source_values[channel];norm2=float(source@source)
        if norm2/(np.sqrt(2*np.pi)*sigma_cm)<1e-18:
            reports.append(dict(channel=channel,omitted_density_bound_per_cm=norm2/(np.sqrt(2*np.pi)*sigma_cm)));continue
        name=f'channel_{channel}'
        saved=None if cache_identity is None else load_checkpoint(checkpoint_directory,name+'_complete',cache_identity)
        if saved is not None:
            arrays,record=saved
            if arrays['density'].shape!=grid.shape:raise ValueError('cached channel grid differs')
            full+=arrays['density'];reports.append(record)
            if status_callback:status_callback(dict(channel=channel,checkpoint_reused=True,**record['checks'][-1]))
            continue
        q=np.zeros(matrix.shape[0]);q[source_positions[channel]]=source/np.sqrt(norm2)
        old=np.zeros_like(q);previous_beta=0.;aa=[];bb=[];previous=None;stable=0;checks=[];first_step=1
        saved=None if cache_identity is None else load_checkpoint(checkpoint_directory,name+'_state',cache_identity)
        if saved is not None:
            arrays,record=saved;done=record['steps_done']
            if (arrays['q'].shape!=q.shape or arrays['old'].shape!=q.shape
                    or arrays['previous'].shape!=grid.shape or len(arrays['aa'])!=done
                    or len(arrays['bb'])!=done or not 0<done<maximum_steps):
                raise ValueError('incompatible saved Lanczos recurrence')
            q=arrays['q'];old=arrays['old'];previous=arrays['previous']
            aa=arrays['aa'].tolist();bb=arrays['bb'].tolist();norm2=record['norm2']
            previous_beta=record['previous_beta'];stable=record['stable'];checks=record['checks'];first_step=done+1
        for step in range(first_step,maximum_steps+1):
            w=(_csr_action(matrix.data,matrix.indices,matrix.indptr,q)
               if is_csr else np.asarray(matrix@q,float))
            alpha,beta=_recurrence(w,q,old,previous_beta);aa.append(alpha)
            breakdown=beta<1e-10
            if step%checkpoint_steps==0 or breakdown or step==maximum_steps:
                nodes,vectors=eigh_tridiagonal(np.asarray(aa),np.asarray(bb),check_finite=False)
                strength=norm2*vectors[0]**2
                density=_gaussian_spectral_grid(nodes,strength,grid,sigma_cm)
                delta=float(np.trapz(abs(density-previous),grid)/norm2) if previous is not None else None
                checks.append(dict(steps=step,relative_l1_change=delta,quadrature_strength=float(sum(strength))))
                stable=stable+1 if delta is not None and delta<relative_l1_tolerance else 0
                converged=breakdown or stable>=2
                report=dict(channel=channel,steps=step,checks=checks,numerical_convergence_observed=True)
                if cache_identity is not None:
                    if converged:
                        save_checkpoint(checkpoint_directory,name+'_complete',cache_identity,dict(density=density),report)
                    elif step<maximum_steps:
                        # Save the next three-vector recurrence exactly. A
                        # restart keeps both spectral checks and the remaining
                        # iteration budget; it never restarts the propagation.
                        save_checkpoint(checkpoint_directory,name+'_state',cache_identity,
                            dict(q=w/beta,old=q,aa=np.array(aa),bb=np.array(bb+[beta]),previous=density),
                            dict(steps_done=step,previous_beta=float(beta),norm2=norm2,stable=stable,checks=checks))
                if status_callback:status_callback(dict(channel=channel,**checks[-1]))
                if converged:
                    full+=density;reports.append(report);break
                previous=density
            if step==maximum_steps:raise RuntimeError('stationary Lanczos profile has not converged')
            bb.append(beta);old,q=q,w/beta;previous_beta=beta
    return full,reports


def analytic_harmonic_fc_profile(frequencies_cm,origins_cm,gradients_cm,initial_gradient_cm,
                                  strengths,temperature_K,grid_cm,*,sigma_cm=50.,dt_fs=.125,nt=8193):
    """Exact common-curvature harmonic thermal FC reference, on an arbitrary grid."""
    f=np.asarray(frequencies_cm,float);e=np.asarray(origins_cm,float);g=np.asarray(gradients_cm,float)
    g0=np.asarray(initial_gradient_cm,float);grid=np.asarray(grid_cm,float)
    occupation=1/np.expm1(f/(KB_CM_K*temperature_K)) if temperature_K else np.zeros_like(f)
    phase=2*np.pi*2.99792458e-5;times=np.arange(nt)*dt_fs;tau=phase*times
    correlation=np.zeros(nt,complex)
    for s,strength in enumerate(strengths):
        displacement=(g[:,s]-g0)**2/(2*f*f)
        origin=e[s]+np.sum((g0*g0-g[:,s]**2)/(2*f))
        exponent=np.sum(displacement[:,None]*((occupation+1)[:,None]*(np.exp(-1j*f[:,None]*tau)-1)+occupation[:,None]*(np.exp(1j*f[:,None]*tau)-1)),axis=0)
        correlation+=strength*np.exp(exponent-1j*origin*tau)
    damped=correlation*np.exp(-.5*(sigma_cm*tau)**2);damped[0]*=.5;damped[-1]*=.5
    result=np.empty(len(grid))
    for first in range(0,len(grid),128):
        result[first:first+128]=np.real(np.exp(1j*grid[first:first+128,None]*tau)@damped)*phase*dt_fs/np.pi
    return result
