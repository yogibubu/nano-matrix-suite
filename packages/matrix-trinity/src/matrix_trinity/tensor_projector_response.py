"""Local projector-splitting propagation of the unchanged SATI tensor field.

One- and two-site time-dependent variational principle (TDVP) avoid storing global
high-degree Krylov vectors. Local Krylov solves and modal/rank/time refinements
remain distinct qualifications. No physical Hamiltonian term is replaced.
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator
from .vibrational_dmrg import _backend,_cores,_pack_two_site_operator
from .thermal_tensor_response import _tensor_apply,_tensor_norm,round_thermal_tensor
from .vibronic_harmonic import PHASE_PER_CM_FS


def _operator_cores(operator):
    op=operator.copy();op.permute_arrays('lrud');out=[]
    for i,a in enumerate(op.arrays):out.append(a[None] if i==0 else a[:,None] if i==operator.L-1 else a)
    return out


def _state_from_cores(cores):
    arrays=[a[0] if k==0 else a[:,:,0] if k==len(cores)-1 else a for k,a in enumerate(cores)]
    return _backend().MatrixProductState(arrays,shape='lpr')


def _environment_operator(operator):
    """Store every nonzero local MPO entry; never screen its magnitude."""
    from scipy.sparse import csr_matrix
    w,x,p,q=operator.shape
    return csr_matrix(operator.transpose(0,2,1,3).reshape(w*p,x*q))


def _left_environment(environment,core,operator,packed_operator=None):
    w,x,p,q=operator.shape
    packed=_environment_operator(operator) if packed_operator is None else packed_operator
    transfer=np.einsum('awb,apc->wpcb',environment,core.conj(),optimize=True)
    image=(packed.T@transfer.reshape(w*p,-1)).reshape(x,q,core.shape[2],core.shape[0])
    return np.einsum('xqcb,bqd->cxd',image,core,optimize=True)


def _right_environment(environment,core,operator,packed_operator=None):
    w,x,p,q=operator.shape
    packed=_environment_operator(operator) if packed_operator is None else packed_operator
    transfer=np.einsum('bqd,cxd->xqbc',core,environment,optimize=True)
    image=(packed@transfer.reshape(x*q,-1)).reshape(w,p,core.shape[0],core.shape[2])
    return np.einsum('apc,wpbc->awb',core.conj(),image,optimize=True)


def enrich_packet_basis(state,image,*,maximum_bytes):
    """Span packet and H-packet suffixes while leaving the packet unchanged.

    An auxiliary selector keeps the two vectors independent during right QR.
    Selecting its first component afterwards changes only the representation.
    It introduces empty long-range correlation channels before local updates.
    """
    qtn=_backend();a=_cores(state);b=_cores(image);norm=_tensor_norm(image)
    if norm==0:
        result=state.copy();result.right_canonize(normalize=False);return result
    b[0]=b[0]/norm;arrays=[np.eye(2)];stored=0
    for k,(x,y) in enumerate(zip(a,b)):
        if x.shape[1]!=y.shape[1]:raise ValueError('packet and enrichment modal dimensions differ')
        if k==0:
            core=np.zeros((2,x.shape[1],x.shape[2]+y.shape[2]),dtype=np.result_type(x,y))
            core[0,:,:x.shape[2]]=x[0];core[1,:,x.shape[2]:]=y[0]
        elif k==len(a)-1:core=np.concatenate((x,y),axis=0)
        else:
            core=np.zeros((x.shape[0]+y.shape[0],x.shape[1],x.shape[2]+y.shape[2]),dtype=np.result_type(x,y))
            core[:x.shape[0],:,:x.shape[2]]=x;core[x.shape[0]:,:,x.shape[2]:]=y
        stored+=core.nbytes
        if stored*4>maximum_bytes:raise MemoryError('packet basis enrichment exceeds workspace')
        arrays.append(core[:,:,0] if k==len(a)-1 else core)
    extended=qtn.MatrixProductState(arrays,shape='lpr');extended.right_canonize(normalize=False)
    c=_cores(extended);first=np.einsum('a,apb->pb',c[0][0,0],c[1],optimize=True)
    selected=[first]+[x[:,:,0] if i==len(c)-1 else x for i,x in enumerate(c[2:],2)]
    return qtn.MatrixProductState(selected,shape='lpr')


def _effective_pair(left,first,second,right,shape,maximum_bytes):
    qtn=_backend();n=int(np.prod(shape));dtype=np.result_type(left,first,second,right)
    # Identity strings and oscillator ladders make the exact MPO sparse.
    # Contract those entries directly rather than forming dense environment
    # blocks. The density test chooses an algorithm; no entry is discarded.
    if np.count_nonzero(first)+np.count_nonzero(second)<(first.size+second.size)//4:
        a=_environment_operator(first);b=_environment_operator(second)
        w,v,p,d=first.shape;_,z,q,e=second.shape;c=right.shape[0]
        largest=max(z*e*shape[0]*d*c,v*q*shape[0]*d*c,w*p*shape[0]*q*c)
        if 4*largest*np.result_type(dtype,complex).itemsize>maximum_bytes:
            raise MemoryError('sparse two-site contraction exceeds declared workspace')
        def action(vector):
            theta=np.asarray(vector).reshape(shape)
            transfer=np.einsum('bdek,czk->zebdc',theta,right,optimize=True)
            image=(b@transfer.reshape(z*e,-1)).reshape(v,q,shape[0],d,c)
            transfer=image.transpose(0,3,2,1,4).reshape(v*d,-1)
            image=(a@transfer).reshape(w,p,shape[0],q,c)
            return np.einsum('awb,wpbqc->apqc',left,image,optimize=True).ravel()
        operator=LinearOperator((n,n),matvec=action,dtype=dtype)
        operator.sati_environment_packed=True
        operator.sati_contraction='exact_sparse_MPO'
        return operator
    path=np.einsum_path('awb,wvpd,vzqe,czk,bdek->apqc',left,first,second,right,
        np.empty(shape,dtype=dtype),optimize='greedy')[0]
    def action(vector):
        theta=np.asarray(vector).reshape(shape)
        return np.einsum('awb,wvpd,vzqe,czk,bdek->apqc',left,first,second,right,theta,optimize=path).ravel()
    operator=LinearOperator((n,n),matvec=action,dtype=dtype)
    operator.left_inds=('a','p','q','c');operator.right_inds=('b','d','e','k')
    operator._tensors=(qtn.Tensor(left,inds=('a','w','b'),tags=('_LEFT',)),
        qtn.Tensor(first,inds=('w','v','p','d')),qtn.Tensor(second,inds=('v','z','q','e')),
        qtn.Tensor(right,inds=('c','z','k'),tags=('_RIGHT',)))
    # Reserve one eighth of the declared workspace for reusable contractions.
    # The historical fixed 192-MiB cap forced large modal spaces back to
    # repeated five-tensor contractions despite ample approved memory.
    packed,_=_pack_two_site_operator(operator,maximum_bytes=maximum_bytes//8)
    packed.sati_environment_packed=packed is not operator
    packed.sati_contraction='cached_dense_environment' if packed is not operator else 'cached_einsum_path'
    return packed


def _effective_site(left,local,right,shape,packed_operator=None):
    n=int(np.prod(shape))
    w,x,p,d=local.shape
    packed=_environment_operator(local) if packed_operator is None else packed_operator
    def action(vector):
        transfer=np.einsum('bdk,cxk->xdbc',np.asarray(vector).reshape(shape),right,optimize=True)
        image=(packed@transfer.reshape(x*d,-1)).reshape(w,p,shape[0],shape[2])
        return np.einsum('awb,wpbc->apc',left,image,optimize=True).ravel()
    return LinearOperator((n,n),matvec=action,dtype=np.result_type(left,local,right))


def local_unitary_action(operator,vector,time_fs,*,relative_tolerance,maximum_steps,maximum_bytes):
    """Bounded reorthogonalized local Lanczos exponential without rescaling."""
    from scipy.linalg import eigh_tridiagonal
    v=np.asarray(vector).ravel();norm=np.linalg.norm(v)
    if norm==0 or time_fs==0:return v.copy(),dict(actions=0,relative_action_change=0.)
    count=min(maximum_steps,len(v))
    if (count+8)*v.nbytes>maximum_bytes:raise MemoryError('local time-action basis exceeds workspace')
    basis=[];diagonal=[];off=[];old=None;stable=0
    q=v/norm
    for k in range(count):
        basis.append(q);image=np.asarray(operator@q);alpha=np.vdot(q,image)
        if abs(alpha.imag)>1e-8*max(1.,abs(alpha.real)):raise ArithmeticError('local time generator is not Hermitian')
        diagonal.append(float(alpha.real));residual=image.copy();bank=np.column_stack(basis)
        for _ in range(2):residual-=bank@(bank.conj().T@residual)
        beta=float(np.linalg.norm(residual));breakdown=beta<1e-11
        if (k+1)%2==0 or breakdown or k+1==count:
            e,u=eigh_tridiagonal(np.asarray(diagonal),np.asarray(off),check_finite=False)
            coefficients=norm*(u@(np.exp(-1j*e*PHASE_PER_CM_FS*time_fs)*u[0]))
            value=bank@coefficients
            delta=None if old is None else float(np.linalg.norm(value-old)/norm)
            stable=stable+1 if delta is not None and delta<=relative_tolerance else 0
            if breakdown or k+1==len(v) or stable>=2:
                return value,dict(actions=k+1,relative_action_change=delta)
            old=value
        if k+1<count:off.append(beta);q=residual/beta
    raise RuntimeError('local projector exponential has not converged')


def _split_pair(theta,direction,absolute_error,maximum_bytes):
    l,p,q,r=theta.shape;matrix=theta.reshape(l*p,q*r)
    if 12*matrix.nbytes>maximum_bytes:raise MemoryError('projector pair split exceeds workspace')
    u,s,vh=np.linalg.svd(matrix,full_matrices=False)
    tail=np.r_[np.cumsum(s[::-1]**2)[::-1],0.];allowed=np.flatnonzero(tail<=absolute_error**2)
    rank=max(1,int(allowed[0]) if len(allowed) else len(s));rank=min(rank,len(s))
    if direction=='right':first=u[:,:rank];second=s[:rank,None]*vh[:rank]
    else:first=u[:,:rank]*s[:rank];second=vh[:rank]
    return first.reshape(l,p,rank),second.reshape(rank,q,r),float(np.sqrt(tail[rank]))


def _projector_trial_state(operator,state,*,maximum_bytes,enrich,action_vector_error_cm,
        basis_enrichment_error_cm=None,status_callback=None,enrichment_operator=None,
        enrichment_operator_error_cm=0.,collect_preanalysis=False,energy_offset_cm=0.):
    """Shared, independently controlled global trial-basis construction."""
    if enrich:
        # H|psi> supplies a trial subspace, not the physical time action.
        # Its compression has its own declared direction error. All local
        # exponentials still use the original qualified MPO. Time/rank
        # refinement must qualify the resulting projector approximation.
        expansion_error=action_vector_error_cm if basis_enrichment_error_cm is None else basis_enrichment_error_cm
        if expansion_error<=0 or not 0<=enrichment_operator_error_cm<expansion_error:
            raise ValueError('positive remaining trial-subspace error budget required')
        if enrichment_operator is None and enrichment_operator_error_cm!=0:
            raise ValueError('a trial-operator error requires its identified operator')
        operator_direction_error=enrichment_operator_error_cm*_tensor_norm(state)
        if operator_direction_error>=expansion_error:
            raise ValueError('trial operator exhausts the direction-error budget')
        if status_callback:status_callback(dict(status='PROJECTOR_BASIS_ENRICHMENT',direction_error_cm=expansion_error))
        trial=operator if enrichment_operator is None else enrichment_operator
        image,enrichment_audit=_tensor_apply(trial,state,
            expansion_error-operator_direction_error,maximum_bytes)
        # Prefix bounds used during the streamed action can overestimate
        # physically important suffix ranks. Spend only the unused direction
        # budget on global canonical rounding before taking the joint span.
        # This changes the trial image, never the propagated packet. The
        # triangle bound includes both compressions and the operator error.
        action_error=enrichment_audit['discarded_vector_norm_bound']
        remaining=np.nextafter(expansion_error-operator_direction_error-action_error,0.)
        if remaining>0:
            try:
                image,recompression=round_thermal_tensor(image,remaining,maximum_bytes)
            except MemoryError:
                recompression=dict(skipped='global recompression does not fit original workspace',
                    discarded_vector_norm_bound=0.)
            enrichment_audit=dict(enrichment_audit,
                streamed_action_error_cm=action_error,
                global_trial_recompression=recompression,
                discarded_vector_norm_bound=action_error+recompression['discarded_vector_norm_bound'])
        enrichment_audit=dict(enrichment_audit,
            trial_operator_error_cm=enrichment_operator_error_cm,
            total_direction_error_bound_cm=enrichment_audit['discarded_vector_norm_bound']+
                operator_direction_error,
            original_operator_used_for_local_exponentials=True)
        if collect_preanalysis:
            from .vibronic_spectral_preanalysis import packet_preanalysis
            enrichment_audit['spectral_preanalysis']=packet_preanalysis(
                _tensor_norm(state)**2,_tensor_norm(image)**2,complex(state.H@image),
                action_error=enrichment_audit['total_direction_error_bound_cm'],
                energy_offset=energy_offset_cm)
        state=enrich_packet_basis(state,image,maximum_bytes=maximum_bytes)
        if status_callback:status_callback(dict(enrichment_audit,status='PROJECTOR_BASIS_READY',expanded_maximum_bond=state.max_bond()))
    else:
        enrichment_audit=None;state=state.copy();state.right_canonize(normalize=False)
    return state,enrichment_audit


def projector_splitting_step(operator,state,time_fs,*,local_tolerance,maximum_local_steps,
        truncation_error,maximum_bytes,enrich=True,action_vector_error_cm=1e-10,
        basis_enrichment_error_cm=None,status_callback=None,enrichment_operator=None,
        enrichment_operator_error_cm=0.,collect_preanalysis=False,energy_offset_cm=0.):
    """Symmetric two-site TDVP with backward one-site overlap correction."""
    if state.L<2:raise ValueError('projector propagation requires at least two sites')
    initial=state
    state,enrichment_audit=_projector_trial_state(operator,state,maximum_bytes=maximum_bytes,
        enrich=enrich,action_vector_error_cm=action_vector_error_cm,
        basis_enrichment_error_cm=basis_enrichment_error_cm,status_callback=status_callback,
        enrichment_operator=enrichment_operator,enrichment_operator_error_cm=enrichment_operator_error_cm,
        collect_preanalysis=collect_preanalysis,energy_offset_cm=energy_offset_cm)
    cores=_cores(state);w=_operator_cores(operator);n=len(cores)
    packed=[_environment_operator(a) for a in w]
    left=[None]*(n+1);right=[None]*(n+1);left[0]=np.ones((1,1,1));right[n]=np.ones((1,1,1))
    for k in range(n-1,-1,-1):right[k]=_right_environment(right[k+1],cores[k],w[k],packed[k])
    actions=0;discarded=0.;per_split=truncation_error/max(1,2*(n-1))
    options=dict(relative_tolerance=local_tolerance,maximum_steps=maximum_local_steps,maximum_bytes=maximum_bytes)
    for direction,indices in (('right',range(n-1)),('left',range(n-2,-1,-1))):
        for k in indices:
            theta=np.einsum('apb,bqc->apqc',cores[k],cores[k+1],optimize=True)
            effective=_effective_pair(left[k],w[k],w[k+1],right[k+2],theta.shape,maximum_bytes)
            if status_callback:status_callback(dict(status='PROJECTOR_PAIR_READY',
                direction=direction,site=k,local_shape=theta.shape,
                cached_environment_contractions=effective.sati_environment_packed,
                contraction=effective.sati_contraction))
            value,audit=local_unitary_action(effective,theta.ravel(),time_fs/2,**options);actions+=audit['actions']
            first,second,error=_split_pair(value.reshape(theta.shape),direction,per_split,maximum_bytes)
            cores[k],cores[k+1]=first,second;discarded+=error
            if direction=='right':
                left[k+1]=_left_environment(left[k],cores[k],w[k],packed[k])
                if k<n-2:
                    j=k+1;effective=_effective_site(left[j],w[j],right[j+1],cores[j].shape,packed[j])
                    value,audit=local_unitary_action(effective,cores[j].ravel(),-time_fs/2,**options)
                    cores[j]=value.reshape(cores[j].shape);actions+=audit['actions']
            else:
                right[k+1]=_right_environment(right[k+2],cores[k+1],w[k+1],packed[k+1])
                if k>0:
                    effective=_effective_site(left[k],w[k],right[k+1],cores[k].shape,packed[k])
                    value,audit=local_unitary_action(effective,cores[k].ravel(),-time_fs/2,**options)
                    cores[k]=value.reshape(cores[k].shape);actions+=audit['actions']
    result=_state_from_cores(cores)
    return result,dict(local_H_actions=actions,discarded_packet_norm_bound=discarded,
        maximum_bond=result.max_bond(),norm_before=_tensor_norm(initial),norm_after=_tensor_norm(result),
        propagated_packet_renormalized=False,global_packet_basis_enriched=enrich,
        trial_subspace_enrichment=enrichment_audit)


def _effective_bond(left,right,shape):
    n=int(np.prod(shape))
    path=np.einsum_path('awb,cwk,bk->ac',left,right,np.empty(shape),optimize='greedy')[0]
    def action(vector):
        return np.einsum('awb,cwk,bk->ac',left,right,np.asarray(vector).reshape(shape),optimize=path).ravel()
    return LinearOperator((n,n),matvec=action,dtype=np.result_type(left,right))


def one_site_projector_step(operator,state,time_fs,*,local_tolerance,maximum_local_steps,
        truncation_error,maximum_bytes,enrich=True,action_vector_error_cm=1e-10,
        basis_enrichment_error_cm=None,status_callback=None,enrichment_operator=None,
        enrichment_operator_error_cm=0.,collect_preanalysis=False,energy_offset_cm=0.):
    """Symmetric one-site TDVP in a globally enriched packet basis.

    Forward one-site exponentials alternate with backward zero-site bond
    exponentials. QR/LQ moves the center without changing the state or its
    norm. Rank expansion occurs before the sweep, rather than at every pair.
    References: Haegeman et al., PRB 94, 165116 (2016); Yang and White,
    PRB 102, 094315 (2020). The complete original MPO generates all actions.
    """
    from .thermal_tensor_response import round_thermal_tensor
    if state.L<2:raise ValueError('projector propagation requires at least two sites')
    initial=state
    state,enrichment_audit=_projector_trial_state(operator,state,maximum_bytes=maximum_bytes,
        enrich=enrich,action_vector_error_cm=action_vector_error_cm,
        basis_enrichment_error_cm=basis_enrichment_error_cm,status_callback=status_callback,
        enrichment_operator=enrichment_operator,enrichment_operator_error_cm=enrichment_operator_error_cm,
        collect_preanalysis=collect_preanalysis,energy_offset_cm=energy_offset_cm)
    cores=_cores(state);w=_operator_cores(operator);n=len(cores)
    packed=[_environment_operator(a) for a in w]
    left=[None]*(n+1);right=[None]*(n+1);left[0]=np.ones((1,1,1));right[n]=np.ones((1,1,1))
    for k in range(n-1,-1,-1):right[k]=_right_environment(right[k+1],cores[k],w[k],packed[k])
    options=dict(relative_tolerance=local_tolerance,maximum_steps=maximum_local_steps,maximum_bytes=maximum_bytes)
    actions=0
    for direction,indices in (('right',range(n)),('left',range(n-1,-1,-1))):
        for k in indices:
            if 8*cores[k].nbytes>maximum_bytes:raise MemoryError('one-site projector exceeds declared workspace')
            effective=_effective_site(left[k],w[k],right[k+1],cores[k].shape,packed[k])
            value,audit=local_unitary_action(effective,cores[k].ravel(),time_fs/2,**options)
            cores[k]=value.reshape(cores[k].shape);actions+=audit['actions']
            if direction=='right' and k<n-1:
                l,p,r=cores[k].shape;q,c=np.linalg.qr(cores[k].reshape(l*p,r),mode='reduced')
                cores[k]=q.reshape(l,p,q.shape[1]);left[k+1]=_left_environment(left[k],cores[k],w[k],packed[k])
                effective=_effective_bond(left[k+1],right[k+1],c.shape)
                value,audit=local_unitary_action(effective,c.ravel(),-time_fs/2,**options);actions+=audit['actions']
                cores[k+1]=np.einsum('ab,bpc->apc',value.reshape(c.shape),cores[k+1],optimize=True)
            elif direction=='left' and k>0:
                l,p,r=cores[k].shape;q,c=np.linalg.qr(cores[k].reshape(l,p*r).T,mode='reduced')
                cores[k]=q.T.reshape(q.shape[1],p,r);right[k]=_right_environment(right[k+1],cores[k],w[k],packed[k])
                center=c.T;effective=_effective_bond(left[k],right[k],center.shape)
                value,audit=local_unitary_action(effective,center.ravel(),-time_fs/2,**options);actions+=audit['actions']
                cores[k-1]=np.einsum('apb,bc->apc',cores[k-1],value.reshape(center.shape),optimize=True)
    result,rounding=round_thermal_tensor(_state_from_cores(cores),truncation_error,maximum_bytes)
    return result,dict(local_H_actions=actions,discarded_packet_norm_bound=rounding['discarded_vector_norm_bound'],
        maximum_bond=result.max_bond(),norm_before=_tensor_norm(initial),norm_after=_tensor_norm(result),
        propagated_packet_renormalized=False,global_packet_basis_enriched=enrich,
        trial_subspace_enrichment=enrichment_audit,projector_scheme='one_site_global_expansion')


def projector_time_correlation(operator,source,times_fs,*,local_tolerance,
        maximum_local_steps,truncation_error,maximum_bytes,action_vector_error_cm=1e-10,
        status_callback=None,checkpoint_directory=None,operator_sha256=None,
        maximum_actions=2400,spectral_window_cm=None,filtered_tail_relative_L1=None,sigma_cm=None,
        enrichment_first_order_packet_error=None,enrichment_operator=None,
        enrichment_operator_error_cm=0.,one_site=False,energy_offset_cm=0.):
    """Checkpointed local propagation, with no wavepacket renormalization.

    This is a finite-space response primitive. Time-step, rank, modal-space
    and spectral qualification are required independently by its caller.
    Local effective-H actions are counted separately from full H-packet
    enrichment actions; neither is hidden by a change of normalization.
    """
    from .thermal_checkpoint import checkpoint_identity,load_checkpoint,save_checkpoint
    from .vibrational_dmrg import _backend
    times=np.asarray(times_fs,float)
    if times.ndim!=1 or len(times)<2 or times[0]!=0 or np.any(np.diff(times)<=0):
        raise ValueError('increasing time grid beginning at zero required')
    stop=len(times)-1;tail_bound=0.
    if filtered_tail_relative_L1 is not None:
        from scipy.special import erfc
        if sigma_cm is None or sigma_cm<=0 or spectral_window_cm is None or spectral_window_cm<=0 or filtered_tail_relative_L1<=0:
            raise ValueError('positive linewidth, spectral window and certified tail budget required')
        bounds=spectral_window_cm/(sigma_cm*np.sqrt(2*np.pi))*erfc(sigma_cm*PHASE_PER_CM_FS*times/np.sqrt(2))
        candidates=np.flatnonzero(bounds<=filtered_tail_relative_L1)
        if not len(candidates):raise RuntimeError('time window cannot certify the requested Gaussian tail bound')
        stop=max(1,int(candidates[0]));tail_bound=float(bounds[stop])
    if stop>maximum_actions:raise RuntimeError('projector propagation exceeds approved full H-packet action budget')
    norm0=_tensor_norm(source)
    if norm0==0:return np.zeros(len(times),complex),dict(zero_optical_source=True)
    origin=source/norm0;packet=origin.copy();correlation=np.zeros(len(times),complex)
    correlation[0]=norm0**2;start=0;records=[];identity=None
    if checkpoint_directory is not None:
        identity=checkpoint_identity(operator_sha256,dict(solver='one_site_projector.v1' if one_site else 'two_site_projector.v3_certified_trial',
            local_tolerance=local_tolerance,maximum_local_steps=maximum_local_steps,
            truncation_error=truncation_error,action_vector_error_cm=action_vector_error_cm,
            maximum_actions=maximum_actions,stop_index=stop,enrichment_first_order_packet_error=enrichment_first_order_packet_error,
            enrichment_operator_error_cm=enrichment_operator_error_cm,
            spectral_window_cm=spectral_window_cm,filtered_tail_relative_L1=filtered_tail_relative_L1,sigma_cm=sigma_cm),
            [times]+list(source.arrays)+([] if enrichment_operator is None else list(enrichment_operator.arrays)))
        saved=load_checkpoint(checkpoint_directory,'projector_packet',identity)
        if saved is not None:
            arrays,meta=saved;packet=_backend().MatrixProductState(
                [arrays[f'packet_{k}'] for k in range(meta['tensors'])],shape='lpr')
            correlation=arrays['correlation'];start=meta['time_index'];records=meta['records']
            if status_callback:status_callback(dict(status='REUSED_PROJECTOR_PACKET',time_fs=float(times[start])))
    for i in range(start,stop):
        if status_callback:status_callback(dict(status='PROJECTOR_TIME_STEP',time_fs=float(times[i]),
            maximum_bond=packet.max_bond()))
        dt=float(times[i+1]-times[i])
        enrichment_error=None if enrichment_first_order_packet_error is None else enrichment_first_order_packet_error/(PHASE_PER_CM_FS*dt)
        step=one_site_projector_step if one_site else projector_splitting_step
        packet,audit=step(operator,packet,dt,
            local_tolerance=local_tolerance,maximum_local_steps=maximum_local_steps,
            truncation_error=truncation_error,maximum_bytes=maximum_bytes,
            action_vector_error_cm=action_vector_error_cm,basis_enrichment_error_cm=enrichment_error,
            enrichment_operator=enrichment_operator,enrichment_operator_error_cm=enrichment_operator_error_cm,
            status_callback=status_callback,collect_preanalysis=(i==start),energy_offset_cm=energy_offset_cm)
        correlation[i+1]=norm0**2*complex(origin.H@packet)
        preanalysis=(audit.get('trial_subspace_enrichment') or {}).get('spectral_preanalysis')
        if preanalysis is not None:
            preanalysis['packet_time_fs']=float(times[i])
            preanalysis['operator_sha256']=operator_sha256
            preanalysis['optical_source_strength_au2']=norm0**2
            # Restore the original optical source normalization in moments;
            # the propagated packet remains normalized only for integration.
            for key in ('moment0','moment1','moment2','moment1_error_bound',
                        'moment2_error_bound','imaginary_first_moment'):
                preanalysis['moments'][key]*=norm0**2
        record=dict(time_fs=float(times[i+1]),**audit);records.append(record)
        if identity is not None:
            packet.permute_arrays('lpr');arrays={f'packet_{j}':a for j,a in enumerate(packet.arrays)}
            arrays['correlation']=correlation
            save_checkpoint(checkpoint_directory,'projector_packet',identity,arrays,
                dict(time_index=i+1,tensors=len(packet.arrays),records=records))
        if status_callback:status_callback(dict(status='PROJECTOR_STEP_COMPLETED',**record))
    return correlation,dict(records=records,full_H_packet_actions=len(records),
        local_effective_H_actions=sum(r['local_H_actions'] for r in records),
        relative_packet_norm_drift=abs(_tensor_norm(packet)-1.),
        wavepacket_renormalized=False,propagated_time_fs=float(times[stop]),
        Gaussian_filtered_tail_relative_L1_bound=tail_bound,zero_padding_after_certified_tail=stop<len(times)-1,
        scope='finite-space response; time-step, rank and modal convergence remain required')
