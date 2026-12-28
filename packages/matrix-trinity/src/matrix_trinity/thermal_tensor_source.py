"""Reuse a qualified correlated SATI Gibbs packet in a tensor representation."""
import numpy as np
from .thermofield_lvc import _counts,_occupations
from .vibrational_dmrg import _backend


def weighted_thermal_packet_to_mps(packet,weights,budget,dvr_levels,physical_sizes,auxiliary_sizes,
        *,absolute_error,maximum_bytes,status_callback=None):
    """TT-SVD of an existing coefficient packet, without a new Gibbs solve.

    Weighted words are rearranged into interleaved physical/auxiliary sites.
    Only right suffixes actually present in the old coefficient space are
    stored. Every coefficient is retained before controlled SVD rounding.
    """
    w=np.asarray(weights,np.int64);nm=len(w)//2
    physical=np.asarray(physical_sizes,np.int64);auxiliary=np.asarray(auxiliary_sizes,np.int64)
    if len(w)!=2*nm or len(physical)!=nm or len(auxiliary)!=nm or absolute_error<=0:
        raise ValueError('complete weighted and local coefficient spaces required')
    words=_occupations(w,budget,_counts(w,budget));nl=int(dvr_levels)
    vector=np.asarray(packet);expected=len(words)*nl*nl
    if vector.size!=expected or not np.isfinite(vector).all():raise ValueError('initial packet shape differs from identified weighted basis')
    permutation=np.array([k for pair in zip(range(nm),range(nm,2*nm)) for k in pair],np.int64)
    words=words[:,permutation];dims=[int(n) for pair in zip(physical,auxiliary) for n in pair]
    if any(words[:,k].max(initial=0)>=d for k,d in enumerate(dims)):
        raise ValueError('local tensor space must contain the complete qualified initial packet')
    cores=[];records=[];error2=0.;left=1
    per_cut=absolute_error/np.sqrt(max(1,2*nm+1))
    def factor(matrix,dimension,site):
        nonlocal error2
        if 12*matrix.nbytes>maximum_bytes:raise MemoryError('initial tensor factorization exceeds declared workspace')
        u,s,vh=np.linalg.svd(matrix,full_matrices=False)
        tail=np.r_[np.cumsum(s[::-1]**2)[::-1],0.];choices=np.flatnonzero(tail<=per_cut**2)
        rank=max(1,int(choices[0]) if len(choices) else len(s));rank=min(rank,len(s))
        error2+=float(tail[rank]);core=u[:,:rank].reshape(left,dimension,rank)
        record=dict(site=site,dimension=dimension,bond=rank,discarded_norm_bound=float(np.sqrt(tail[rank])))
        records.append(record)
        if status_callback:status_callback(dict(status='INITIAL_PACKET_TENSOR_SITE',**record))
        return core,s[:rank,None]*vh[:rank]
    tensor=vector.reshape(len(words),nl,nl).transpose(1,2,0)
    core,carry=factor(tensor.reshape(nl,nl*len(words)),nl,0);cores.append(core);left=core.shape[-1]
    core,carry=factor(carry.reshape(left*nl,len(words)),nl,1);cores.append(core);left=core.shape[-1]
    for k,dimension in enumerate(dims):
        suffix,inverse=np.unique(words[:,1:],axis=0,return_inverse=True)
        required=left*dimension*len(suffix)*carry.dtype.itemsize
        if 12*required>maximum_bytes:raise MemoryError('initial sparse tensor unfolding exceeds declared workspace')
        matrix=np.zeros((left*dimension,len(suffix)),dtype=carry.dtype)
        for row in range(left):matrix[row*dimension+words[:,0],inverse]=carry[row]
        if k==len(dims)-1:
            core=matrix.reshape(left,dimension,1);cores.append(core);carry=None;break
        core,carry=factor(matrix,dimension,k+2);cores.append(core);left=core.shape[-1];words=suffix
    if not dims:cores[-1]=np.einsum('apb,bc->apc',cores[-1],carry)
    # The electronic input is a bookkeeping vacuum; the optical operator
    # creates the final electronic components after the initial preparation.
    return cores,dict(source='qualified weighted correlated Gibbs packet',
        norm_squared=float(np.vdot(vector,vector).real),coefficient_error_bound=float(np.sqrt(error2)),
        original_weighted_states=vector.size//(nl*nl),normalization_changed=False,records=records)


def initial_packet_thermal_mps(cores,electronic_states):
    qtn=_backend();electron=np.zeros((electronic_states,1));electron[0,0]=1.
    arrays=[electron]+[a.copy() for a in cores]
    arrays[-1]=arrays[-1][:,:,0]
    return qtn.MatrixProductState(arrays,shape='lpr')


def weighted_packet_source_strengths(packet,initial,optical,temperature_K,weights,budget,
        *,maximum_states,maximum_bytes):
    """Independent exact FC/HT moment closure on the old weighted packet.

    q^2 products are projected only after multiplication. Thus HT strength
    outside the old weighted cone is counted without building that cone.
    """
    from .quadratic_thermofield import weighted_linear_thermal_operator,weighted_quadratic_residual
    from .thermofield_lvc import KB_CM_K
    f=np.asarray(initial['frequencies_cm'],float);g0=np.asarray(initial['linear_cm'],float);nm=len(f)
    nl=len(initial['dvr_hamiltonian_cm']);psi=np.asarray(packet).reshape(-1,nl,nl)
    mu=np.asarray(optical['dvr_dipoles_au'],float);ne=len(mu);mu=mu.reshape(ne,3,nl,nl)
    derivative=np.asarray(optical['sam_derivatives_au'],float).reshape(nm,ne,3)
    mu=mu-np.einsum('k,kea,ij->eaij',g0/f,derivative,np.eye(nl))
    occupation=1/np.expm1(f/(KB_CM_K*temperature_K));flat=psi.reshape(len(psi),nl*nl)
    limits=dict(maximum_states=maximum_states,maximum_bytes=maximum_bytes);strength=np.zeros((ne,3))
    for state in range(ne):
        for axis in range(3):
            c=np.r_[derivative[:,state,axis]*np.sqrt(occupation+1),derivative[:,state,axis]*np.sqrt(occupation)]
            fc=np.einsum('ij,bjk->bik',mu[state,axis],psi,optimize=True).reshape(flat.shape)
            if np.any(c):
                linear,_=weighted_linear_thermal_operator(c,weights,budget,**limits)
                quadratic,_=weighted_quadratic_residual(2*np.outer(c,c),np.zeros((2*nm,2*nm)),weights,budget,**limits)
                ht=float(np.vdot(flat,quadratic@flat).real)
                cross=2*float(np.vdot(fc,linear@flat).real)
            else:ht=0.;cross=0.
            strength[state,axis]=float(np.vdot(fc,fc).real)+cross+ht
    return strength


def load_correlated_tensor_source(request,*,maximum_bytes,status_callback=None):
    """Validate and re-express an existing full interacting Gibbs checkpoint.

    Source acquisition is the established weighted SATI owner. This function
    cannot mark a failed preparation or a nonconvergent initial space as valid.
    """
    import hashlib,json,fcntl
    from pathlib import Path
    from .thermal_checkpoint import checkpoint_identity,load_checkpoint,save_checkpoint
    from .quadratic_thermofield import _rank_vector
    from .thermofield_lvc import KB_CM_K
    descriptor=request['initial_source'];parent_path=Path(descriptor['request_path'])
    raw=parent_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=descriptor['request_sha256']:raise ValueError('initial source parent input checksum differs')
    parent=json.loads(raw);canonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
    if parent.get('schema') not in {'matrix.trinity.coupled_thermal_request.v4','matrix.trinity.coupled_thermal_request.v5','matrix.trinity.coupled_thermal_request.v6'}:
        raise ValueError('initial packet must come from the established full Gibbs owner')
    if canonical(parent['initial'])!=canonical(request['initial']) or parent['temperature_K']!=request['temperature_K']:
        raise ValueError('initial Hamiltonian or temperature differs from checkpoint parent')
    for key in ('coordinate_basis_id','geometry_id'):
        if parent['reference'][key]!=request['reference'][key]:raise ValueError('initial source common reference differs')
    control=parent['controls'];weights=np.asarray(control['weights'],np.int64)
    initial=parent['initial'];nl=len(initial['dvr_hamiltonian_cm']);nm=len(initial['frequencies_cm'])
    f=np.array(initial['frequencies_cm']);g0=np.array(initial['linear_cm'])
    q=np.asarray(initial['dvr_mixed_potential_cm']).reshape(nm,nl,nl)
    h0=np.array(initial['dvr_hamiltonian_cm'])-np.einsum('k,kij->ij',g0/f,q)
    eigen,vectors=np.linalg.eigh(h0);beta=1/(KB_CM_K*request['temperature_K'])
    probabilities=np.exp(-beta*(eigen-eigen[0]));probabilities/=probabilities.sum()
    dvr_seed=((vectors*np.sqrt(probabilities))@vectors.T).ravel()
    parent_identity=hashlib.sha256(canonical(parent).encode()).hexdigest()
    packets=[];metadata=[];budgets=[];artifacts=[]
    for label in ('lower','upper'):
        budget=int(descriptor[label+'_budget'])
        if budget not in control['budgets']:raise ValueError('initial source budget is outside approved parent plan')
        n=int(_counts(weights,budget)[0,budget])*nl*nl
        if 5*n*8>maximum_bytes:raise MemoryError('initial checkpoint validation exceeds workspace')
        seed=np.zeros(n);seed[:nl*nl]=dvr_seed
        operator_identity=hashlib.sha256((parent_identity+f':{budget}').encode()).hexdigest()
        identity=checkpoint_identity(operator_identity,dict(shape=(n,n),temperature_K=parent['temperature_K'],
            purification_steps=control['purification_steps'],purification_check_steps=control['purification_check_steps'],
            purification_tolerance=control['purification_tolerance']),[seed])
        path=Path(descriptor[label+'_checkpoint']);saved=load_checkpoint(path.parent,path.name,identity)
        if saved is None:raise ValueError('identified correlated initial packet is missing')
        arrays,record=saved
        change=record.get('relative_action_change')
        if not record.get('converged') or change is not None and change>control['purification_tolerance']:
            raise ValueError('initial Gibbs matrix function has not passed its original tolerance')
        packets.append(arrays['packet']);metadata.append(record);budgets.append(budget)
        artifacts.append(json.loads(path.with_suffix('.json').read_text())['artifact_sha256'])
    if budgets[0]>=budgets[1]:raise ValueError('increasing initial source refinement required')
    lower,upper=(v.reshape(-1,nl*nl) for v in packets)
    dp=_counts(weights,budgets[1]);words=_occupations(weights,budgets[0],_counts(weights,budgets[0]))
    selected=np.array([_rank_vector(row,weights,budgets[1],dp) for row in words])
    norms=[float(np.vdot(v,v).real) for v in packets]
    overlap=float(np.vdot(lower,upper[selected]).real)
    fidelity=min(1.,max(0.,overlap**2/(norms[0]*norms[1])))
    trace_change=2*np.sqrt(max(0.,1-fidelity));partition_change=abs(norms[1]/norms[0]-1)
    if trace_change>request['controls']['basis_relative_l1_tolerance'] or partition_change>request['controls']['partition_relative_tolerance']:
        raise ValueError('initial correlated Gibbs coefficient-space convergence failed')
    if status_callback:status_callback(dict(status='INITIAL_GIBBS_CHECKPOINTS_QUALIFIED',
        successive_purification_trace_distance=float(trace_change),relative_partition_change=float(partition_change),
        original_upper_budget=budgets[1],partition_ratio=norms[1]))
    basis=request['tensor_basis'];source_error=basis['source_error']
    binding=dict(initial=initial,temperature_K=request['temperature_K'],source_artifacts=artifacts,
        physical_sizes=basis['physical_sizes'],auxiliary_sizes=basis['auxiliary_sizes'],source_error=source_error)
    identity=hashlib.sha256(canonical(binding).encode()).hexdigest()
    cache=Path(descriptor['cache_directory'])/identity;cache.mkdir(parents=True,exist_ok=True)
    with (cache/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        saved=load_checkpoint(cache,'initial_tensor_packet',identity)
        if saved is None:
            cores,audit=weighted_thermal_packet_to_mps(packets[1],weights,budgets[1],nl,
                basis['physical_sizes'],basis['auxiliary_sizes'],absolute_error=source_error,
                maximum_bytes=maximum_bytes,status_callback=status_callback)
            audit.update(source_artifacts=artifacts,budgets=budgets,initial_purification_checks=metadata,
                successive_purification_trace_distance=trace_change,relative_partition_change=partition_change,
                all_initial_DVR_bath_cross_terms_retained=True)
            save_checkpoint(cache,'initial_tensor_packet',identity,{f'core_{k}':a for k,a in enumerate(cores)},audit)
        else:
            arrays,audit=saved;cores=[arrays[f'core_{k}'] for k in range(len(arrays))]
            if status_callback:status_callback(dict(status='REUSED_CORRELATED_INITIAL_TENSOR_PACKET',source_identity=identity))
        optical_identity=hashlib.sha256((identity+canonical(request['optical'])).encode()).hexdigest()
        moment_path=cache/('optical_moments_'+optical_identity+'.json')
        if moment_path.exists():moments=np.asarray(json.loads(moment_path.read_text())['strengths_au2'])
        else:
            moments=weighted_packet_source_strengths(packets[1],initial,request['optical'],request['temperature_K'],weights,budgets[1],
                maximum_states=control['maximum_states'],maximum_bytes=maximum_bytes)
            temporary=moment_path.with_suffix('.tmp');temporary.write_text(json.dumps(dict(identity=optical_identity,strengths_au2=moments.tolist()))+'\n');temporary.replace(moment_path)
        fcntl.flock(lock,fcntl.LOCK_UN)
    ne=len(request['reference']['electronic_origins_cm']);state=initial_packet_thermal_mps(cores,ne)
    actual_norm=float(np.real(state.H@state));error=audit['coefficient_error_bound']
    if abs(actual_norm-norms[1])>2*np.sqrt(norms[1])*error+error**2+1e-12:
        raise ArithmeticError('cached initial tensor norm differs from original Gibbs packet')
    return state,audit,moments.sum(axis=0)
