"""Tensor-product representation of the unchanged SATI thermal fields.

Electronic, physical DVR and auxiliary DVR indices precede the interleaved
physical/auxiliary thermofield oscillators. Local oscillator cutoffs and
tensor compression are independent numerical approximations. Neither is a
change of potential, optical source or thermal model.
"""
import numpy as np
import logging
from .vibrational_dmrg import TensorProductTerm,compressed_product_sum_mpo,exact_product_sum_mpo,_backend
from .quadratic_thermofield import quadratic_thermofield_parameters
from .thermofield_lvc import KB_CM_K


def oscillator_factors(size):
    """Project q^2 and p^2 before truncating the exterior ladder state."""
    if not isinstance(size,(int,np.integer)) or size<2:raise ValueError('oscillator size >=2 required')
    a=np.diag(np.sqrt(np.arange(1,size)),1)
    q=(a+a.T)/np.sqrt(2);pr=(a.T-a)/np.sqrt(2)
    exterior=np.zeros((size,size));exterior[-1,-1]=size/2
    return q,pr,q@q+exterior,-pr@pr+exterior,np.diag(np.arange(size,dtype=float))


def thermal_product_fields(initial,final,optical,temperature_K,physical_sizes,auxiliary_sizes,*,coordinate_offsets=None):
    """Generate every supplied field as a sum of local modal factors.

    This is the same Bogoliubov transformation and initial translation as
    assemble_correlated_operators. No symmetry coefficient is removed.
    """
    f=np.asarray(initial['frequencies_cm'],float);g0=np.asarray(initial['linear_cm'],float);nm=len(f)
    h0=np.asarray(initial['dvr_hamiltonian_cm'],float);nl=len(h0)
    hf=np.asarray(final['dvr_hamiltonian_cm'],float);ne=len(hf)//nl
    qp=np.asarray(initial['dvr_mixed_potential_cm'],float).reshape(nm,nl,nl)
    pp=np.asarray(initial['dvr_mixed_momentum_imag_cm'],float).reshape(nm,nl,nl)
    qf=np.asarray(final['dvr_mixed_potential_cm'],float).reshape(nm,ne*nl,ne*nl)
    pf=np.asarray(final['dvr_mixed_momentum_imag_cm'],float).reshape(nm,ne*nl,ne*nl)
    physical_sizes=np.asarray(physical_sizes);auxiliary_sizes=np.asarray(auxiliary_sizes)
    if nm==0 and physical_sizes.size==0 and auxiliary_sizes.size==0:
        physical_sizes=physical_sizes.astype(np.int64);auxiliary_sizes=auxiliary_sizes.astype(np.int64)
    if (temperature_K<=0 or len(physical_sizes)!=nm or len(auxiliary_sizes)!=nm
            or physical_sizes.dtype.kind not in 'iu' or auxiliary_sizes.dtype.kind not in 'iu'
            or np.any(physical_sizes<2) or np.any(auxiliary_sizes<2)):
        raise ValueError('positive temperature and complete physical/auxiliary local dimensions required')
    h0=h0-np.einsum('k,kij->ij',g0/f,qp)
    hf=hf-np.einsum('k,kij->ij',g0/f,qf)
    mu=np.asarray(optical['dvr_dipoles_au'],float).reshape(ne,3,nl,nl)
    derivative=np.asarray(optical['sam_derivatives_au'],float).reshape(nm,ne,3)
    mu=mu-np.einsum('k,kea,ij->eaij',g0/f,derivative,np.eye(nl))
    g=np.asarray(final['linear_couplings_cm'],float).reshape(nm,ne,ne)
    q=np.asarray(final['potential_cm'],float).reshape(ne,nm,nm)
    p=np.asarray(final['kinetic_cm'],float).reshape(ne,nm,nm)
    ft,e,gt,qr,pr,occupation=quadratic_thermofield_parameters(f,np.zeros((ne,ne)),g,q,p,g0,temperature_K)
    dims=(ne,nl,nl)+tuple(int(x) for pair in zip(physical_sizes,auxiliary_sizes) for x in pair)
    identity=tuple(np.eye(n) for n in dims)
    offsets=np.zeros(2*nm) if coordinate_offsets is None else np.asarray(coordinate_offsets,float)
    if offsets.shape!=(2*nm,) or not np.isfinite(offsets).all():
        raise ValueError('complete finite common thermal coordinate offsets required')
    from .tensor_basis_translation import translated_oscillator_factors
    interleaved=np.array([v for pair in zip(offsets[:nm],offsets[nm:]) for v in pair])
    modes=[translated_oscillator_factors(n,d) for n,d in zip(dims[3:],interleaved)]
    # Original thermal arrays list all physical modes followed by all auxiliary
    # modes. The tensor chain interleaves each correlated pair instead.
    sites=[3+2*k for k in range(nm)]+[4+2*k for k in range(nm)]
    prep=[];response=[];optical_terms=[[] for _ in range(3)]
    def add(bank,coefficient,entries):
        if coefficient==0 or any(not np.any(a) for a in entries.values()):return
        factors=list(identity)
        for site,a in entries.items():factors[site]=a
        bank.append(TensorProductTerm(coefficient,tuple(factors)))
    def active(bank,matrix,coefficient=1.,extra=None):
        for s in range(ne):
            for t in range(ne):
                electron=np.zeros((ne,ne));electron[s,t]=1.
                entries={0:electron,1:matrix[s*nl:(s+1)*nl,t*nl:(t+1)*nl]}
                if extra:entries.update(extra)
                add(bank,coefficient,entries)
    add(prep,1.,{1:h0});add(prep,-1.,{2:h0})
    active(response,hf);add(response,-1.,{2:h0})
    for s in range(ne):
        for t in range(ne):
            electron=np.zeros((ne,ne));electron[s,t]=1.
            add(response,e[s,t],{0:electron})
    for k,site in enumerate(sites):
        number=modes[site-3][4]
        add(prep,ft[k],{site:number});add(response,ft[k],{site:number})
        for s in range(ne):
            for t in range(ne):
                electron=np.zeros((ne,ne));electron[s,t]=1.
                add(response,gt[k,s,t],{0:electron,site:modes[site-3][0]})
    quadratic_start=len(response)
    for s in range(ne):
        electron=np.zeros((ne,ne));electron[s,s]=1.
        for i,site_i in enumerate(sites):
            for j in range(i,len(sites)):
                site_j=sites[j];factor=.5 if i==j else 1.
                for values,primitive,sign in ((qr,0,1.),(pr,1,-1.)):
                    if i==j:
                        entries={0:electron,site_i:modes[site_i-3][2 if primitive==0 else 3]}
                        add(response,factor*values[s,i,j],entries)
                    else:
                        add(response,sign*factor*values[s,i,j],
                            {0:electron,site_i:modes[site_i-3][primitive],site_j:modes[site_j-3][primitive]})
    quadratic_end=len(response)
    for k in range(nm):
        b=3+2*k;a=b+1;c=np.sqrt(occupation[k]+1);d=np.sqrt(occupation[k])
        for site,physical,auxiliary in ((b,c,d),(a,d,c)):
            coordinate=modes[site-3][0];momentum=modes[site-3][1]
            add(prep,physical,{1:qp[k],site:coordinate})
            active(response,qf[k],physical,{site:coordinate})
            add(response,-auxiliary,{2:qp[k],site:coordinate})
            cp=physical if site==b else -physical
            ca=-auxiliary if site==b else auxiliary
            add(prep,-cp,{1:pp[k],site:momentum})
            active(response,pf[k],-cp,{site:momentum})
            add(response,ca,{2:pp[k],site:momentum})
        for s in range(ne):
            electron=np.zeros((ne,ne));electron[s,0]=1.
            for axis in range(3):
                add(optical_terms[axis],derivative[k,s,axis]*c,{0:electron,b:modes[b-3][0]})
                add(optical_terms[axis],derivative[k,s,axis]*d,{0:electron,a:modes[a-3][0]})
    for s in range(ne):
        electron=np.zeros((ne,ne));electron[s,0]=1.
        for axis in range(3):add(optical_terms[axis],1.,{0:electron,1:mu[s,axis]})
    eigen,vectors=np.linalg.eigh(h0);beta=1/(KB_CM_K*temperature_K)
    weight=np.exp(-beta*(eigen-eigen[0]));weight/=weight.sum()
    dvr_seed=(vectors*np.sqrt(weight))@vectors.T
    audit=dict(site_dimensions=dims,oscillator_sites_in_original_thermal_order=sites,
        terms=dict(preparation=len(prep),response=len(response),optical=[len(x) for x in optical_terms]),
        operator_products_projected_before_truncation=True,coefficient_pruning_used=False,
        temperature_K=temperature_K,physical_and_auxiliary_DVR_both_retained=True,
        common_coordinate_offsets_original_order=offsets.tolist(),
        common_coordinate_offsets_interleaved=interleaved.tolist())
    fc=np.array([sum(np.linalg.norm(mu[s,a]@dvr_seed)**2 for s in range(ne)) for a in range(3)])
    ht=np.einsum('kea,kea,k->a',derivative,derivative,occupation+.5)
    return dict(preparation=prep,response=response,optical=optical_terms,
        response_nonquadratic=response[:quadratic_start]+response[quadratic_end:],
        quadratic_residual_potential_cm=qr,quadratic_residual_kinetic_cm=pr,
        dimensions=dims,dvr_seed=dvr_seed,reference_seed_optical_strength=fc+ht,audit=audit)


def _collective_quadratic_mpo(dimensions,electronic_state,sites,local,eigen,vectors,kind):
    """Finite-state MPO for all retained squares with rank r+2, not 4r."""
    qtn=_backend();rank=len(eigen);size=rank+2;end=size-1
    site_lookup={site:k for k,site in enumerate(sites)};arrays=[]
    for site,dimension in enumerate(dimensions):
        core=np.zeros((size,size,dimension,dimension))
        identity=np.eye(dimension)
        for channel in range(size):core[channel,channel]=identity
        if site in site_lookup:
            k=site_lookup[site];primitive=local[k][kind]
            for channel in range(rank):
                core[0,channel+1]=vectors[k,channel]*primitive
                core[channel+1,end]=(1. if kind==0 else -1.)*eigen[channel]*vectors[k,channel]*primitive
            core[0,end]=.5*float(np.sum(eigen*vectors[k]**2))*local[k][2 if kind==0 else 3]
        if site==0:
            selected=np.zeros_like(core[0]);selected[0,electronic_state,electronic_state]=1.
            arrays.append(selected)
        elif site==len(dimensions)-1:arrays.append(core[:,end])
        else:arrays.append(core)
    return qtn.MatrixProductOperator(arrays,shape='lrud')


def quadratic_collective_selection(matrix,local,kind,budget_cm):
    """Select collective squares using bounds on the projected products.

    P Q_i^2 P = (P Q_i P)^2 + exterior_i. Thus a discarded
    lambda (v.Q)^2 / 2 is bounded by |lambda|/2 times
    [(sum |v_i| ||P Q_i P||)^2 + sum v_i^2 ||exterior_i||].
    The spectral-matrix bound uses ||P Q_i^2 P||, not ||P Q_i P||^2.
    Both bounds include the exterior ladder contribution. The smaller
    applicable bound is retained; no input coefficient is screened.
    """
    matrix=np.asarray(matrix,float);eigen,vectors=np.linalg.eigh(matrix)
    normsum=sum(float(np.linalg.norm(a[kind+2],2)) for a in local)
    primitive=np.array([np.linalg.norm(a[kind],2) for a in local])
    exterior=np.array([len(a[0])/2 for a in local],float)
    reconstruction=.5*normsum*float(np.linalg.norm(matrix-(vectors*eigen)@vectors.T,2))
    cost=.5*abs(eigen)*((abs(vectors).T@primitive)**2+(vectors*vectors).T@exterior)
    best=np.ones(len(eigen),bool);best_count=0
    for order in (np.argsort(abs(eigen)),np.argsort(cost)):
        total=0.;maximum=0.
        for count,index in enumerate(order,1):
            total+=float(cost[index]);maximum=max(maximum,abs(float(eigen[index])))
            error=reconstruction+min(total,.5*normsum*maximum)
            if error>budget_cm:break
            if count>best_count:
                best_count=count;best[:]=True;best[order[:count]]=False
    retained=np.flatnonzero(best);omitted=np.flatnonzero(~best)
    approximate=(vectors[:,retained]*eigen[retained])@vectors[:,retained].T
    coefficient_error=float(np.linalg.norm(matrix-approximate,2))
    spectral=.5*normsum*coefficient_error
    collective=reconstruction+float(cost[omitted].sum())
    return eigen,vectors,retained,dict(operator_error_bound_cm=min(spectral,collective),
        coefficient_matrix_error_spectral_norm=coefficient_error,
        projected_product_norm_sum=normsum,collective_error_bound_cm=collective,
        spectral_error_bound_cm=spectral,eigendecomposition_reconstruction_bound_cm=reconstruction,
        exterior_ladder_in_error_certificate=True)


def quadratic_product_mpo(fields,*,operator_error_tolerance,maximum_workspace_bytes,
        carrier_cm=0.,checkpoint=None):
    """Compress quadratic coefficient matrices with an operator-norm bound.

    For a residual A in 1/2 q^T A q, all q_i commute and
    ||P delta H P|| <= ||delta A||_2 sum_i ||P q_i^2 P||_2 / 2. Electronic
    diagonal blocks form a direct sum, so their errors combine by a maximum.
    A complementary sum of individual collective-square bounds can be
    tighter. No matrix entry is pruned. Both certificates and retained
    squares include the exterior local ladder contribution before truncation.
    """
    dims=fields['dimensions'];ne=dims[0];sites=fields['audit']['oscillator_sites_in_original_thermal_order']
    terms=list(fields['response_nonquadratic']);identity=tuple(np.eye(n) for n in dims)
    for state in range(ne):
        factors=list(identity);factors[0]=np.zeros((ne,ne));factors[0][state,state]=1.
        terms.append(TensorProductTerm(-carrier_cm,tuple(factors)))
    operators=[];reports=[];state_errors=np.zeros(ne)
    for state in range(ne):
        electron=np.zeros((ne,ne));electron[state,state]=1.
        for kind,name in ((0,'potential'),(1,'kinetic')):
            matrix=np.asarray(fields['quadratic_residual_'+name+'_cm'])[state]
            if not len(matrix):continue
            from .tensor_basis_translation import translated_oscillator_factors
            offsets=fields['audit'].get('common_coordinate_offsets_interleaved',[0.]*(len(dims)-3))
            local=[translated_oscillator_factors(dims[site],offsets[site-3]) for site in sites]
            eigen,vectors,retained,bound=quadratic_collective_selection(matrix,local,kind,
                operator_error_tolerance/2)
            if len(retained):
                operators.append(_collective_quadratic_mpo(dims,state,sites,local,eigen[retained],vectors[:,retained],kind))
            error=bound['operator_error_bound_cm'];state_errors[state]+=error
            reports.append(dict(state=state,kind=name,retained_collective_squares=len(retained),**bound))
    operator,base=exact_product_sum_mpo(terms,maximum_workspace_bytes=maximum_workspace_bytes,checkpoint=checkpoint)
    for component in operators:
        operator=operator.add_MPO(component)
        if sum(a.nbytes for a in operator.arrays)*4>maximum_workspace_bytes:
            raise MemoryError('quadratic tensor operator exceeds declared workspace')
    error=float(max(state_errors,default=0.))
    return operator,dict(qualified=error<=operator_error_tolerance,operator_error_bound=error,
        requested_operator_error=operator_error_tolerance,coefficient_pruning_used=False,
        compression='spectral quadratic-matrix compression with collective-coordinate squares',
        maximum_bond=operator.max_bond(),quadratic_blocks=reports,
        operator_products_projected_before_truncation=True,exact_nonquadratic_certificate=base)


def product_thermal_seed(fields):
    """Use the same reference DVR thermofield and oscillator vacuum."""
    if any(fields['audit'].get('common_coordinate_offsets_interleaved',[])):
        raise ValueError('translated fields require the inverse-Weyl transformed original source')
    qtn=_backend();dims=fields['dimensions'];ne,nl=dims[:2]
    pair=qtn.MatrixProductState.from_dense(fields['dvr_seed'].ravel(),dims=(nl,nl),cutoff=0.)
    pair.permute_arrays('lpr')
    electron=np.zeros((ne,1));electron[0,0]=1.
    first=np.asarray(pair.arrays[0])[None,:,:]
    second=np.asarray(pair.arrays[1])[:,:,None]
    arrays=[electron,first,second]
    for size in dims[3:]:
        vacuum=np.zeros((1,size,1));vacuum[0,0,0]=1.;arrays.append(vacuum)
    arrays[-1]=arrays[-1][:,:,0]
    return qtn.MatrixProductState(arrays,shape='lpr')


def round_thermal_tensor(state,absolute_error,maximum_bytes):
    """Canonical SVD rounding with orthogonal discarded-vector error bounds.

    Singular values are never rescaled. Right-to-left discarded subspaces are orthogonal after left QR,
    so their squared errors add; a small tensor rank alone is not an accuracy test.
    """
    from .vibrational_dmrg import _cores
    qtn=_backend();state=state.copy();state.left_canonize(normalize=False)
    cores=_cores(state);stored=sum(a.nbytes for a in cores)
    if stored*4>maximum_bytes:raise MemoryError('tensor rounding exceeds declared workspace')
    per_cut=float(absolute_error)/np.sqrt(max(1,len(cores)-1));error_squared=0.;ranks=[]
    for k in range(len(cores)-1,0,-1):
        left,local,right=cores[k].shape;matrix=cores[k].reshape(left,local*right)
        if stored+8*matrix.nbytes>maximum_bytes:raise MemoryError('tensor SVD exceeds workspace')
        u,s,vh=np.linalg.svd(matrix,full_matrices=False)
        tail=np.r_[np.cumsum((s[::-1]**2))[::-1],0.]
        candidates=np.flatnonzero(tail<=per_cut**2)
        rank=max(1,int(candidates[0]) if len(candidates) else len(s))
        rank=min(rank,len(s));error_squared+=float(tail[rank]);ranks.append(rank)
        cores[k]=vh[:rank].reshape(rank,local,right)
        cores[k-1]=np.einsum('apb,bc->apc',cores[k-1],u[:,:rank]*s[:rank],optimize=True)
    arrays=[a[0] if k==0 else a[:,:,0] if k==len(cores)-1 else a for k,a in enumerate(cores)]
    result=qtn.MatrixProductState(arrays,shape='lpr')
    error=float(np.sqrt(error_squared))
    if error>absolute_error*(1+1e-12):raise ArithmeticError('tensor compression exceeded its vector error budget')
    return result,dict(discarded_vector_norm_bound=error,maximum_bond=max(ranks,default=1),
        vector_parameters=sum(a.size for a in arrays),norm_renormalized=False)


def _tensor_norm(state):
    value=complex(state.H@state)
    if abs(value.imag)>1e-10*max(1.,abs(value.real)) or value.real<-1e-14:
        raise ArithmeticError('invalid tensor-state norm')
    return float(np.sqrt(max(0.,value.real)))


def _scale_thermal_tensor(state,coefficient):
    # Keep an explicit zero state: the backend's generic scalar distribution
    # computes a sign by division and is undefined for the zero coefficient.
    if coefficient!=0:return state*coefficient
    result=state.copy();first=result[result.site_tag(0)]
    first.modify(data=np.zeros_like(first.data))
    return result


def _bounded_right_subspace(row_blocks,shape,dtype,absolute_error,maximum_bytes):
    """Find a right subspace with an explicitly measured residual certificate.

    Candidate vectors use deterministic numerical probes, not physical sampling.
    Acceptance is never probabilistic: every matrix entry is revisited in row
    blocks and the Frobenius norm of M-MVV* is measured directly. Thus the same
    original vector-error bound applies without allocating the complete M or
    its full SVD workspace. A deficient candidate is enlarged, never accepted.
    """
    rows,columns=shape;itemsize=np.dtype(dtype).itemsize;limit=min(shape)
    logger=logging.getLogger(__name__)
    logger.info('SATI blocked MPO action: shape=%s vector_error=%g workspace=%d',shape,absolute_error,maximum_bytes)
    basis=np.empty((columns,0),dtype=dtype);passes=0;peak_block=0
    def exact_right_identity():
        # If compression reaches roundoff, retaining the complete column
        # space is an exact algebraic option, not a relaxed residual bound.
        # An identity factor makes M @ I @ I exactly M, even when the
        # requested absolute bound lies below floating-point QR roundoff.
        required=4*columns*columns*itemsize+16*(rows+columns)*basis.shape[1]*itemsize
        if required>maximum_bytes:
            raise MemoryError(f'exact column-space fallback exceeds workspace: shape {shape}, bytes {required}')
        logger.info('SATI exact column-space retention: shape=%s rank=%d',shape,columns)
        return np.eye(columns,dtype=dtype),dict(discarded_vector_norm_bound=0.,
            range_passes=passes,maximum_row_block_bytes=peak_block,
            complete_residual_measured=False,rank=columns,physical_sampling=False,
            exact_uncompressed_column_space=True)
    while basis.shape[1]<limit:
        capacity=min(limit,maximum_bytes//max(1,16*(rows+columns)*itemsize))
        count=min(max(32,basis.shape[1]),capacity-basis.shape[1]);size=basis.shape[1]+count
        if count<=0 or 16*(rows+columns)*size*itemsize>maximum_bytes:
            raise MemoryError('certified block action subspace exceeds declared workspace')
        image=np.zeros((columns,count),dtype=dtype)
        rng=np.random.default_rng(1405+basis.shape[1])
        for start,block in row_blocks():
            probe=rng.standard_normal((len(block),count))
            if np.issubdtype(np.dtype(dtype),np.complexfloating):
                probe=(probe+1j*rng.standard_normal(probe.shape))/np.sqrt(2.)
            image+=block.conj().T@probe;peak_block=max(peak_block,block.nbytes)
        # Two orthogonalization passes protect small additional directions.
        for _ in range(2):image-=basis@(basis.conj().T@image)
        q,_=np.linalg.qr(image,mode='reduced')
        # A rank-deficient new block can reintroduce old directions through
        # roundoff. Joint QR restores an isometry without dropping columns.
        basis,_=np.linalg.qr(np.column_stack((basis,q)),mode='reduced')
        coefficients=np.empty((rows,size),dtype=dtype);residual_squared=0.
        for start,block in row_blocks():
            local=block@basis;coefficients[start:start+len(block)]=local
            residual=block-local@basis.conj().T
            residual_squared+=float(np.vdot(residual,residual).real)
        passes+=1
        logger.info('SATI block action range: rank=%d residual=%g target=%g',size,np.sqrt(residual_squared),absolute_error)
        if residual_squared>absolute_error**2 and size<limit:continue
        _,s,vh=np.linalg.svd(coefficients,full_matrices=False)
        tail=np.r_[np.cumsum(s[::-1]**2)[::-1],0.]
        candidates=np.flatnonzero(tail+residual_squared<=absolute_error**2)
        if not len(candidates):
            if size==limit:return exact_right_identity()
            continue
        rank=max(1,int(candidates[0]));right=(basis@vh[:rank].conj().T).conj().T
        q,_=np.linalg.qr(right.conj().T,mode='reduced');right=q.conj().T
        # Certify the actual returned subspace, including range construction
        # and final small-SVD rounding, without subtracting squared norms.
        measured=0.
        for start,block in row_blocks():
            residual=block-(block@right.conj().T)@right
            measured+=float(np.vdot(residual,residual).real)
        error=float(np.sqrt(measured))
        if error<=absolute_error:
            return right,dict(discarded_vector_norm_bound=error,range_passes=passes,
                maximum_row_block_bytes=peak_block,complete_residual_measured=True,
                rank=rank,physical_sampling=False)
        if size==limit:return exact_right_identity()
    raise ArithmeticError('empty certified block-action subspace')


def _tensor_apply_streamed(operator,state,absolute_error,maximum_bytes,*,block_limit_bytes=None):
    """Right-to-left MPO action without storing the enlarged product state.

    Source prefixes are isometric after left QR. Operator-prefix spectral
    bounds weight each discarded right-SVD subspace. Their triangle sum
    bounds the complete vector truncation error; no product coefficient is
    removed from the Hamiltonian. This is a contraction/rounding change.
    """
    from .vibrational_dmrg import _cores
    qtn=_backend();state=state.copy();state.left_canonize(normalize=False)
    source=_cores(state);op=operator.copy();op.permute_arrays('lrud');w=[]
    for k,a in enumerate(op.arrays):
        w.append(a[None] if k==0 else a[:,None] if k==len(source)-1 else a)
    bounds=getattr(operator,'_sati_operator_prefix_bounds',None)
    if bounds is None:
        bounds=[np.ones(1)];norm_cache={}
        for a in w:
            norms=np.zeros(a.shape[:2])
            for i,j in np.argwhere(np.any(a!=0,axis=(2,3))):
                value=np.ascontiguousarray(a[i,j]);key=(value.shape,value.tobytes())
                if key not in norm_cache:norm_cache[key]=float(np.linalg.norm(value,2))
                norms[i,j]=norm_cache[key]
            bounds.append(bounds[-1]@norms)
        operator._sati_operator_prefix_bounds=bounds
    right=np.ones((1,1,1));cores=[None]*len(source);error=0.;stored=0;maximum_bond=1
    per_cut=absolute_error/max(1,len(source)-1);blocked_cuts=[]
    local_limit=maximum_bytes if block_limit_bytes is None else min(maximum_bytes,block_limit_bytes)
    for k in range(len(source)-1,-1,-1):
        a=source[k];v=w[k]
        required=a.shape[0]*v.shape[0]*v.shape[2]*right.shape[-1]*np.result_type(a,v,right).itemsize
        if k>0 and stored+right.nbytes+12*required>local_limit:
            left_psi,left_op,physical,r=a.shape[0],v.shape[0],v.shape[2],right.shape[-1]
            available=maximum_bytes-stored-right.nbytes
            # Contract a row (source bond, operator bond) at a time. The
            # explicit intermediate is bounded as well as the returned block.
            width=max(physical*r,a.shape[2]*v.shape[1]*physical,
                v.shape[1]*v.shape[2]*v.shape[3],a.shape[1]*a.shape[2])
            row_count=max(1,min(left_psi*left_op,available//max(1,32*width*np.result_type(a,v,right).itemsize)))
            if available<=0 or 32*width*np.result_type(a,v,right).itemsize>available:
                raise MemoryError('one blocked MPO-action row exceeds declared workspace')
            def rows(weighted=True):
                for start in range(0,left_psi*left_op,row_count):
                    indices=np.arange(start,min(start+row_count,left_psi*left_op))
                    psi_index=indices//left_op;op_index=indices%left_op
                    transfer=np.einsum('ipb,idqp->ibdq',a[psi_index],v[op_index],optimize=True)
                    block=np.einsum('ibdq,bdz->iqz',transfer,right,optimize=True).reshape(len(indices),physical*r)
                    if weighted:block*=bounds[k][op_index,None]
                    yield start,block
            vh,audit=_bounded_right_subspace(rows,(left_psi*left_op,physical*r),
                np.result_type(a,v,right),per_cut/np.sqrt(max(1,left_op)),available)
            rank=len(vh);coefficient=np.empty((left_psi*left_op,rank),dtype=vh.dtype)
            for start,block in rows(False):coefficient[start:start+len(block)]=block@vh.conj().T
            cores[k]=vh.reshape(rank,physical,r);right=coefficient.reshape(left_psi,left_op,rank)
            error+=np.sqrt(left_op)*audit['discarded_vector_norm_bound']
            maximum_bond=max(maximum_bond,rank);stored+=cores[k].nbytes
            blocked_cuts.append(dict(site=k,**audit));continue
        if stored+right.nbytes+12*required>maximum_bytes:
            raise MemoryError('streamed MPO action exceeds declared workspace')
        block=np.einsum('apb,cdqp,bdz->acqz',a,v,right,optimize=True)
        left_psi,left_op,physical,r=block.shape
        if k==0:
            cores[k]=block.reshape(1,physical,r);break
        matrix=block.reshape(left_psi*left_op,physical*r)
        weight=np.broadcast_to(bounds[k][None,:],(left_psi,left_op)).ravel()
        weighted=weight[:,None]*matrix
        u,s,vh=np.linalg.svd(weighted,full_matrices=False)
        tail=np.r_[np.cumsum((s[::-1]**2))[::-1],0.]
        candidates=np.flatnonzero(tail<=(per_cut/np.sqrt(max(1,left_op)))**2)
        rank=max(1,int(candidates[0]) if len(candidates) else len(s));rank=min(rank,len(s))
        error+=float(np.sqrt(left_op*tail[rank]));maximum_bond=max(maximum_bond,rank)
        cores[k]=vh[:rank].reshape(rank,physical,r)
        right=(matrix@vh[:rank].conj().T).reshape(left_psi,left_op,rank)
        stored+=cores[k].nbytes
    arrays=[a[0] if k==0 else a[:,:,0] if k==len(cores)-1 else a for k,a in enumerate(cores)]
    result=qtn.MatrixProductState(arrays,shape='lpr')
    if error>absolute_error*(1+1e-12):raise ArithmeticError('streamed tensor action exceeded vector budget')
    return result,dict(discarded_vector_norm_bound=error,maximum_bond=maximum_bond,
        vector_parameters=sum(a.size for a in arrays),norm_renormalized=False,
        contraction='streamed exact MPO action with weighted right-SVD bounds',
        blocked_action_cuts=blocked_cuts)


def _tensor_apply(operator,state,absolute_error,maximum_bytes):
    from .vibrational_dmrg import _cores
    cores=_cores(state);op=operator.copy();op.permute_arrays('lrud')
    required=0
    for k,a in enumerate(op.arrays):
        wl,wr=(1,a.shape[0]) if k==0 else (a.shape[0],1) if k==len(cores)-1 else a.shape[:2]
        l,d,r=cores[k].shape;required+=l*wl*d*r*wr*np.result_type(a,cores[k]).itemsize
    if required*4>min(maximum_bytes,64*1024**2):
        return _tensor_apply_streamed(operator,state,absolute_error,maximum_bytes)
    image=operator.apply(state,compress=False)
    return round_thermal_tensor(image,absolute_error,maximum_bytes)


def tensor_lanczos_profile(operator,sources,grid_cm,*,sigma_cm,maximum_steps,
        checkpoint_steps,relative_l1_tolerance,vector_error_tolerance,maximum_bytes,
        status_callback=None):
    """Same positive Gauss--Lanczos measure in a compressed product space.

    Tensor-rank/local-space convergence is separate from this quadrature
    check. The discarded-vector bounds remain in the returned audit.
    """
    from scipy.linalg import eigh_tridiagonal
    from .thermofield_lvc import _gaussian_spectral_grid
    grid=np.asarray(grid_cm,float);total=np.zeros(len(grid));reports=[]
    for channel,source in enumerate(sources):
        if source is None:continue
        norm=_tensor_norm(source)
        if norm==0:continue
        q=source/norm;old=_scale_thermal_tensor(q,0.);previous_beta=0.;aa=[];bb=[];previous=None;stable=0;checks=[];errors=[]
        for step in range(1,maximum_steps+1):
            image,report=_tensor_apply(operator,q,vector_error_tolerance/2,maximum_bytes)
            alpha=complex(q.H@image)
            if abs(alpha.imag)>1e-9:raise ArithmeticError('non-Hermitian tensor recurrence')
            alpha=float(alpha.real);aa.append(alpha)
            residual=image.add_MPS(_scale_thermal_tensor(q,-alpha)).add_MPS(_scale_thermal_tensor(old,-previous_beta))
            residual,rounding=round_thermal_tensor(residual,vector_error_tolerance/2,maximum_bytes)
            beta=_tensor_norm(residual);errors.append(report['discarded_vector_norm_bound']+rounding['discarded_vector_norm_bound'])
            breakdown=beta<1e-10
            if step%checkpoint_steps==0 or breakdown or step==maximum_steps:
                nodes,vectors=eigh_tridiagonal(np.asarray(aa),np.asarray(bb),check_finite=False)
                density=_gaussian_spectral_grid(nodes,norm*norm*vectors[0]**2,grid,sigma_cm)
                delta=None if previous is None else float(np.trapezoid(abs(density-previous),grid)/(norm*norm))
                checks.append(dict(steps=step,relative_l1_change=delta,source_strength_au2=norm*norm,
                    accumulated_vector_error_bound=float(sum(errors)),maximum_bond=residual.max_bond()))
                stable=stable+1 if delta is not None and delta<relative_l1_tolerance else 0
                if status_callback:status_callback(dict(channel=channel,**checks[-1]))
                if breakdown or stable>=2:
                    total+=density;reports.append(dict(channel=channel,checks=checks));break
                previous=density
            if step==maximum_steps:raise RuntimeError('tensor spectral quadrature has not converged')
            bb.append(beta);old,q=q,residual/beta;previous_beta=beta
    return total,reports


def tensor_time_correlation(operator,source,times_fs,*,block_fs,maximum_actions,
        maximum_local_steps,action_tolerance,vector_error_tolerance,maximum_bytes,
        carrier_cm=0.,status_callback=None,checkpoint_directory=None,operator_sha256=None,
        reorthogonalize=True,spectral_window_cm=None,filtered_tail_relative_L1=None,sigma_cm=None):
    """Short-iterative Lanczos with dense time output and controlled rounding.

    Reconstructing the propagated packet after each time block avoids keeping
    the high polynomial entanglement of one global spectral Krylov basis.
    No product-state factorization or wavepacket normalization is imposed.
    """
    from scipy.linalg import eigh_tridiagonal
    from .vibronic_harmonic import PHASE_PER_CM_FS
    from .thermal_checkpoint import checkpoint_identity,load_checkpoint,save_checkpoint
    from .vibrational_dmrg import _cores
    qtn=_backend();times=np.asarray(times_fs,float)
    if times.ndim!=1 or len(times)<2 or times[0]!=0 or np.any(np.diff(times)<=0):
        raise ValueError('increasing positive time grid beginning at zero required')
    stop=len(times)-1;tail_bound=0.
    if filtered_tail_relative_L1 is not None:
        from scipy.special import erfc
        if sigma_cm is None or sigma_cm<=0 or spectral_window_cm is None or spectral_window_cm<=0 or filtered_tail_relative_L1<=0:
            raise ValueError('positive linewidth, spectral window and certified tail budget required')
        bounds=spectral_window_cm/(sigma_cm*np.sqrt(2*np.pi))*erfc(sigma_cm*PHASE_PER_CM_FS*times/np.sqrt(2))
        candidates=np.flatnonzero(bounds<=filtered_tail_relative_L1)
        if len(candidates):stop=max(1,int(candidates[0]));tail_bound=float(bounds[stop])
        else:raise RuntimeError('time window cannot certify the requested Gaussian tail bound')
    norm0=_tensor_norm(source);origin=source/norm0;packet=origin.copy()
    correlation=np.zeros(len(times),complex);correlation[0]=norm0**2
    start=0;actions=0;records=[];identity=None
    if checkpoint_directory is not None:
        identity=checkpoint_identity(operator_sha256,dict(block_fs=block_fs,maximum_actions=maximum_actions,
            maximum_local_steps=maximum_local_steps,action_tolerance=action_tolerance,
            vector_error_tolerance=vector_error_tolerance,carrier_cm=carrier_cm,
            reorthogonalize=reorthogonalize,stop_index=stop,filtered_tail_relative_L1=filtered_tail_relative_L1,
            spectral_window_cm=spectral_window_cm,sigma_cm=sigma_cm),[times]+list(source.arrays))
        saved=load_checkpoint(checkpoint_directory,'time_packet',identity)
        if saved is not None:
            arrays,meta=saved;packet=qtn.MatrixProductState([arrays[f'packet_{k}'] for k in range(meta['tensors'])],shape='lpr')
            correlation=arrays['correlation'];start=meta['time_index'];actions=meta['actions'];records=meta['records']
            if status_callback:status_callback(dict(status='REUSED_TIME_PACKET',time_fs=float(times[start]),actions=actions))
    while start<stop:
        end=max(start+1,int(np.searchsorted(times,times[start]+block_fs,side='right'))-1)
        end=min(end,stop);local=times[start+1:end+1]-times[start]
        norm=_tensor_norm(packet);basis=[packet/norm];aa=[];bb=[];previous=None;stable=0;overlaps=[]
        action_errors=[];unit_errors=[]
        for k in range(maximum_local_steps):
            if actions>=maximum_actions:raise RuntimeError('tensor time response reached its approved action budget')
            q=basis[k]
            if status_callback:status_callback(dict(status='TENSOR_TIME_ACTION',time_fs=float(times[start]),
                local_step=k+1,actions=actions,maximum_bond=q.max_bond()))
            image,report=_tensor_apply(operator,q,vector_error_tolerance,maximum_bytes);actions+=1
            action_errors.append(report['discarded_vector_norm_bound'])
            image=image.add_MPS(_scale_thermal_tensor(q,-carrier_cm))
            alpha=complex(q.H@image)
            if abs(alpha.imag)>1e-8:raise ArithmeticError('non-Hermitian tensor time generator')
            aa.append(float(alpha.real));overlaps.append(complex(origin.H@q))
            if reorthogonalize:
                residual=image
                for _ in range(2):
                    for v in basis:
                        projection=complex(v.H@residual)
                        residual=residual.add_MPS(_scale_thermal_tensor(v,-projection))
                        residual,_=round_thermal_tensor(residual,vector_error_tolerance/(2*len(basis)),maximum_bytes)
            else:
                # The same three-vector Hermitian recurrence as the standard
                # SATI spectral solver, confined to a short time block.
                residual=image.add_MPS(_scale_thermal_tensor(q,-aa[-1]))
                if k:residual=residual.add_MPS(_scale_thermal_tensor(basis[k-1],-bb[-1]))
                residual,_=round_thermal_tensor(residual,vector_error_tolerance,maximum_bytes)
            beta=_tensor_norm(residual);breakdown=beta<1e-10
            if (k+1)%4==0 or breakdown or k+1==maximum_local_steps:
                eigen,u=eigh_tridiagonal(np.asarray(aa),np.asarray(bb),check_finite=False)
                coefficient=norm*(u@(np.exp(-1j*eigen[:,None]*PHASE_PER_CM_FS*local)*u[0,:,None]))
                change=None if previous is None else float(np.max(np.linalg.norm(coefficient-np.pad(previous,((0,len(aa)-len(previous)),(0,0))),axis=0))/norm)
                stable=stable+1 if change is not None and change<=action_tolerance else 0
                if breakdown or stable>=2:
                    correlation[start+1:end+1]=norm0**2*(np.asarray(overlaps)@coefficient)
                    propagated=_scale_thermal_tensor(basis[0],coefficient[0,-1])
                    rounding_bound=0.
                    for j in range(1,len(basis)):
                        propagated=propagated.add_MPS(_scale_thermal_tensor(basis[j],coefficient[j,-1]))
                        propagated,rounding=round_thermal_tensor(propagated,action_tolerance/(2*len(basis)),maximum_bytes)
                        rounding_bound+=rounding['discarded_vector_norm_bound']
                    packet,rounding=round_thermal_tensor(propagated,action_tolerance/2,maximum_bytes)
                    rounding_bound+=rounding['discarded_vector_norm_bound'];start=end
                    record=dict(time_fs=float(times[start]),local_steps=k+1,actions=actions,
                        relative_action_change=change,packet_norm=_tensor_norm(packet),
                        maximum_bond=packet.max_bond(),packet_rounding_error_bound=rounding_bound,
                        maximum_H_action_truncation_error_cm=max(action_errors,default=0.),
                        sum_unit_vector_truncation_bounds=float(sum(unit_errors)))
                    records.append(record)
                    if status_callback:status_callback(record)
                    if identity is not None:
                        packet.permute_arrays('lpr');arrays={f'packet_{j}':a for j,a in enumerate(packet.arrays)}
                        arrays['correlation']=correlation
                        save_checkpoint(checkpoint_directory,'time_packet',identity,arrays,dict(time_index=start,
                            actions=actions,tensors=len(packet.arrays),records=records))
                    break
                previous=coefficient
            if k+1==maximum_local_steps:raise RuntimeError('local tensor time action has not converged')
            # The recurrence stores unit vectors. Qualify their compression
            # after normalization, instead of inheriting an arbitrarily
            # tight tolerance from the dimensionful residual norm.
            next_vector,unit_round=round_thermal_tensor(residual/beta,
                vector_error_tolerance/maximum_local_steps,maximum_bytes)
            unit_errors.append(unit_round['discarded_vector_norm_bound'])
            bb.append(beta);basis.append(next_vector)
    return correlation,dict(records=records,hamiltonian_actions=actions,carrier_cm=carrier_cm,
        full_reorthogonalization=reorthogonalize,propagated_time_fs=float(times[stop]),
        Gaussian_filtered_tail_relative_L1_bound=tail_bound,zero_padding_after_certified_tail=stop<len(times)-1,
        wavepacket_renormalized=False,relative_packet_norm_drift=abs(_tensor_norm(packet)-1.))


def tensor_correlation_profile(times_fs,correlation,grid_cm,*,sigma_cm,carrier_cm=0.):
    """Use SATI's Hermitian Fourier convention and existing spectral resampling."""
    from scipy import fft
    from .vibronic_harmonic import PHASE_PER_CM_FS
    from .vibronic_targeted import SpectralSelectionTarget
    times=np.asarray(times_fs,float);signal=np.asarray(correlation,complex);grid=np.asarray(grid_cm,float)
    dt=float(times[1]-times[0])
    if signal.shape!=times.shape or not np.allclose(np.diff(times),dt,rtol=0,atol=1e-10):
        raise ValueError('uniform complete correlation time grid required')
    spacing=PHASE_PER_CM_FS*dt;damping=np.exp(-.5*(sigma_cm*PHASE_PER_CM_FS*times)**2)
    length=2*(len(times)-1)
    density=fft.fftshift(fft.hfft((signal*damping).conj(),n=length))*spacing/(2*np.pi)
    axis=fft.fftshift(2*np.pi*fft.fftfreq(length,d=spacing))+carrier_cm
    target=SpectralSelectionTarget([[grid[0]-5,grid[-1]+5]],axis,density[None],density,gaussian_sigma_cm=sigma_cm)
    result=target._reference_at(grid)[0]
    return result,dict(time_step_fs=dt,time_window_fs=float(times[-1]),
        damped_correlation_tail=float(np.max(abs(signal[-16:]*damping[-16:]))/max(abs(signal[0]),1e-300)),
        integrated_strength_au2=float(density.sum()*(axis[1]-axis[0])),
        negative_density_area_au2=float(-np.minimum(density,0).sum()*(axis[1]-axis[0])),
        clipped_negative_density=False)


def qualify_thermal_correlation_profile(times_fs,correlation,grid_cm,*,sigma_cm,
        carrier_cm=0.,relative_l1_tolerance=1e-5,packet_norm_drift=0.,
        Gaussian_tail_relative_L1_bound=0.):
    """Standard SATI grid/window checks for any identified thermal correlation.

    This checks numerical Fourier resolution and unitarity, not modal-space
    convergence or the physical adequacy of the supplied Hamiltonian.
    """
    times=np.asarray(times_fs,float);signal=np.asarray(correlation,complex);grid=np.asarray(grid_cm,float)
    norm2=float(signal[0].real)
    if norm2<=0 or abs(signal[0].imag)>1e-12*max(1.,norm2):
        raise ValueError('positive real optical zero-time strength required')
    if relative_l1_tolerance<=0 or min(packet_norm_drift,Gaussian_tail_relative_L1_bound)<0:
        raise ValueError('positive spectral tolerance and nonnegative error measures required')
    density,fft=tensor_correlation_profile(times,signal,grid,sigma_cm=sigma_cm,carrier_cm=carrier_cm)
    coarse,_=tensor_correlation_profile(times[::2],signal[::2],grid,sigma_cm=sigma_cm,carrier_cm=carrier_cm)
    stop=3*(len(times)-1)//4+1
    shorter,_=tensor_correlation_profile(times[:stop],signal[:stop],grid,sigma_cm=sigma_cm,carrier_cm=carrier_cm)
    alias=float(np.trapezoid(abs(density-coarse),grid)/norm2)
    window=float(np.trapezoid(abs(density-shorter),grid)/norm2)
    passed=max(alias,window,packet_norm_drift)+Gaussian_tail_relative_L1_bound<=relative_l1_tolerance
    return density,dict(qualified=bool(passed),alias_relative_L1=alias,window_relative_L1=window,
        Fourier=fft,source_strength_au2=norm2,relative_l1_tolerance=relative_l1_tolerance,
        scope='Fourier grid/window and supplied norm/tail checks only; separate model and basis qualification required')


def _run_tensor_thermal_block(configuration,*,checkpoint_directory=None,status_callback=None):
    """Registered tensor pilot; molecular space convergence stays explicit.

    Version 9 accepts separable initial harmonic/DVR references. Version 10
    reuses an independently qualified full correlated Gibbs checkpoint; it
    never replaces an interacting initial state by a separable reference.
    """
    import json,hashlib
    from pathlib import Path
    from .correlated_thermal_workflow import assemble_correlated_operators
    from .vibronic_workflow import vibronic_json_value
    request=configuration
    if request.get('schema') not in {'matrix.trinity.coupled_thermal_request.v9','matrix.trinity.coupled_thermal_request.v10','matrix.trinity.coupled_thermal_request.v11','matrix.trinity.coupled_thermal_request.v12','matrix.trinity.coupled_thermal_request.v14','matrix.trinity.coupled_thermal_request.v15'}:
        raise ValueError('identified tensor thermal request v9, v10, v11, v12, v14 or v15 required')
    translated=request['schema'].endswith('.v15')
    one_site=request['schema'].endswith('.v14') or translated
    certified_trial=request['schema'].endswith('.v12') or one_site
    projector=request['schema'].endswith('.v11') or certified_trial
    correlated_source=request['schema'].endswith('.v10') or projector and 'initial_source' in request
    initial=request['initial'];final=request['final'];optical=request['optical'];control=request['controls'];basis=request['tensor_basis']
    if translated and (not correlated_source or basis.get('coordinate_translation')!='common_initial_curvature_force_balance'):
        raise ValueError('common translated basis requires the qualified original correlated source and explicit force-balance rule')
    reference=request['reference']
    if not all(reference.get(k) for k in ('coordinate_basis_id','geometry_id','electronic_gauge_id','source_sha256')):
        raise ValueError('identified coordinate, electronic and source references required')
    gates={k:'PASS' for k in ('fit','kinetic','dvr_basis','dvr_domain','joint_transport','joint_electronic_phase','single_counted_partition')}
    if request['motion_partition'].get('dvr_modes')==[]:
        gates.update({k:'NOT_APPLICABLE' for k in ('fit','dvr_basis','dvr_domain')})
    if request['qualifications']!=gates:raise ValueError('qualified common input fields required')
    if not correlated_source and any(np.any(np.asarray(initial[key])) for key in ('dvr_mixed_potential_cm','dvr_mixed_momentum_imag_cm')):
        raise ValueError('interacting initial Gibbs tensor purification requires its independent qualification')
    n=len(initial['frequencies_cm']);limit=dict(maximum_states=control['maximum_states'],maximum_bytes=control['maximum_bytes'])
    # Validate the supplied complete fields through the established standard
    # owner in a one-word space; this does not supply or replace the tensor H.
    assemble_correlated_operators(initial,final,optical,request['temperature_K'],np.ones(2*n,np.int64),0,limit,
        allow_local_unstable_final=request.get('final_curvature_policy')=='retain_in_local_response')
    generator=b'bounded_quadratic_tensor_generator.v6_certified_trial_operator'+(b'_projector' if projector else b'')
    if one_site:generator+=b'_one_site_global_expansion_same_packet_precision'
    if translated:generator+=b'_common_weyl_translation_all_fields_and_source'
    identity=hashlib.sha256(generator+json.dumps(request,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    root=None if checkpoint_directory is None else Path(checkpoint_directory)/identity
    if root is not None:root.mkdir(parents=True,exist_ok=True)
    if correlated_source and basis.get('prepare_initial_source_only',False):
        from .thermal_tensor_source import load_correlated_tensor_source
        seed,audit,expected=load_correlated_tensor_source(request,maximum_bytes=control['maximum_bytes'],status_callback=status_callback)
        return vibronic_json_value(dict(schema=request['schema'].replace('request','result'),
            status='CORRELATED_INITIAL_SOURCE_QUALIFIED',reference=request['reference'],
            initial_source_qualification=audit,partition_ratio=audit['norm_squared'],
            expected_optical_strength_au2=expected/audit['norm_squared'],
            scope='identified initial source only; no final response or molecular spectrum'))
    offsets=None
    if translated:
        from .tensor_basis_translation import common_force_balance_offsets
        offsets=common_force_balance_offsets(initial,final,request['temperature_K'])
    fields=thermal_product_fields(initial,final,optical,request['temperature_K'],basis['physical_sizes'],basis['auxiliary_sizes'],coordinate_offsets=offsets)
    if status_callback:status_callback(dict(status='ASSEMBLING_TENSOR_OPERATOR',**fields['audit']))
    # Remove the optical carrier before the H action and its SVD. This
    # changes only a global phase and avoids resolving roundoff on a large
    # electronic energy with a much smaller nuclear-action error budget.
    carrier=float(np.mean(request['reference']['electronic_origins_cm']))
    operator,certificate=quadratic_product_mpo(fields,operator_error_tolerance=basis['operator_error_cm'],
        maximum_workspace_bytes=control['maximum_bytes'],carrier_cm=carrier,
        checkpoint=None if root is None else root/'response_exact_nonquadratic_mpo.pkl')
    if not certificate['qualified']:raise RuntimeError('tensor operator error certificate failed')
    if status_callback:status_callback(dict(status='TENSOR_OPERATOR_QUALIFIED',
        operator_error_bound_cm=certificate['operator_error_bound'],maximum_bond=certificate['maximum_bond'],
        retained_collective_squares=sum(c['retained_collective_squares'] for c in certificate['quadratic_blocks'])))
    if correlated_source:
        from .thermal_tensor_source import load_correlated_tensor_source
        seed,initial_audit,expected_strengths=load_correlated_tensor_source(request,maximum_bytes=control['maximum_bytes'],status_callback=status_callback)
        partition=float(initial_audit['norm_squared'])
        if translated:
            from .tensor_basis_translation import translate_correlated_tensor_source
            available=basis['source_error']-initial_audit['coefficient_error_bound']
            if available<=0:raise ValueError('original source conversion leaves no translation error budget')
            seed,translation=translate_correlated_tensor_source(seed,
                fields['audit']['common_coordinate_offsets_interleaved'],absolute_error=available,
                maximum_bytes=control['maximum_bytes'],status_callback=status_callback)
            initial_audit=dict(initial_audit,common_translation=translation,
                coefficient_error_bound=initial_audit['coefficient_error_bound']+translation['coefficient_error_bound'])
    else:
        seed=product_thermal_seed(fields);initial_audit=dict(exact_separable_initial_Gibbs=True)
        partition=1.;expected_strengths=fields['reference_seed_optical_strength']
    times=np.arange(basis['time_points'])*basis['time_step_fs']
    grid=np.asarray(control['grid_cm'],float);total=np.zeros(len(grid));checks=[]
    enrichment_operator=None;enrichment_certificate=None
    if certified_trial:
        from .vibronic_harmonic import PHASE_PER_CM_FS
        # This second operator generates trial directions only. Its norm
        # error plus the vector-action error fits the already declared
        # first-order enrichment budget. Every local exponential below
        # continues to use the original, tightly qualified Hamiltonian.
        direction_budget=control['purification_tolerance']/(PHASE_PER_CM_FS*basis['time_step_fs'])
        enrichment_operator,enrichment_certificate=quadratic_product_mpo(fields,
            operator_error_tolerance=direction_budget/2,
            maximum_workspace_bytes=control['maximum_bytes'],carrier_cm=carrier)
        if not enrichment_certificate['qualified']:
            raise RuntimeError('trial-direction operator certificate failed')
        if status_callback:status_callback(dict(status='TRIAL_OPERATOR_QUALIFIED',
            operator_error_bound_cm=enrichment_certificate['operator_error_bound'],
            maximum_bond=enrichment_certificate['maximum_bond'],
            retained_collective_squares=sum(c['retained_collective_squares'] for c in enrichment_certificate['quadratic_blocks'])))
    carrier=float(np.mean(request['reference']['electronic_origins_cm']))
    for channel,terms in enumerate(fields['optical']):
        if not terms:continue
        mu,cert=exact_product_sum_mpo(terms,maximum_workspace_bytes=control['maximum_bytes'],
            checkpoint=None if root is None else root/f'optical_{channel}_exact_mpo.pkl')
        if not cert['qualified']:raise RuntimeError('tensor optical operator certificate failed')
        source,source_round=_tensor_apply(mu,seed,basis['source_error'],control['maximum_bytes'])
        norm2=_tensor_norm(source)**2;expected=float(expected_strengths[channel])
        if abs(norm2-expected)>control['purification_tolerance']*max(1.,expected):
            raise RuntimeError('tensor optical source completeness failed')
        if projector:
            from .tensor_projector_response import projector_time_correlation
            correlation,audit=projector_time_correlation(operator,source,times,
                local_tolerance=control['purification_tolerance'],maximum_local_steps=basis['maximum_local_steps'],
                energy_offset_cm=carrier,
                enrichment_first_order_packet_error=control['purification_tolerance'],
                enrichment_operator=enrichment_operator,one_site=one_site,
                enrichment_operator_error_cm=0. if enrichment_certificate is None else enrichment_certificate['operator_error_bound'],
                truncation_error=basis['source_error'],
                action_vector_error_cm=basis['action_vector_error_cm'],
                maximum_bytes=control['maximum_bytes'],maximum_actions=control['maximum_steps'],
                operator_sha256=identity,spectral_window_cm=float(grid[-1]-grid[0]),sigma_cm=control['sigma_cm'],
                filtered_tail_relative_L1=control['relative_l1_tolerance']/10,
                checkpoint_directory=None if root is None else root/f'channel_{channel}',
                status_callback=None if status_callback is None else lambda x:status_callback(dict(channel=channel,**x)))
        else:
            correlation,audit=tensor_time_correlation(operator,source,times,block_fs=basis['block_fs'],
                maximum_actions=control['maximum_steps'],maximum_local_steps=basis['maximum_local_steps'],
                action_tolerance=control['purification_tolerance'],vector_error_tolerance=basis['action_vector_error_cm'],
                maximum_bytes=control['maximum_bytes'],carrier_cm=0.,
                reorthogonalize=basis['full_reorthogonalization'],operator_sha256=identity,
                spectral_window_cm=float(grid[-1]-grid[0]),sigma_cm=control['sigma_cm'],
                filtered_tail_relative_L1=control['relative_l1_tolerance']/10,
                checkpoint_directory=None if root is None else root/f'channel_{channel}',
                status_callback=None if status_callback is None else lambda x:status_callback(dict(channel=channel,**x)))
        density,time_checks=qualify_thermal_correlation_profile(times,correlation,grid,
            sigma_cm=control['sigma_cm'],carrier_cm=carrier,
            relative_l1_tolerance=control['relative_l1_tolerance'],
            packet_norm_drift=audit['relative_packet_norm_drift'],
            Gaussian_tail_relative_L1_bound=audit['Gaussian_filtered_tail_relative_L1_bound'])
        fft=time_checks['Fourier'];alias=time_checks['alias_relative_L1'];window=time_checks['window_relative_L1']
        if not time_checks['qualified']:raise RuntimeError('tensor time-grid, window or unitarity check failed')
        total+=density;checks.append(dict(channel=channel,expected_source_strength=expected/partition,source_strength=norm2/partition,
            raw_initial_packet_source_strength=norm2,
            source_rounding=source_round,time=audit,Fourier=fft,alias_relative_L1=alias,window_relative_L1=window))
    return vibronic_json_value(dict(schema=request['schema'].replace('request','result'),configuration_sha256=identity,
        status='TENSOR_BASIS_REFINEMENT_REQUIRED',reference=request['reference'],pes_model=request['pes_model'],
        temperature_K=request['temperature_K'],wavenumbers_cm=grid,density_au2_per_cm=total/partition,partition_ratio=partition,initial_source_qualification=initial_audit,
        photon_energy_factor_applied=False,tensor_basis=basis,operator_certificate=certificate,
        checks=checks,trial_operator_certificate=enrichment_certificate,
        time_packet_truncation_error=basis['source_error'],
        common_basis_translation=fields['audit'].get('common_coordinate_offsets_original_order'),
        scope='same thermal Hamiltonian; local modal and tensor-rank convergence remain required'))

def uncoupled_tensor_requests(configuration):
    """Resolve exactly invariant electronic blocks, retaining every source.

    This reduction is valid only when all supplied electronic off-diagonal
    operators vanish exactly. It is not a small-coupling approximation.
    """
    from copy import deepcopy
    request=configuration;initial=request['initial'];final=request['final'];optical=request['optical']
    nl=len(initial['dvr_hamiltonian_cm']);ne=len(final['potential_cm']);nm=len(initial['frequencies_cm'])
    h=np.asarray(final['dvr_hamiltonian_cm']).reshape(ne,nl,ne,nl)
    q=np.asarray(final['dvr_mixed_potential_cm']).reshape(nm,ne,nl,ne,nl)
    p=np.asarray(final['dvr_mixed_momentum_imag_cm']).reshape(nm,ne,nl,ne,nl)
    g=np.asarray(final['linear_couplings_cm']).reshape(nm,ne,ne)
    mu=np.asarray(optical['dvr_dipoles_au']).reshape(ne,3,nl,nl)
    derivative=np.asarray(optical['sam_derivatives_au']).reshape(nm,ne,3)
    for i in range(ne):
        for j in range(ne):
            if i!=j and (np.any(h[i,:,j,:]) or np.any(q[:,i,:,j,:])
                    or np.any(p[:,i,:,j,:]) or np.any(g[:,i,j])):
                raise ValueError('electronic-block reduction requires exactly zero interstate operators')
    blocks=[]
    for state in range(ne):
        block=deepcopy(request);target=block['final']
        target['potential_cm']=final['potential_cm'][state:state+1]
        target['kinetic_cm']=final['kinetic_cm'][state:state+1]
        target['linear_couplings_cm']=g[:,state:state+1,state:state+1].tolist()
        target['dvr_hamiltonian_cm']=h[state,:,state,:].tolist()
        target['dvr_mixed_potential_cm']=q[:,state,:,state,:].tolist()
        target['dvr_mixed_momentum_imag_cm']=p[:,state,:,state,:].tolist()
        block['optical']['dvr_dipoles_au']=mu[state:state+1].tolist()
        block['optical']['sam_derivatives_au']=derivative[:,state:state+1].tolist()
        ref=block['reference'];ref['electronic_origins_cm']=ref['electronic_origins_cm'][state:state+1]
        if 'electronic_state_labels' in ref:ref['electronic_state_labels']=ref['electronic_state_labels'][state:state+1]
        block['tensor_basis'].pop('split_uncoupled_electronic_blocks',None)
        blocks.append(block)
    return blocks


def run_tensor_thermal_workflow(configuration,*,checkpoint_directory=None,status_callback=None):
    """Registered SATI entry with optional exact invariant-block reduction."""
    if not configuration.get('tensor_basis',{}).get('split_uncoupled_electronic_blocks',False):
        return _run_tensor_thermal_block(configuration,checkpoint_directory=checkpoint_directory,status_callback=status_callback)
    from pathlib import Path
    from .vibronic_workflow import vibronic_json_value
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    blocks=uncoupled_tensor_requests(configuration)
    requested=configuration['tensor_basis'].get('electronic_block_workers',1)
    if isinstance(requested,bool) or not isinstance(requested,int) or requested<1:
        raise ValueError('positive integer electronic block worker count required')
    workers=min(requested,len(blocks));lock=Lock()
    for block in blocks:
        block['controls']['maximum_bytes']=configuration['controls']['maximum_bytes']//workers
    def run_block(item):
        index,block=item
        root=None if checkpoint_directory is None else Path(checkpoint_directory)/f'electronic_block_{index}'
        def progress(record):
            if status_callback:
                with lock:status_callback(dict(electronic_block=index,**record))
        return _run_tensor_thermal_block(block,checkpoint_directory=root,status_callback=progress)
    if workers==1:results=[run_block(item) for item in enumerate(blocks)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:results=list(pool.map(run_block,enumerate(blocks)))
    first=results[0];density=sum(np.asarray(r['density_au2_per_cm']) for r in results)
    for result in results:
        if result['wavenumbers_cm']!=first['wavenumbers_cm']:raise ArithmeticError('invariant-block grids differ')
    return vibronic_json_value(dict(schema=first['schema'],status='TENSOR_BASIS_REFINEMENT_REQUIRED',
        reference=configuration['reference'],pes_model=configuration['pes_model'],temperature_K=configuration['temperature_K'],
        wavenumbers_cm=first['wavenumbers_cm'],density_au2_per_cm=density,photon_energy_factor_applied=False,
        tensor_basis=configuration['tensor_basis'],electronic_block_results=results,
        partition_ratio=first.get('partition_ratio',1.),
        initial_source_qualification=first.get('initial_source_qualification'),
        checks=[dict(electronic_block=i,**c) for i,r in enumerate(results) for c in r['checks']],
        exact_invariant_electronic_block_reduction=True,electronic_block_workers=workers,
        total_declared_workspace_bytes=configuration['controls']['maximum_bytes'],
        scope='exact direct sum of uncoupled electronic sectors; molecular modal convergence remains required'))
