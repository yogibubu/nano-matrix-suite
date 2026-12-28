"""Fixed-Hamiltonian spectral diagnostics without target eigenstates.

Huang, JCTC (2026), DOI: 10.1021/acs.jctc.6c02112. Counts are planning
estimates for the supplied finite space, never completeness certificates.
"""
import numpy as np
from scipy.sparse.linalg import aslinearoperator
from scipy.linalg import eigh_tridiagonal


def gram_diagnostics(gram, *, entry_error_bound=0.):
    """Report full overlaps; never discard vectors from a Gram diagonal alone."""
    g=np.asarray(gram,complex)
    if g.ndim!=2 or g.shape[0]!=g.shape[1] or not len(g) or not np.isfinite(g).all():
        raise ValueError('finite square overlap matrix required')
    if not np.isfinite(entry_error_bound) or entry_error_bound<0:
        raise ValueError('nonnegative overlap error bound required')
    arithmetic=64*np.finfo(float).eps*len(g)*max(1.,np.linalg.norm(g,2))
    if np.max(abs(g-g.conj().T))>arithmetic:
        raise ValueError('Hermitian overlap matrix required')
    values=np.linalg.eigvalsh((g+g.conj().T)/2)
    if values[0]<-(arithmetic+len(g)*entry_error_bound):raise ValueError('overlap matrix is not positive semidefinite')
    values=np.maximum(values,0.)
    trace=float(values.sum());square=float(values@values)
    return dict(eigenvalues=values.tolist(),participation_dimension=trace*trace/square if square else 0.,
        resolved_rank=int(np.count_nonzero(values>len(g)*entry_error_bound+arithmetic)),
        eigenvalue_resolution_bound=len(g)*entry_error_bound+arithmetic,
        number_of_vectors=len(g),vectors_discarded=False,
        scope='diagnostic of these vectors; not tensor-bond or molecular-basis convergence')


def packet_moments(source_norm2,image_norm2,cross,*,action_error=0.,energy_offset=0.):
    """Moments of an identified packet from its already available H action.

    If ||image-H packet||<=e, the first-moment error is <=||packet|| e;
    the second-moment error is <=2||image|| e+e^2. The offset restores an
    optical carrier algebraically and is not an energy alignment or fit.
    """
    a,b=float(source_norm2),float(image_norm2);c=complex(cross);e=float(action_error);o=float(energy_offset)
    if min(a,b,e)<0 or not np.isfinite([a,b,c.real,c.imag,e,o]).all():
        raise ValueError('finite packet contractions and nonnegative norm/error required')
    bound1=np.sqrt(a)*e
    return dict(moment0=a,moment1=float(c.real+o*a),
        moment2=float(b+2*o*c.real+o*o*a),
        moment1_error_bound=float(bound1),
        moment2_error_bound=float(2*np.sqrt(b)*e+e*e+2*abs(o)*bound1),
        imaginary_first_moment=float(c.imag),energy_offset=o,
        scope='dipole-strength measure before photon-frequency weighting and broadening')


def krylov_measure(operator,source,*,steps,maximum_bytes):
    """Reorthogonalized Lanczos measure and optional retained Krylov basis."""
    op=aslinearoperator(operator);v=np.asarray(source,complex)
    if op.shape!=(len(v),len(v)) or v.ndim!=1 or not np.isfinite(v).all():
        raise ValueError('matching finite vector and square operator required')
    if isinstance(steps,bool) or not isinstance(steps,int) or steps<1:
        raise ValueError('positive integer Krylov depth required')
    count=min(steps,len(v))
    if 16*len(v)*(count+8)>maximum_bytes:raise MemoryError('preanalysis exceeds declared workspace')
    norm=float(np.linalg.norm(v))
    if norm==0:raise ValueError('nonzero start vector required')
    q=v/norm;bank=[];diagonal=[];off=[];moments=None
    for k in range(count):
        bank.append(q);image=np.asarray(op@q,complex);alpha=np.vdot(q,image)
        arithmetic=128*np.finfo(float).eps*max(1.,np.linalg.norm(image))
        if abs(alpha.imag)>arithmetic:raise ValueError('Hamiltonian action is not Hermitian')
        if k==0:moments=packet_moments(norm*norm,norm*norm*float(np.vdot(image,image).real),norm*norm*alpha)
        diagonal.append(float(alpha.real));vectors=np.column_stack(bank);residual=image.copy()
        for _ in range(2):residual-=vectors@(vectors.conj().T@residual)
        beta=float(np.linalg.norm(residual))
        if beta<=arithmetic or k+1==count:break
        off.append(beta);q=residual/beta
    nodes,u=eigh_tridiagonal(np.array(diagonal),np.array(off),check_finite=False)
    return dict(nodes=nodes,weights=norm*norm*abs(u[0])**2,basis=np.column_stack(bank),
        diagonal=np.array(diagonal),offdiagonal=np.array(off),moments=moments)


def estimate_window_population(operator,window,*,probes,steps,seed,maximum_bytes):
    """Stochastic Lanczos state count: separate sampling and Krylov errors.

    Rademacher starts give an unbiased trace for the exact projector. Finite
    Krylov depth adds an independent quadrature error; standard error below
    describes the random probes only. No rounded estimate is a level count.
    """
    op=aslinearoperator(operator);dimension=op.shape[0];lower,upper=map(float,window)
    if op.shape!=(dimension,dimension) or not np.isfinite([lower,upper]).all() or lower>=upper:
        raise ValueError('square operator and ordered finite window required')
    if isinstance(probes,bool) or not isinstance(probes,int) or probes<2:
        raise ValueError('at least two explicit trace probes required')
    rng=np.random.default_rng(seed);values=[]
    for _ in range(probes):
        v=(2*rng.integers(0,2,size=dimension)-1)/np.sqrt(dimension)
        data=krylov_measure(op,v,steps=steps,maximum_bytes=maximum_bytes)
        inside=(data['nodes']>lower)&(data['nodes']<upper)
        values.append(float(dimension*data['weights'][inside].sum()))
    return dict(estimated_count=float(np.mean(values)),sampling_standard_error=float(np.std(values,ddof=1)/np.sqrt(probes)),
        probe_counts=values,probes=probes,krylov_steps=steps,seed=seed,window=[lower,upper],
        finite_space_dimension=dimension,completeness_certified=False,
        basis_convergence_certified=False,quadrature_error_estimated=False)


def filtered_trial_diagnostics(operator,sources,z,*,steps,maximum_bytes):
    """Full Gram of Krylov-filtered sources at one complex energy.

    Keep filtered vectors and one Krylov bank, instead of every bank at once.
    The small tridiagonal solves do not construct target eigenstates.
    """
    op=aslinearoperator(operator);sources=np.asarray(sources,complex);z=complex(z)
    if sources.ndim!=2 or sources.shape[0]!=op.shape[0] or not sources.shape[1] or not np.isfinite(sources).all():
        raise ValueError('finite columns of trial sources required')
    if not np.isfinite([z.real,z.imag]).all() or z.imag==0:raise ValueError('nonreal finite filter energy required')
    stored=4*sources.nbytes+32*sources.shape[1]**2
    if stored>=maximum_bytes:raise MemoryError('filtered sources exceed declared workspace')
    filtered=[];residuals=[]
    for source in sources.T:
        if np.linalg.norm(source)==0:
            filtered.append(np.zeros(op.shape[0],complex));residuals.append(0.);continue
        data=krylov_measure(op,source,steps=steps,maximum_bytes=maximum_bytes-stored)
        t=np.diag(data['diagonal'])+np.diag(data['offdiagonal'],1)+np.diag(data['offdiagonal'],-1)
        rhs=np.zeros(len(t),complex);rhs[0]=np.linalg.norm(source)
        coefficients=np.linalg.solve(z*np.eye(len(t))-t,rhs)
        vector=data['basis']@coefficients;filtered.append(vector)
        residuals.append(float(np.linalg.norm(z*vector-op@vector-source)))
    vectors=np.column_stack(filtered);g=vectors.conj().T@vectors
    return dict(gram_real=g.real.tolist(),gram_imag=g.imag.tolist(),
        overlap_diagnostics=gram_diagnostics(g),shifted_solve_residuals=residuals,
        filter_energy=[z.real,z.imag],scope='one complex filter energy; final broadening is unchanged')


def run_matrix_preanalysis(request,*,allow_state_count):
    """Evaluate identified finite operator/source archives; no electronic work."""
    import hashlib
    from pathlib import Path
    from scipy.sparse import csr_matrix,issparse
    import zipfile
    maximum_bytes=int(request['maximum_bytes'])
    if maximum_bytes<1:raise ValueError('positive workspace required')
    def fingerprint(path):
        with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    def archive_bytes(path):
        with zipfile.ZipFile(path) as archive:return sum(x.file_size for x in archive.infolist())
    path=Path(request['hamiltonian_npz'])
    if 4*archive_bytes(path)>maximum_bytes:raise MemoryError('operator archive exceeds workspace')
    if fingerprint(path)!=request['hamiltonian_sha256']:
        raise ValueError('Hamiltonian artifact checksum differs')
    with np.load(path,allow_pickle=False) as archive:
        if 'matrix_cm' in archive:matrix=archive['matrix_cm'].copy()
        else:matrix=csr_matrix((archive['data'],archive['indices'],archive['indptr']),shape=tuple(archive['shape']))
    if len(matrix.shape)!=2 or matrix.shape[0]!=matrix.shape[1] or not matrix.shape[0]:raise ValueError('nonempty square Hamiltonian required')
    if not np.isfinite(matrix.data if issparse(matrix) else matrix).all():raise ValueError('finite Hamiltonian required')
    difference=matrix-matrix.conj().T
    scale=max(1.,float(abs(matrix.data).max(initial=0)) if issparse(matrix) else float(abs(matrix).max(initial=0)))
    error=float(abs(difference.data).max(initial=0)) if issparse(difference) else float(abs(difference).max(initial=0))
    if error>128*np.finfo(float).eps*scale:raise ValueError('Hermitian Hamiltonian artifact required')
    result=dict(hamiltonian_sha256=request['hamiltonian_sha256'],finite_space_dimension=matrix.shape[0],
        basis_convergence_certified=False,spectrum_qualified=False,reference_doi='10.1021/acs.jctc.6c02112')
    matrix_bytes=(matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes) if issparse(matrix) else matrix.nbytes
    available=maximum_bytes-4*matrix_bytes
    if 'sources_npz' in request:
        source_path=Path(request['sources_npz'])
        if 8*archive_bytes(source_path)>available:raise MemoryError('source archive exceeds workspace')
        if fingerprint(source_path)!=request['sources_sha256']:
            raise ValueError('source artifact checksum differs')
        with np.load(source_path,allow_pickle=False) as archive:sources=np.asarray(archive['sources'],complex)
        if sources.ndim!=2 or sources.shape[0]!=matrix.shape[0] or not np.isfinite(sources).all():
            raise ValueError('matching finite source columns required')
        if 8*sources.nbytes+64*sources.shape[1]**2>available:raise MemoryError('source moments exceed workspace')
        images=matrix@sources;g=sources.conj().T@sources;c=sources.conj().T@images;h=images.conj().T@images
        result['source_overlap']=gram_diagnostics(g)
        result['source_moments']=[packet_moments(g[k,k].real,h[k,k].real,c[k,k]) for k in range(sources.shape[1])]
        if 'proxy_screening' in request:
            if issparse(matrix) and 64*matrix.shape[0]**2>available:raise MemoryError('dense auxiliary proxy exceeds workspace')
            proxy=matrix.toarray() if issparse(matrix) else matrix
            options=dict(request['proxy_screening'])
            result['proxy_preselection']=screen_proxy_subspaces(proxy,sources,maximum_bytes=available,**options)
        if 'filter_energy_cm' in request:
            real,imag=request['filter_energy_cm']
            result['filtered_trial_space']=filtered_trial_diagnostics(matrix,sources,complex(real,imag),
                steps=int(request['krylov_steps']),maximum_bytes=available)
        del sources,images,g,c,h
    if 'window_count' in request:
        if not allow_state_count:raise ValueError('uniform state counts are not thermal optical strengths; use source diagnostics')
        settings=request['window_count']
        result['window_population']=estimate_window_population(matrix,settings['window_cm'],probes=settings['probes'],
            steps=settings['krylov_steps'],seed=settings['seed'],maximum_bytes=available)
    return result


def screen_proxy_subspaces(matrix,sources,initial_indices,candidate_groups,*,grid_cm,sigma_cm,
        energy_tolerance_cm,strength_tolerance,maximum_bytes):
    """Screen saved auxiliary-state groups before accurate state preparation.

    Oenen, Das and Rauhut, JCP 165, 244112 (2026), DOI 10.1063/5.0362628.
    The third-quartile energy change is reported; retention also monitors
    maximum target-energy and optical-strength changes. Only the inexpensive
    supplied proxy problem is solved. Final-state selection remains separate.
    """
    from scipy.optimize import linear_sum_assignment
    from time import perf_counter
    h=np.asarray(matrix,complex);b=np.asarray(sources,complex);grid=np.asarray(grid_cm,float)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or b.ndim!=2 or b.shape[0]!=len(h):
        raise ValueError('matching proxy Hamiltonian and optical-source columns required')
    if not np.isfinite(h).all() or not np.isfinite(b).all() or not np.allclose(h,h.conj().T,atol=1e-12,rtol=1e-12):
        raise ValueError('finite Hermitian proxy Hamiltonian required')
    if grid.ndim!=1 or len(grid)<2 or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0):
        raise ValueError('ordered finite spectral grid required')
    if not np.isfinite([sigma_cm,energy_tolerance_cm,strength_tolerance]).all() or sigma_cm<=0 or min(energy_tolerance_cm,strength_tolerance)<0:
        raise ValueError('explicit positive width and nonnegative original screening tolerances required')
    def indices(values):
        if any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) for v in values):raise ValueError('integer state indices required')
        result=tuple(map(int,values))
        if not result or len(set(result))!=len(result) or min(result)<0 or max(result)>=len(h):raise ValueError('unique in-range state indices required')
        return result
    initial=indices(initial_indices);groups=[indices(g) for g in candidate_groups]
    if any(set(g)&set(initial) for g in groups):raise ValueError('candidate groups must be external to initial space')
    largest=max([len(initial)]+[len(initial)+len(g) for g in groups])
    if h.nbytes+b.nbytes+64*largest**2+32*largest*len(grid)>maximum_bytes:
        raise MemoryError('proxy screening exceeds original workspace')
    def solve(support):
        energy,u=np.linalg.eigh(h[np.ix_(support,support)])
        strength=np.sum(abs(u.conj().T@b[list(support)])**2,axis=1)
        profile=np.exp(-.5*((grid[:,None]-energy)/sigma_cm)**2)@strength/(np.sqrt(2*np.pi)*sigma_cm)
        return energy,u,strength,profile
    start=perf_counter();e0,u0,f0,s0=solve(initial);records=[];retained=set(initial)
    for group in groups:
        support=initial+group;e,u,f,spectrum=solve(support)
        overlap=abs(u0.conj().T@u[:len(initial)])**2
        rows,matched=linear_sum_assignment(-overlap)
        delta=abs(e[matched]-e0[rows]);intensity=abs(f[matched]-f0[rows])
        profile_error=float(np.trapezoid(abs(spectrum-s0),grid))
        energy_change=float(delta.max(initial=0));strength_change=float(intensity.max(initial=0))
        selected=energy_change>energy_tolerance_cm or strength_change>strength_tolerance or profile_error>strength_tolerance
        if selected:retained.update(group)
        records.append(dict(group=list(group),energy_change_max_cm=energy_change,
            energy_change_third_quartile_cm=float(np.quantile(delta,.75)),strength_change_max=strength_change,
            integrated_profile_change=profile_error,minimum_matching_overlap=float(overlap[rows,matched].min()),selected=selected))
    return dict(recommended_indices=sorted(retained),groups=records,proxy_diagonalizations=1+len(groups),
        elapsed_seconds=perf_counter()-start,reference_doi='10.1063/5.0362628',
        accurate_states_computed=False,final_selection_modified=False,spectrum_qualified=False,
        scope='auxiliary-state preselection; all physical convergence checks remain with the final solver')
