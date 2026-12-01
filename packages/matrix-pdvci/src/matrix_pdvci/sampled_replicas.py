"""Pool independent finite Hamiltonian quadratures before nonlinear observables."""
import numpy as np


def pool_complete_eigensystems(eigensystems,*,weights=None,maximum_workspace_bytes=256*1024**2):
    """Reconstruct and average Hamiltonians in one identical orthonormal basis.

    Every spectrum must be complete in that finite basis. The caller verifies
    physical Hamiltonian and basis identities. Averaging eigenvalues or rates
    would define a different operation. Workspace is additional to inputs.
    """
    systems=tuple((np.asarray(e),np.asarray(u)) for e,u in eigensystems)
    if not systems:raise ValueError('at least one complete eigensystem required')
    size=len(systems[0][0]);dtype=np.result_type(float,*[u.dtype for _,u in systems])
    if size<1 or 5*size**2*np.dtype(dtype).itemsize>maximum_workspace_bytes:
        raise MemoryError('pooled finite Hamiltonian exceeds workspace')
    w=np.ones(len(systems)) if weights is None else np.asarray(weights)
    if (w.shape!=(len(systems),) or np.iscomplexobj(w) or not np.all(np.isfinite(w))
            or np.any(w<0) or not np.any(w>0)):
        raise ValueError('finite nonnegative replica weights required')
    w=w/w.max();w=w/w.sum();matrix=np.zeros((size,size),dtype=dtype)
    for (e,u),weight in zip(systems,w):
        if (e.shape!=(size,) or u.shape!=(size,size) or np.iscomplexobj(e)
                or not np.all(np.isfinite(e)) or not np.all(np.isfinite(u))
                or not np.allclose(u.conj().T@u,np.eye(size),atol=1e-9,rtol=1e-9)):
            raise ValueError('complete orthonormal finite eigensystems of equal dimension required')
        matrix+=weight*((u*e)@u.conj().T)
    return .5*(matrix+matrix.conj().T)


def jackknife_hamiltonian_observable(eigensystems, observable, *, maximum_workspace_bytes=256*1024**2):
    """Diagnose replica error and nonlinear bias after Hamiltonian pooling.

    Equal-count independent randomized quadratures are required. The caller
    validates their identities and independence. The returned central value is
    the observable of the pooled Hamiltonian, with no bias correction applied.
    Jackknife estimates are asymptotic diagnostics, not convergence proofs.
    """
    systems = tuple(eigensystems); count = len(systems)
    if count < 3: raise ValueError('at least three independent equal-count replicas required')
    size=len(systems[0][0]);dtype=np.result_type(float,*[np.asarray(u).dtype for _,u in systems])
    if (count+5)*size**2*np.dtype(dtype).itemsize>maximum_workspace_bytes:
        raise MemoryError('cached replica Hamiltonians exceed workspace')
    matrices=[pool_complete_eigensystems([system],maximum_workspace_bytes=maximum_workspace_bytes)
              for system in systems]
    return jackknife_matrix_observable(matrices,observable,maximum_workspace_bytes=maximum_workspace_bytes)


def jackknife_matrix_observable(hamiltonians, observable, *, maximum_workspace_bytes=256*1024**2):
    """Equal-count replica jackknife, reusing already reconstructed Hamiltonians.

    The caller verifies equal quadrature counts, independence and physical
    identities. Inputs are excluded from the additional workspace budget.
    This avoids repeated cubic-cost eigenvector reconstruction and checks.
    """
    matrices=tuple(np.asarray(h) for h in hamiltonians);count=len(matrices)
    if count<3:raise ValueError('at least three independent equal-count replicas required')
    shape=matrices[0].shape
    if len(shape)!=2 or shape[0]!=shape[1] or shape[0]<1:
        raise ValueError('nonempty square replica Hamiltonians required')
    dtype=np.result_type(float,*[h.dtype for h in matrices])
    if 5*shape[0]**2*np.dtype(dtype).itemsize>maximum_workspace_bytes:
        raise MemoryError('matrix jackknife exceeds workspace')
    pooled=np.zeros(shape,dtype=dtype)
    for matrix in matrices:
        if (matrix.shape!=shape or not np.all(np.isfinite(matrix))
                or not np.allclose(matrix,matrix.conj().T,atol=1e-10,rtol=1e-12)):
            raise ValueError('finite Hermitian replica matrices of one dimension required')
        pooled+=matrix/count
    central = np.asarray(observable(pooled))
    if np.iscomplexobj(central) or not np.all(np.isfinite(central)):
        raise ValueError('finite real Hamiltonian observable required')
    omitted = []
    for matrix in matrices:
        value = np.asarray(observable((count*pooled-matrix)/(count-1)))
        if value.shape != central.shape or np.iscomplexobj(value) or not np.all(np.isfinite(value)):
            raise ValueError('consistent finite real replica observables required')
        omitted.append(value)
    omitted = np.array(omitted); mean = omitted.mean(axis=0)
    return dict(value=central, leave_one_out=omitted,
                standard_error=np.sqrt((count-1)/count*np.sum((omitted-mean)**2,axis=0)),
                leading_bias_estimate=(count-1)*(mean-central),replicas=count)


def spectral_source_gradient(energies,vectors,source,kernel_values,kernel_derivatives,*,
                             maximum_workspace_bytes=256*1024**2):
    """Hermitian gradient of a^dagger f(H) a with respect to H.

    The caller supplies the real scalar kernel and its derivative at each
    eigenvalue. Repeated eigenvalues use the analytic derivative. This guides
    quadrature; it does not linearize or replace the final observable.
    """
    e,u,a,f,d=map(np.asarray,(energies,vectors,source,kernel_values,kernel_derivatives))
    n=len(e)
    if (n<1 or e.shape!=(n,) or u.shape!=(n,n) or a.shape!=(n,) or f.shape!=(n,) or d.shape!=(n,)
            or any(np.iscomplexobj(v) for v in (e,f,d))
            or any(not np.all(np.isfinite(v)) for v in (e,u,a,f,d))):
        raise ValueError('complete finite eigensystem, source and real kernel values required')
    if 12*n*n*np.dtype(np.result_type(float,u,a)).itemsize>maximum_workspace_bytes:
        raise MemoryError('spectral gradient exceeds workspace')
    if not np.allclose(u.conj().T@u,np.eye(n),atol=1e-9,rtol=1e-9):raise ValueError('orthonormal full eigenvectors required')
    e,f,d=(np.asarray(v,dtype=float) for v in (e,f,d))
    gaps=e[:,None]-e[None,:]
    close=abs(gaps)<=1e-10*np.maximum(1.,np.maximum(abs(e[:,None]),abs(e[None,:])))
    divided=np.divide(f[:,None]-f[None,:],gaps,out=np.zeros_like(gaps),where=~close)
    derivative=(d[:,None]+d[None,:])/2
    divided[close]=derivative[close]
    c=u.conj().T@a
    gradient=u@(divided*np.outer(c,c.conj()))@u.conj().T
    return .5*(gradient+gradient.conj().T)
