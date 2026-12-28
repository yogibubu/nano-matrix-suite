"""Target-root contraction of the fixed-partition algebraic continuation.

Bare selected eigenvalues are used only for the final variational contraction
and propagation through unrequested selected roots. External denominators
remain harmonic in both evaluations. No external sums are repeated here.
"""
from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg


def reverse_actions(components, a1, a2, vectors):
    """Apply the graded internal counterterms without matrix commutators."""
    b0,b1,b2=components
    av=a1@vectors; aav=a1@av; a2v=a2@vectors
    z0=b0@vectors
    b1v=b1@vectors;a1z0=a1@z0;b0av=b0@av
    z1=b1v+a1z0-b0av
    z2=(b2@vectors+a1@b1v-b1@av+a2@z0-b0@a2v
        +.5*(a1@a1z0-2*(a1@b0av)+b0@aav))
    return z0,z1,z2


def contract_targets(solver, hgrades, properties, roots, guards, *, algebraic_actions=False):
    frame_started=perf_counter()
    size=len(solver.states)
    rank=min(size,roots+guards)
    bare=tuple(solver._project(p) for p in solver.reference.bare.components)
    hb=sum(bare[1:],bare[0]).tocsr()
    if np.iscomplexobj(hb.data) and not np.any(hb.data.imag):
        hb=sparse.csr_matrix((hb.data.real.copy(),hb.indices,hb.indptr),shape=hb.shape)
    e,u,recycle_info=solver._recycled_roots.solve(hb,solver.states,rank,
        signature=solver.partition_signature,purpose='bare-frame',enabled=solver.recycle_subspace,tolerance=1e-12)
    frame_seconds=perf_counter()-frame_started
    bulk_started=perf_counter()
    finite_info={}
    if algebraic_actions:
        if solver.finite_domain is not None:
            from .finite_actions import finite_target_actions
            h2u,finite_properties,finite_info=finite_target_actions(solver,u,bare)
            du=h2u-bare[2]@u
        else:
            a1=solver._project(solver.reference.generator_first)
            a2=solver._project(solver.reference.generator_second)
            def actions(operator):
                projected=tuple(solver._project(p) for p in operator.components)
                return reverse_actions(projected,a1,a2,u)
            du=actions(solver.reference.transformed)[2]-bare[2]@u
    else:
        delta=.5*((hgrades[2]-bare[2])+(hgrades[2]-bare[2]).getH())
        du=delta@u
    bulk_seconds=perf_counter()-bulk_started
    if np.iscomplexobj(du) and not np.any(du.imag):du=du.real.copy()
    dr=u.conj().T@du
    dr=.5*(dr+dr.conj().T)
    chi=np.zeros_like(u,dtype=np.result_type(u.dtype,du.dtype))
    max_residual=0.
    iterations=[]
    started=perf_counter()
    if rank<size:
        for i in range(rank):
            rhs=-(du[:,i]-u@(u.conj().T@du[:,i]))
            if np.linalg.norm(rhs)<1e-12:
                iterations.append(0);continue
            # Deflation gives all requested roots a positive shift. On the
            # orthogonal complement this is exactly H_PP-e_i, not a new
            # external perturbative denominator.
            shift=max(1.,float(e[-1]-e[0]))
            weights=e[i]-e+shift
            def matvec(v):
                return hb@v-e[i]*v+u@(weights*(u.conj().T@v))
            op=LinearOperator((size,size),matvec=matvec,dtype=chi.dtype)
            diag=np.asarray(hb.diagonal().real-e[i]+np.sum(abs(u)**2*weights,axis=1))
            pre=LinearOperator((size,size),matvec=lambda v:v/np.maximum(diag,1.),dtype=chi.dtype)
            used=[0]
            def callback(v):used[0]+=1
            solution,info=cg(op,rhs,M=pre,rtol=1e-10,atol=1e-12,maxiter=10000,callback=callback)
            if info:
                raise ArithmeticError('selected-root propagation did not converge; enlarge guard_roots')
            solution=solution-u@(u.conj().T@solution)
            residual=hb@solution-e[i]*solution-rhs
            residual-=u@(u.conj().T@residual)
            max_residual=max(max_residual,float(np.linalg.norm(residual)))
            chi[:,i]=solution
            iterations.append(used[0])
    projected_h=tuple(sparse.csr_matrix(u.conj().T@(part@u)) for part in bare)
    projected_h=(projected_h[0],projected_h[1],projected_h[2]+sparse.csr_matrix(dr))
    target=np.diag(e)+dr
    et,c=np.linalg.eigh(target)
    et,c=et[:roots],c[:,:roots]
    out={}
    property_started=perf_counter()
    catalog = solver.reference.properties if algebraic_actions else properties
    requested = getattr(solver, '_requested_property_names', tuple(catalog))
    for name in requested:
        grades = catalog[name]
        if algebraic_actions:
            acted=finite_properties(name) if solver.finite_domain is not None else actions(grades)
        else:acted=tuple(p@u for p in grades)
        b0,b1,b2=[u.conj().T@p for p in acted]
        path=chi.conj().T@acted[0]
        b2=b2+path+path.conj().T
        out[name]=tuple(sparse.csr_matrix(p) for p in (b0,b1,b2))
    property_seconds=perf_counter()-property_started
    diagnostics=dict(target_contraction_dimension=rank,guard_roots=rank-roots,**recycle_info,
        selected_bare_frame_seconds=frame_seconds,
        algebraic_hamiltonian_actions_seconds=bulk_seconds,
        algebraic_property_actions_seconds=property_seconds,
        internal_commutators_materialized=not algebraic_actions,
        selected_hamiltonian_arithmetic=str(hb.dtype),
        **finite_info,
        selected_complement_propagation_seconds=perf_counter()-started,
        selected_complement_maximum_residual_cm=max_residual,
        selected_complement_maximum_norm=float(np.max(np.linalg.norm(chi,axis=0),initial=0)),
        selected_complement_iterations=iterations,
        root_treatment='bare selected targets with complete second-order selected-complement property paths',
        external_denominators='fixed harmonic; unchanged by selected-root contraction')
    residual=target@c-c*et
    return et,u@c,projected_h,out,c,diagnostics,float(np.max(np.linalg.norm(residual,axis=0)))
