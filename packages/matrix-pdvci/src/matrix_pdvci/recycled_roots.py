"""Recycled low-root subspaces across nested selected spaces."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import eigsh,LinearOperator


def embedded_root_overlaps(old_states, old_vectors, states, vectors):
    """Squared overlaps in the common orthonormal product basis.

    The rows of both bases must refer to the same one-mode eigenfunctions;
    missing rows contribute zero. Do not renormalize lost projection weight.
    """
    lookup = {tuple(state): i for i, state in enumerate(states)}
    common = [(i, lookup[tuple(state)]) for i, state in enumerate(old_states)
              if tuple(state) in lookup]
    if not common:
        return np.zeros((old_vectors.shape[1], vectors.shape[1]))
    old_rows, new_rows = np.asarray(common).T
    return abs(old_vectors[old_rows].conj().T @ vectors[new_rows])**2


def assign_roots_by_overlap_and_character(character, overlaps=None,*,minimum_relative_character=None):
    """One-to-one vibrational labels, independent of energy or experiment.

    Character strengths are normalized separately for each requested label.
    With a preceding frame, maximize O*(1+C)/2: overlap is primary and
    character resolves comparable overlaps. A factor-of-two larger overlap
    cannot be overturned by character. Without a frame, use character alone.
    Return the actual overlap and character separately, including ambiguities;
    a root assignment is not a convergence certificate.
    """
    character = np.asarray(character, dtype=float)
    if (character.ndim != 2 or character.shape[0] > character.shape[1]
            or not np.all(np.isfinite(character)) or np.any(character < 0)):
        raise ValueError('character must be a finite nonnegative label-by-root matrix')
    maximum = np.max(character, axis=1, keepdims=True)
    normalized = np.divide(character, maximum, out=np.zeros_like(character), where=maximum > 0)
    if overlaps is None:
        score = normalized
    else:
        overlaps = np.asarray(overlaps, dtype=float)
        if (overlaps.shape != character.shape or not np.all(np.isfinite(overlaps))
                or np.any(overlaps < 0) or np.any(overlaps > 1+1e-8)):
            raise ValueError('overlaps must be squared normalized-state overlaps matching character')
        score = overlaps * (1+normalized) / 2
    reinitialized=[]
    if minimum_relative_character is not None:
        if not 0<minimum_relative_character<=1:raise ValueError('relative character threshold must lie in (0,1]')
        eligible=normalized>=minimum_relative_character
        if overlaps is not None:
            for i in range(len(character)):
                if np.max(np.where(eligible[i],overlaps[i],0.))<.5:
                    score[i]=normalized[i];reinitialized.append(i)
        # First retain physical coordinate character; then follow overlap
        # inside that band/polyad. A continuous unrelated eigenvector cannot
        # silently inherit a vibrational label after losing its character.
        score=score+(len(character)+1)*eligible
    labels, roots = linear_sum_assignment(-score)
    selected = score[labels, roots]
    alternatives = score.copy()
    alternatives[labels, roots] = -np.inf
    margin = selected - np.max(alternatives, axis=1)
    return roots, dict(
        criterion='overlap*(1+row-normalized-character)/2' if overlaps is not None else 'character initialization',
        squared_overlaps=None if overlaps is None else overlaps[labels, roots].tolist(),
        normalized_character=normalized[labels, roots].tolist(),
        character_strengths=character[labels, roots].tolist(),
        score_margins=margin.tolist(),
        character_reinitialized_labels=reinitialized,
        minimum_relative_character=minimum_relative_character,
        ineligible_character_labels=[] if minimum_relative_character is None else np.flatnonzero(normalized[labels,roots]<minimum_relative_character).tolist(),
        missing_character_labels=np.flatnonzero(maximum[:, 0] == 0).tolist(),
        unresolved_overlap_labels=[] if overlaps is None else np.flatnonzero(overlaps[labels, roots] < .5).tolist())


class RecycledRoots:
    def __init__(self):self.frames={}
    def clear(self):self.frames.clear()

    def solve(self,matrix,states,roots,*,signature,purpose='effective',enabled=True,tolerance=1e-11,diagonal=None,maximum_subspace=96):
        states=tuple(states);size=len(states);frame=self.frames.get(purpose) if enabled else None
        if frame is not None and frame[0]!=signature:frame=None
        info=dict(recycled_roots=0,recycled_rows=0,eigensolver='dense',recycling_fallback=False)
        mapped=None
        if frame is not None:
            _,old_states,old_e,old_vectors=frame;lookup={n:i for i,n in enumerate(states)}
            mapped=np.zeros((size,old_vectors.shape[1]),dtype=old_vectors.dtype);common=0
            for j,n in enumerate(old_states):
                if n in lookup:mapped[lookup[n]]=old_vectors[j];common+=1
            if common:info.update(recycled_roots=min(roots,mapped.shape[1]),recycled_rows=common)
            else:mapped=None
        if isinstance(matrix,LinearOperator):
            from .matrix_free import block_davidson
            if diagonal is None:raise ValueError('matrix-free Davidson requires a preconditioner diagonal')
            e,u,extra=block_davidson(matrix,roots,diagonal,initial=mapped,tolerance=tolerance,maximum_subspace=maximum_subspace)
            info.update(extra,eigensolver='recycled-block-davidson' if mapped is not None else 'block-davidson')
        elif size>256 and roots<size-1:
            rng=np.random.default_rng(73129);noise=rng.normal(size=size)
            if np.iscomplexobj(matrix.data):noise=noise+1j*rng.normal(size=size)
            start=noise
            if mapped is not None:
                count=min(roots,mapped.shape[1]);start=np.sum(mapped[:,:count],axis=1)/np.sqrt(count)
                start=start+1e-4*noise/np.linalg.norm(noise)
                info['eigensolver']='recycled-arpack'
            else:info['eigensolver']='arpack'
            vector_actions=[0]
            def counted(v):
                vector_actions[0]+=1
                return matrix@v
            counted_matrix=LinearOperator(matrix.shape,matvec=counted,dtype=matrix.dtype)
            e,u=eigsh(counted_matrix,k=roots,which='SA',tol=tolerance,v0=start)
            order=np.argsort(e);e,u=e[order],u[:,order]
            if mapped is not None and float(np.max(np.linalg.norm(matrix@u-u*e,axis=0)))>1e-7:
                info['recycling_fallback']=True
                e,u=eigsh(counted_matrix,k=roots,which='SA',tol=min(tolerance,1e-12),v0=noise)
                order=np.argsort(e);e,u=e[order],u[:,order];info['eigensolver']='arpack-fallback'
            info['arpack_vector_actions']=vector_actions[0]
        else:
            e,u=np.linalg.eigh(matrix.toarray());e,u=e[:roots],u[:,:roots]
        if mapped is not None:
            overlaps=mapped.conj().T@u;old,new=linear_sum_assignment(-abs(overlaps)**2);matches=[]
            for i,j in zip(old,new):
                value=overlaps[i,j]
                if abs(value):u[:,j]*=np.conj(value)/abs(value) if np.iscomplexobj(u) else np.sign(value.real)
                matches.append((int(i),int(j),float(abs(value)**2)))
            info['previous_root_matches']=matches
        if enabled:
            # Bound retained eigenvectors independently of a dense full solve.
            keep=min(len(e),128,(64*1024**2)//max(1,size*u.dtype.itemsize))
            if keep:self.frames[purpose]=(signature,states,e[:keep].copy(),u[:,:keep].copy())
        info['recycled_eigenpair_residual_cm']=float(np.max(np.linalg.norm(matrix@u-u*e,axis=0)))
        return e,u,info

    def solve_tracked(self,matrix,states,initial,*,signature,tolerance=1e-7,maximum_actions=96):
        """Reuse TRINITY's target Davidson; qualify original-H residuals."""
        from matrix_trinity.vibrational_dmrg import _local_target_davidson
        from .runtime import execution_policy,worker_count
        guess=np.asarray(initial)
        if guess.ndim!=2 or guess.shape[0]!=len(states) or not np.isfinite(guess).all() or np.any(np.linalg.norm(guess,axis=0)<1e-12):
            raise ValueError('Finite target vectors must use the selected product basis')
        values=[];vectors=[];records=[]
        with execution_policy(worker_count(),blas_threads=min(8,worker_count())):
            for column in guess.T:
                anchor=column/np.linalg.norm(column);x=anchor.copy()
                scale=max(1.,np.linalg.norm(matrix@x))
                for budget in (maximum_actions,2*maximum_actions,4*maximum_actions):
                    energy,x,info=_local_target_davidson(matrix,x,test_vector=anchor,
                        maximum_actions=min(len(states),max(2,budget)),relative_tolerance=tolerance/scale)
                    residual=float(np.linalg.norm(matrix@x-energy*x))
                    if residual<=tolerance:break
                if residual>tolerance:raise ValueError(f'Target eigenpair residual remains {residual:g} cm-1')
                values.append(energy);vectors.append(x);records.append(info)
        order=np.argsort(values);e=np.asarray(values)[order];u=np.stack(vectors,axis=1)[:,order]
        if np.max(abs(u.conj().T@u-np.eye(len(e))))>1e-5:
            raise ValueError('Tracked eigenstates coalesced; retain their coupled block')
        # A decoupled analytic vacuum must still be the actual lowest root.
        lower=float(np.min(matrix.diagonal().real-(np.asarray(abs(matrix).sum(axis=1)).ravel()-abs(matrix.diagonal()))))
        ground_check='Gershgorin bound'
        if lower<e[0]-tolerance:
            minimum=float(eigsh(matrix,k=1,which='SA',tol=1e-11,
                v0=np.random.default_rng(73129).normal(size=len(states)),return_eigenvectors=False)[0])
            if minimum<e[0]-10*tolerance:raise ValueError('An eigenstate lies below the tracked reference ground state')
            ground_check='independent lowest eigenpair'
        self.frames['effective']=(signature,tuple(states),e.copy(),u.copy())
        return e,u,dict(eigensolver='TRINITY overlap-targeted Davidson',requested_eigenpairs=len(e),
            full_spectral_diagonalization=False,tracked_iterations=records,ground_check=ground_check,
            recycled_eigenpair_residual_cm=float(np.max(np.linalg.norm(matrix@u-u*e,axis=0))))
