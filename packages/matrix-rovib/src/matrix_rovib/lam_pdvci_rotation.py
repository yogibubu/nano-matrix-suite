"""Small-P rotational contraction with the common canonical external dressing.

All supplied zero-, one- and two-angular-momentum matrices come from the
same molecular weak form. No electronic or spectral parameter is fitted.
"""
from dataclasses import replace
import numpy as np

from .lam_rotation import _rotational_operators


def dress_lam_rotation_block(hamiltonian_cm,linear_cm,quadratic_cm,sectors,
        selected_vibrations,J,*,target_vibrations_per_sector=2,settings=None,
        representation='Ir',maximum_workspace_bytes=1024**3,maximum_perturbation_order=2,rotational_correction_cm=None):
    """Dress one J block sector by sector, never diagonalizing the full Q.

    Returns independent sector records with eigenvalues, wavefunction grades
    for consistent transition properties, and normalized assignment vectors.
    Unsafe external amplitudes return a diagnostic; promotion stays with the
    caller's finite, predeclared small-P hierarchy.
    """
    from matrix_pdvci.selection import DressedSelectionSettings
    from matrix_pdvci.targeted import target_problem
    from matrix_pdvci.effective import canonical_wavefunction_orders
    h=np.asarray(hamiltonian_cm);l=np.asarray(linear_cm);r=np.asarray(quadratic_cm)
    labels=np.asarray(sectors);selected=np.asarray(selected_vibrations)
    if (h.ndim!=2 or h.shape[0]!=h.shape[1] or l.shape!=(3,)+h.shape or r.shape!=(3,3)+h.shape
            or labels.shape!=(len(h),) or labels.dtype.kind not in 'iu'
            or selected.ndim!=1 or selected.dtype.kind not in 'iu' or not len(selected) or len(set(selected))!=len(selected)
            or np.any(selected<0) or np.any(selected>=len(h))
            or isinstance(J,(bool,np.bool_)) or not isinstance(J,(int,np.integer)) or J<0
            or type(target_vibrations_per_sector) is not int or target_vibrations_per_sector<1
            or isinstance(maximum_perturbation_order,bool) or not isinstance(maximum_perturbation_order,(int,np.integer)) or not 2<=maximum_perturbation_order<=8
            or isinstance(maximum_workspace_bytes,bool) or not isinstance(maximum_workspace_bytes,(int,np.integer)) or maximum_workspace_bytes<1
            or not all(np.all(np.isfinite(a)) for a in (h,l,r))
            or not np.allclose(h,h.conj().T,atol=1e-9,rtol=1e-11)
            or not np.allclose(l,l.conj().swapaxes(-1,-2),atol=1e-9,rtol=1e-11)
            or not np.allclose(r,r.conj().swapaxes(-1,-2),atol=1e-9,rtol=1e-11)
            or not np.allclose(r,r.swapaxes(0,1),atol=1e-9,rtol=1e-11)):
        raise ValueError('Finite common Hermitian operators and small selected vibration indices required')
    forbidden=labels[:,None]!=labels[None,:]
    if any(np.max(abs(a[...,forbidden]),initial=0)>1.e-7 for a in (h,l,r)):
        raise ValueError('The supplied Hamiltonian mixes its declared sectors')
    settings=settings or DressedSelectionSettings(workers=1);settings.validate()
    rot=_rotational_operators(int(J),representation);nr=2*int(J)+1
    # Reuse angular products across sectors and contract each symmetric pair
    # once; this avoids three redundant large Kronecker allocations per block.
    angular_pairs=[(a,b,rot[a]@rot[b] if a==b else rot[a]@rot[b]+rot[b]@rot[a])
                   for a in range(3) for b in range(a,3)]
    correction=None if rotational_correction_cm is None else np.asarray(rotational_correction_cm,complex)
    if correction is not None and (correction.shape!=(nr,nr) or not np.all(np.isfinite(correction)) or not np.allclose(correction,correction.conj().T,atol=1e-10)):
        raise ValueError('Finite Hermitian rotational correction required')
    records={}
    for sector in np.unique(labels):
        iv=np.flatnonzero(labels==sector);n=len(iv)*nr
        if 6*n*n*np.dtype(complex).itemsize>maximum_workspace_bytes:
            raise MemoryError('Rotational external-sector workspace exceeds the finite budget')
        ix=np.ix_(iv,iv);matrix=np.kron(h[ix],np.eye(nr)).astype(complex)
        if J:
            for a in range(3):matrix+=np.kron(l[a][ix],rot[a])
            for a,b,product in angular_pairs:matrix+=np.kron(r[a,b][ix],product)
        if correction is not None:matrix+=np.kron(np.eye(len(iv)),correction)
        matrix=(matrix+matrix.conj().T)/2
        local=np.flatnonzero(np.isin(iv,selected))
        p=np.array([i*nr+k for i in local for k in range(nr)],int)
        if len(local)<target_vibrations_per_sector:raise ValueError('P contains too few target vibrations in a sector')
        q=np.setdiff1d(np.arange(n),p)
        options=replace(settings,roots=target_vibrations_per_sector*nr)
        if maximum_perturbation_order==2:
            result,unsafe=target_problem(matrix,(),p,q,[(int(sector),)]*n,options)
        else:
            from matrix_pdvci.targeted_orders import target_problem_orders
            result,unsafe=target_problem_orders(matrix,p,q,[(int(sector),)]*n,options,
                maximum_order=maximum_perturbation_order)
        if result is None:
            records[int(sector)]=dict(status='unsafe_external_amplitudes',
                unsafe_products=np.array([[int(iv[q[i]//nr]),int(q[i]%nr)] for i in unsafe]),
                selected_vibrations=len(local),J=int(J))
            continue
        if maximum_perturbation_order==2:
            energies,vectors,wave,*_=result
            orders=canonical_wavefunction_orders(wave,n,vectors)
            assignment=wave.embedding(n)@vectors
        else:
            energies=result['energies_cm'];orders=result['wavefunction_orders'];assignment=result['assignment_vectors']
        if not all(np.all(np.isfinite(x)) for x in orders):raise FloatingPointError('Nonfinite canonical perturbation series')
        approximate=sum(orders)
        residual=np.linalg.norm(matrix@approximate-approximate*energies[None,:],axis=0)
        records[int(sector)]=dict(status='accepted',energies_cm=energies,
            wavefunction_orders=orders,assignment_vectors=assignment,
            perturbation_order=int(maximum_perturbation_order),source_eigen_residual_cm=residual,
            normalization_defect=float(np.max(abs(approximate.conj().T@approximate-np.eye(len(energies))))),
            vibration_indices=iv,selected_vibrations=len(local),external_products=len(q),J=int(J),
            maximum_first_external_amplitude=float(np.max(abs(orders[1][q]),initial=0)),
            maximum_second_external_amplitude=float(np.max(abs(orders[2][q]),initial=0)))
    return records


def lam_pdvci_transition_orders(lower, upper, dipole, *, representation='Ir'):
    """Contract rectangular dressed transition amplitudes without Kronecker arrays.

    Endpoints are accepted sector records from ``dress_lam_rotation_block``.
    The three dipole component matrices may connect different vibrational
    spaces. Returned amplitude orders retain canonical normalization and all
    paths through the declared order in the existing PDVCI property owner.
    """
    from scipy.sparse.linalg import LinearOperator
    from .herman_wallis import body_fixed_direction_cosines
    from matrix_pdvci.effective import _graded_transition_contraction
    mu=np.asarray(dipole)
    if mu.ndim!=3 or mu.shape[0]!=3 or not np.all(np.isfinite(mu)):
        raise ValueError('Three finite rectangular dipole matrices required')
    indices=[];waves=[];rotations=[]
    for endpoint,n in ((lower,mu.shape[1]),(upper,mu.shape[2])):
        J=endpoint.get('J');iv=np.asarray(endpoint.get('vibration_indices'))
        orders=tuple(np.asarray(x) for x in endpoint.get('wavefunction_orders',()))
        if (endpoint.get('status')!='accepted' or isinstance(J,(bool,np.bool_))
                or not isinstance(J,(int,np.integer)) or J<0 or iv.ndim!=1
                or iv.dtype.kind not in 'iu' or not len(iv) or len(set(iv))!=len(iv)
                or np.any(iv<0) or np.any(iv>=n) or not 3<=len(orders)<=9
                or any(x.ndim!=2 or x.shape!=orders[0].shape or x.shape[0]!=len(iv)*(2*J+1)
                       or not np.all(np.isfinite(x)) for x in orders)):
            raise ValueError('Accepted endpoints with matching finite graded wavefunctions required')
        indices.append(iv);waves.append(orders);rotations.append(2*J+1)
    if len(waves[0])!=len(waves[1]):raise ValueError('Endpoint perturbation orders must agree')
    left,right=indices;nl,nr=rotations
    components=mu[:,left[:,None],right[None,:]]
    angular=body_fixed_direction_cosines(lower['J'],upper['J'],representation)
    shape=(len(left)*nl,len(right)*nr)
    def action(c):
        return np.einsum('aij,akl,jlt->ikt',components,angular,
            np.asarray(c).reshape(len(right),nr,-1),optimize=True).reshape(shape[0],-1)
    op=LinearOperator(shape,matvec=lambda x:action(x).ravel(),matmat=action,dtype=complex)

    return _graded_transition_contraction((op,)+(None,)*(len(waves[0])-1),waves[0],waves[1])


def apply_lam_rotation_operator(hamiltonian_cm,linear_cm,quadratic_cm,J,columns,*,representation='Ir',rotational_correction_cm=None):
    """Apply the resident unexpanded rovibrational SOP without a full product matrix."""
    h=np.asarray(hamiltonian_cm);l=np.asarray(linear_cm);q=np.asarray(quadratic_cm);c=np.asarray(columns)
    if (h.ndim!=2 or h.shape[0]!=h.shape[1] or l.shape!=(3,)+h.shape or q.shape!=(3,3)+h.shape
            or isinstance(J,bool) or not isinstance(J,(int,np.integer)) or J<0
            or c.ndim!=2 or c.shape[0]!=len(h)*(2*J+1) or not len(h)
            or not np.allclose(q,q.swapaxes(0,1),atol=1e-10,rtol=1e-11)
            or not all(np.all(np.isfinite(x)) for x in (h,l,q,c))):
        raise ValueError('Matching finite source operators and coefficient columns required')
    nr=2*J+1;psi=c.reshape(len(h),nr,-1);flat=psi.reshape(len(h),-1)
    out=(h@flat).reshape(psi.shape).astype(complex);angular=_rotational_operators(J,representation)
    if J:
        for a in range(3):out+=np.einsum('kl,ilr->ikr',angular[a],(l[a]@flat).reshape(psi.shape),optimize=True)
        for a in range(3):
            for b in range(a,3):
                product=angular[a]@angular[b] if a==b else angular[a]@angular[b]+angular[b]@angular[a]
                out+=np.einsum('kl,ilr->ikr',product,(q[a,b]@flat).reshape(psi.shape),optimize=True)
    if rotational_correction_cm is not None:
        correction=np.asarray(rotational_correction_cm,complex)
        if correction.shape!=(nr,nr) or not np.all(np.isfinite(correction)) or not np.allclose(correction,correction.conj().T,atol=1e-10):raise ValueError('Finite Hermitian rotational correction required')
        out+=np.einsum('kl,ilr->ikr',correction,psi,optimize=True)
    return out.reshape(c.shape)
