"""Small-P rotational contraction with the common canonical external dressing.

All supplied zero-, one- and two-angular-momentum matrices come from the
same molecular weak form. No electronic or spectral parameter is fitted.
"""
from dataclasses import replace
import numpy as np

from .lam_rotation import _rotational_operators


def dress_lam_rotation_block(hamiltonian_cm,linear_cm,quadratic_cm,sectors,
        selected_vibrations,J,*,target_vibrations_per_sector=2,settings=None,
        representation='Ir',maximum_workspace_bytes=1024**3):
    """Dress one J block sector by sector, never diagonalizing the full Q.

    Returns independent sector records with eigenvalues, wavefunction grades
    for consistent transition properties, and normalized assignment vectors.
    Unsafe external amplitudes return a diagnostic; promotion stays with the
    caller's finite, predeclared small-P hierarchy.
    """
    from matrix_pdvci.effective import canonical_wavefunction_orders
    from matrix_pdvci.selection import DressedSelectionSettings
    from matrix_pdvci.targeted import target_problem

    h=np.asarray(hamiltonian_cm);l=np.asarray(linear_cm);r=np.asarray(quadratic_cm)
    labels=np.asarray(sectors);selected=np.asarray(selected_vibrations)
    if (h.ndim!=2 or h.shape[0]!=h.shape[1] or l.shape!=(3,)+h.shape or r.shape!=(3,3)+h.shape
            or labels.shape!=(len(h),) or labels.dtype.kind not in 'iu'
            or selected.ndim!=1 or selected.dtype.kind not in 'iu' or not len(selected) or len(set(selected))!=len(selected)
            or np.any(selected<0) or np.any(selected>=len(h))
            or isinstance(J,(bool,np.bool_)) or not isinstance(J,(int,np.integer)) or J<0
            or type(target_vibrations_per_sector) is not int or target_vibrations_per_sector<1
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
    records={}
    for sector in np.unique(labels):
        iv=np.flatnonzero(labels==sector);n=len(iv)*nr
        if 6*n*n*np.dtype(complex).itemsize>maximum_workspace_bytes:
            raise MemoryError('Rotational external-sector workspace exceeds the finite budget')
        ix=np.ix_(iv,iv);matrix=np.kron(h[ix],np.eye(nr)).astype(complex)
        if J:
            for a in range(3):matrix+=np.kron(l[a][ix],rot[a])
            for a,b,product in angular_pairs:matrix+=np.kron(r[a,b][ix],product)
        matrix=(matrix+matrix.conj().T)/2
        local=np.flatnonzero(np.isin(iv,selected))
        p=np.array([i*nr+k for i in local for k in range(nr)],int)
        if len(local)<target_vibrations_per_sector:raise ValueError('P contains too few target vibrations in a sector')
        q=np.setdiff1d(np.arange(n),p)
        options=replace(settings,roots=target_vibrations_per_sector*nr)
        result,unsafe=target_problem(matrix,(),p,q,[(int(sector),)]*n,options)
        if result is None:
            records[int(sector)]=dict(status='unsafe_external_amplitudes',
                unsafe_products=np.array([[int(iv[q[i]//nr]),int(q[i]%nr)] for i in unsafe]),
                selected_vibrations=len(local),J=int(J))
            continue
        energies,vectors,wave,*_=result
        orders=canonical_wavefunction_orders(wave,n,vectors)
        records[int(sector)]=dict(status='accepted',energies_cm=energies,
            wavefunction_orders=orders,assignment_vectors=wave.embedding(n)@vectors,
            vibration_indices=iv,selected_vibrations=len(local),external_products=len(q),J=int(J),
            maximum_first_external_amplitude=float(np.max(abs(wave.first@vectors),initial=0)),
            maximum_second_external_amplitude=float(np.max(abs(wave.second@vectors),initial=0)))
    return records


def lam_pdvci_transition_orders(lower, upper, dipole, *, representation='Ir'):
    """Contract rectangular dressed transition amplitudes without Kronecker arrays.

    Endpoints are accepted sector records from ``dress_lam_rotation_block``.
    The three dipole component matrices may connect different vibrational
    spaces. Returned amplitude orders retain canonical normalization and all
    second-order paths through the existing PDVCI property owner.
    """
    from scipy.sparse.linalg import LinearOperator
    from .native_rotor import dipole_transition_matrix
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
                or np.any(iv<0) or np.any(iv>=n) or len(orders)!=3
                or any(x.ndim!=2 or x.shape!=orders[0].shape or x.shape[0]!=len(iv)*(2*J+1)
                       or not np.all(np.isfinite(x)) for x in orders)):
            raise ValueError('Accepted endpoints with matching finite graded wavefunctions required')
        indices.append(iv);waves.append(orders);rotations.append(2*J+1)
    left,right=indices;nl,nr=rotations
    components=mu[:,left[:,None],right[None,:]]
    angular=np.array([dipole_transition_matrix(lower['J'],upper['J'],a,representation) for a in 'abc'])
    shape=(len(left)*nl,len(right)*nr)
    def action(c):
        return np.einsum('aij,akl,jlt->ikt',components,angular,
            np.asarray(c).reshape(len(right),nr,-1),optimize=True).reshape(shape[0],-1)
    op=LinearOperator(shape,matvec=lambda x:action(x).ravel(),matmat=action,dtype=complex)
    zero=LinearOperator(shape,matvec=lambda x:np.zeros(shape[0],complex),
        matmat=lambda x:np.zeros((shape[0],x.shape[1]),complex),dtype=complex)
    return _graded_transition_contraction((op,zero,zero),waves[0],waves[1])
