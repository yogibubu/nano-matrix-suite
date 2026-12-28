"""Independent source-span projection checks for FC/HT Gaussian completion."""
import numpy as np
from scipy.linalg import expm
from matrix_trinity.optical_source_completion import (
    assemble_source_completed_harmonic,quadratic_source_polynomial,polynomial_source_action)
from matrix_trinity.quadratic_thermofield import quadratic_thermofield_parameters
from matrix_trinity.thermofield_lvc import _counts,_occupations
from test_state_displaced_oscillators import _fields


def test_source_completion_retains_full_ht_and_matches_a_large_independent_projection():
    initial,final,optical=_fields(forces=(1400.,-1000.))
    weights=np.ones(2,np.int64);budget=2;limits=dict(maximum_states=20000,maximum_bytes=256*1024**2)
    operator,source,audit=assemble_source_completed_harmonic(initial,final,optical,300.,weights,budget,limits)
    assert audit['primary_basis_source_strength_omission']>.01
    assert audit['relative_source_strength_omission']<1e-14
    assert not audit['source_normalization_changed'] and not audit['hamiltonian_changed']
    f=np.array(initial['frequencies_cm']);g0=np.array(initial['linear_cm']);g=np.array(final['linear_couplings_cm'])
    ft,e,gt,q,p,nb=quadratic_thermofield_parameters(f,final['dvr_hamiltonian_cm'],g,
        final['potential_cm'],final['kinetic_cm'],g0,300.)
    n=32;lower=np.diag(np.sqrt(np.arange(1,n)),1)
    coord=(lower+lower.T)/np.sqrt(2);moment=1j*(lower.T-lower)/np.sqrt(2)
    Q=[np.kron(coord,np.eye(n)),np.kron(np.eye(n),coord)]
    P=[np.kron(moment,np.eye(n)),np.kron(np.eye(n),moment)]
    free=np.diag((ft[0]*np.arange(n)[:,None]+ft[1]*np.arange(n)).ravel())
    H=np.zeros((2*n*n,2*n*n),complex)
    sigma=np.zeros((2,n*n,3));spaces=[]
    words=_occupations(weights,budget,_counts(weights,budget));ids=words[:,0]*n+words[:,1]
    derivative=np.array(optical['sam_derivatives_au']);mu=np.array(optical['dvr_dipoles_au']).reshape(2,3)
    d=np.concatenate((derivative*np.sqrt(nb+1)[:,None,None],derivative*np.sqrt(nb)[:,None,None]))
    constants=mu-np.einsum('kea,k->ea',derivative,g0/f)
    for s,delta in enumerate(audit['thermal_offsets']):
        shift=np.kron(expm(delta[0]*(lower.T-lower)/np.sqrt(2)),
            expm(delta[1]*(lower.T-lower)/np.sqrt(2)))
        primary=shift[:,ids]
        sigma[s,0]=constants[s];sigma[s,n]=d[0,s]/np.sqrt(2);sigma[s,1]=d[1,s]/np.sqrt(2)
        # A separate QR projection of the complete optical subspace. The
        # residual rank is measured by singular values, not the owner's Gram.
        residual=sigma[s]-primary@(primary.T@sigma[s])
        u,value,_=np.linalg.svd(residual,full_matrices=False)
        keep=value>1e-10
        basis=np.column_stack((primary,u[:,keep]));spaces.append(basis)
        for t in range(2):
            block=e[s,t]*np.eye(n*n)+sum(gt[k,s,t]*Q[k] for k in range(2))
            if s==t:
                block=block+free+sum(.5*q[s,i,j]*(Q[i]@Q[j])+.5*p[s,i,j]*(P[i]@P[j]) for i in range(2) for j in range(2))
            H[s*n*n:(s+1)*n*n,t*n*n:(t+1)*n*n]=block
    from scipy.linalg import block_diag
    basis=block_diag(*spaces);reference=basis.T@H@basis;seed=basis.T@sigma.reshape(2*n*n,3)
    dense=operator@np.eye(operator.shape[0]);ev,uv=np.linalg.eigh(dense);er,ur=np.linalg.eigh(reference)
    np.testing.assert_allclose(ev,er,atol=2e-8,rtol=2e-12)
    grid=np.arange(1000.,15000.,20.)
    def profile(energy,vectors,sources):
        strength=np.sum(abs(vectors.T.conj()@sources)**2,axis=1)
        return np.exp(-.5*((grid[:,None]-energy)/70.)**2)@strength/(np.sqrt(2*np.pi)*70.)
    np.testing.assert_allclose(profile(ev,uv,source.toarray()),profile(er,ur,seed),atol=1e-12,rtol=1e-9)
    np.testing.assert_allclose(dense,dense.T,atol=1e-12,rtol=0)


def test_complete_multicomponent_source_gram_and_machine_level_linear_dependencies():
    initial,final,optical=_fields(forces=(1400.,-1000.))
    optical['dvr_dipoles_au']=np.array([[1.,.2,0.],[.4,0.,.1]])[:,:,None,None]
    optical['sam_derivatives_au']=np.array([[[.02,0.,.03],[.01,.04,0.]]])
    _,source,audit=assemble_source_completed_harmonic(initial,final,optical,300.,[1,1],2,
        dict(maximum_states=20000,maximum_bytes=256*1024**2))
    f=np.array(initial['frequencies_cm']);g0=np.array(initial['linear_cm'])
    occupation=1/np.expm1(f/(.6950348004861274*300.))
    d=optical['sam_derivatives_au'];mu=optical['dvr_dipoles_au'].reshape(2,3)-np.einsum('kea,k->ea',d,g0/f)
    expected=mu.T@mu+np.einsum('kea,keb,k->ab',d,d,occupation+.5)
    np.testing.assert_allclose((source.T@source).toarray(),expected,atol=2e-15,rtol=1e-14)
    assert [s['rank'] for s in audit['states']]==[2,2]


def test_normal_ordered_source_action_keeps_exterior_words_and_small_coefficients():
    f=np.array([2.,-3.]);linear=np.array([.2,1e-25])
    q=np.array([[.4,.5],[.5,.1]]);p=np.array([[.7,-.2],[-.2,-.4]])
    polynomial=quadratic_source_polynomial(f,5.,linear,q,p)
    words=np.array([[0,0],[1,0],[0,1]],int);source=np.array([[1.,0.],[.2,.3],[0.,.4]])
    rows,values=polynomial_source_action(polynomial,words,source,maximum_bytes=10**8)
    assert np.max(rows.sum(axis=1))==3
    n=7;a=np.diag(np.sqrt(np.arange(1,n)),1);x=(a+a.T)/np.sqrt(2);y=1j*(a.T-a)/np.sqrt(2)
    Q=[np.kron(x,np.eye(n)),np.kron(np.eye(n),x)];P=[np.kron(y,np.eye(n)),np.kron(np.eye(n),y)]
    h=np.diag((f[0]*np.arange(n)[:,None]+f[1]*np.arange(n)).ravel())+5*np.eye(n*n)
    h=h+sum(linear[k]*Q[k] for k in range(2))+sum(.5*q[i,j]*Q[i]@Q[j]+.5*p[i,j]*P[i]@P[j] for i in range(2) for j in range(2))
    seed=np.zeros((n*n,2));seed[words[:,0]*n+words[:,1]]=source
    actual=np.zeros_like(seed);actual[rows[:,0]*n+rows[:,1]]=values
    np.testing.assert_allclose(actual,h@seed,atol=2e-15,rtol=1e-14)
    tiny=quadratic_source_polynomial(np.zeros(1),0.,[1e-25],np.zeros((1,1)),np.zeros((1,1)))
    r,v=polynomial_source_action(tiny,np.array([[0]]),np.ones((1,1)),maximum_bytes=10**6)
    np.testing.assert_array_equal(r,[[1]])
    np.testing.assert_allclose(v,[[1e-25/np.sqrt(2)]],atol=0,rtol=2e-15)
