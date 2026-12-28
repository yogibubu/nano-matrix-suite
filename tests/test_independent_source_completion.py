import numpy as np
from scipy.sparse import eye
from matrix_trinity.independent_source_completion import gaussian_hamiltonian_source,complete_independent_sources
from matrix_trinity.independent_state_basis import gaussian_source_coefficients
from matrix_trinity.thermofield_lvc import _occupations,_counts,weighted_thermofield_hamiltonian
from matrix_trinity.quadratic_thermofield import weighted_quadratic_residual


def test_hamiltonian_gaussian_source_retains_exterior_words():
    w=np.array([1,1]);small=_occupations(w,6,_counts(w,6));large=_occupations(w,8,_counts(w,8))
    generator=dict(matrix=np.array([[.12,.08],[.08,-.15]]),linear=np.array([.4,-.3]),log_ground=-.3,
        constant=np.array([.8,-.4,.2]),insertion=np.array([[.1,.2],[-.2,.03],[.04,-.1]]))
    f=np.array([500.,-700.]);g=np.array([40.,-60.]);q=np.array([[90.,45.],[45.,-30.]]);p=np.array([[20.,-50.],[-50.,40.]])
    actual=gaussian_hamiltonian_source(small,w,6,generator,f,15000.,g,q,p,maximum_integrals=10000)
    base,_=weighted_thermofield_hamiltonian(f,[[15000.]],g[:,None,None],w,8,maximum_states=10000,maximum_bytes=10000000)
    residual,_=weighted_quadratic_residual(q,p,w,8,maximum_states=10000,maximum_bytes=10000000)
    source=gaussian_source_coefficients(generator,large,maximum_integrals=10000)
    applied=(base+residual)@source;lookup={tuple(x):i for i,x in enumerate(large)}
    expected=applied[[lookup[tuple(x)] for x in small]]
    np.testing.assert_allclose(actual,expected,rtol=3e-13,atol=2e-10)


def test_union_completion_has_exact_strength_and_same_basis_for_both_cases():
    from scipy.linalg import eigh
    from matrix_trinity.independent_state_basis import independent_state_basis_plan,assemble_independent_state_thermal
    f=np.array([600.]);g0=np.array([.3]);e=np.diag([10000.,11000.]);g=np.array([[[1400.,50.],[50.,-1000.]]])
    off=g.copy();off[:,0,1]=off[:,1,0]=0.;q=np.array([[[500.]],[[800.]]]);p=np.full((2,1,1),600.)
    zi=np.zeros((1,1,1));zf=np.zeros((1,2,2))
    initial=dict(frequencies_cm=f,linear_cm=g0,dvr_hamiltonian_cm=[[0.]],dvr_mixed_potential_cm=zi,dvr_mixed_momentum_imag_cm=zi)
    ad=dict(potential_cm=q,kinetic_cm=p,linear_couplings_cm=off,dvr_hamiltonian_cm=e,dvr_mixed_potential_cm=zf,dvr_mixed_momentum_imag_cm=zf)
    final=dict(ad,linear_couplings_cm=g)
    mu=np.array([[1.,0.,0.],[.4,0.,0.]]);der=np.array([[[.02,0.,0.],[-.01,0.,0.]]])
    oa=dict(dvr_dipoles_au=mu[:,:,None,None],sam_derivatives_au=der)
    oc=dict(oa,sam_derivatives_au=der*1.1)
    plan=independent_state_basis_plan(initial,ad,oa,oc,300.)
    for surface in plan:surface['weights']=np.ones(2,np.int64)
    limits=dict(maximum_states=20000,maximum_bytes=256*1024**2)
    signatures=[]
    for coupled,optical,field in [(True,oc,final),(False,oa,ad)]:
        h,src,raw=assemble_independent_state_thermal(initial,ad,field,optical,300.,plan,8,limits,coupled=coupled)
        completed,source,audit=complete_independent_sources(h,src,initial,field,optical,300.,plan,8,limits,basis_optical=[oa,oc],coupled=coupled)
        dense=completed@np.eye(completed.shape[0]);np.testing.assert_allclose(dense,dense.T,atol=1e-10)
        assert audit['relative_source_strength_omission']<1e-12
        assert audit['shared_union_optical_basis'] and not audit['source_normalization_changed']
        signatures.append([a['residual_eigenvalues'] for a in audit['states']])
        # A separate physical oscillator eigensystem gives the thermal first
        # moment, including kinetic mixing, displacement and the entire HT field.
        n=72;lower=np.diag(np.sqrt(np.arange(1,n)),1);x=(lower+lower.T)/np.sqrt(2)
        h0=np.diag(600.*np.arange(n))+g0[0]*x;ei,ui=eigh(h0)
        blocks=[np.diag(600.*np.arange(n))+e[s,s]*np.eye(n)+g[0,s,s]*x+.5*(q[s,0,0]-600.)*(x@x) for s in range(2)]
        lam=50. if coupled else 0.
        hf=np.block([[blocks[0],lam*x],[lam*x,blocks[1]]])
        d=np.asarray(optical['sam_derivatives_au']);dipole=np.vstack([mu[s,0]*np.eye(n)+d[0,s,0]*x for s in range(2)])
        boltzmann=np.exp(-(ei-ei[0])/(.6950348004861274*300.));boltzmann/=boltzmann.sum()
        vectors=dipole@ui
        moment=float(np.sum(boltzmann*(np.sum(vectors*(hf@vectors),axis=0)-ei*np.sum(vectors*vectors,axis=0))))
        actual=float(np.sum(source.toarray()*(completed@source.toarray())))
        np.testing.assert_allclose(actual,moment,rtol=2e-12,atol=1e-8)
    np.testing.assert_array_equal(signatures[0],signatures[1])
