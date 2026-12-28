"""Independent Weyl, ladder and physical thermal checks for displaced SATI."""
import numpy as np
import pytest
from scipy.linalg import expm
from matrix_trinity.state_displaced_oscillators import (
    displaced_linear_product,assemble_state_displaced_harmonic)
from matrix_trinity.thermofield_lvc import _counts,_occupations,KB_CM_K,gaussian_lanczos_profile


def test_gaussian_linear_moments_match_large_exponentials_and_keep_exterior_ladders():
    n=28;a=np.diag(np.sqrt(np.arange(1,n)),1);q=(a+a.T)/np.sqrt(2)
    shift=np.array([.4,-.3]);d=[expm(v*(a.T-a)/np.sqrt(2)) for v in shift]
    words=np.array([[0,0],[1,0],[0,2],[3,1]],int)
    c=np.array([.4,-.1]);g=np.array([[.2,.3],[-.7,.1]])
    actual=displaced_linear_product(words,words,shift,c,g,maximum_bytes=10**7)
    ids=words[:,0]*n+words[:,1]
    overlap=np.kron(d[0],d[1]);moments=[np.kron(d[0]@q,d[1]),np.kron(d[0],d[1]@q)]
    for component in range(2):
        expected=c[component]*overlap+sum(g[k,component]*moments[k] for k in range(2))
        np.testing.assert_allclose(actual[:,:,component],expected[np.ix_(ids,ids)],atol=5e-14,rtol=5e-14)
    one=np.array([[3]],int)
    value=displaced_linear_product(one,one,[.4],[0.],[[1.]],maximum_bytes=10**6)[0,0,0]
    assert value==pytest.approx((d[0]@q)[3,3],abs=1e-14)
    assert abs(value-(d[0][:4,:4]@q[:4,:4])[3,3])>1e-3
    tiny=displaced_linear_product(np.array([[1]]),np.array([[0]]),[1e-25],[1.],[[0.]],maximum_bytes=10**6)[0,0,0]
    np.testing.assert_allclose(tiny,1e-25/np.sqrt(2),rtol=2e-15,atol=0)


def test_translated_interstate_blocks_are_mutual_transposes():
    words=_occupations(np.ones(2,np.int64),3,_counts(np.ones(2,np.int64),3))
    left=np.array([-1.,.2]);right=np.array([.7,-.8]);g=np.array([.1,-.3])
    a=displaced_linear_product(words,words,right-left,[.5+g@right],g[:,None],maximum_bytes=10**7)[:,:,0]
    b=displaced_linear_product(words,words,left-right,[.5+g@left],g[:,None],maximum_bytes=10**7)[:,:,0]
    np.testing.assert_allclose(a,b.T,atol=1e-14,rtol=1e-14)


def _fields(coupling=100.,forces=(900.,-500.),initial_force=.3):
    from matrix_trinity.quadratic_thermofield import diabatic_quadratic_potential
    g=np.array([[[forces[0],coupling],[coupling,forces[1]]]])
    origins=np.array([10000.,11000.]);q,_=diabatic_quadratic_potential(origins,np.full((2,1,1),600.),g)
    initial=dict(frequencies_cm=[600.],linear_cm=[initial_force],dvr_hamiltonian_cm=[[0.]],dvr_mixed_potential_cm=[[[0.]]],dvr_mixed_momentum_imag_cm=[[[0.]]])
    final=dict(potential_cm=q,kinetic_cm=np.full((2,1,1),600.),linear_couplings_cm=g,dvr_hamiltonian_cm=np.diag(origins),dvr_mixed_potential_cm=np.zeros((1,2,2)),dvr_mixed_momentum_imag_cm=np.zeros((1,2,2)))
    optical=dict(dvr_dipoles_au=np.array([[1.,0.,0.],[.4,0.,0.]])[:,:,None,None],sam_derivatives_au=np.array([[[.02,0.,0.],[-.01,0.,0.]]]),representation='diabatic')
    return initial,final,optical


def test_zero_centres_reproduce_the_existing_complete_thermal_operator():
    from matrix_trinity.correlated_thermal_workflow import assemble_correlated_operators
    from matrix_trinity.correlated_dvr_thermal import correlated_optical_sources
    initial,final,optical=_fields(forces=(.3,.3));limits=dict(maximum_states=10000,maximum_bytes=10**8)
    prep,reference,h0,mu,sam,basis=assemble_correlated_operators(initial,final,optical,300.,[1,1],4,limits,allow_local_unstable_final=True)
    operator,source,audit=assemble_state_displaced_harmonic(initial,final,optical,300.,[1,1],4,limits)
    identity=np.eye(operator.shape[0]);left=np.column_stack([operator@v for v in identity]);right=np.column_stack([reference@v for v in identity])
    np.testing.assert_allclose(left,right,atol=3e-11,rtol=1e-14)
    seed=np.zeros(prep.shape[0]);seed[0]=1.
    np.testing.assert_allclose(source.toarray(),correlated_optical_sources(seed,mu,sam).toarray(),atol=1e-14)
    assert audit['normalization_changed'] is False


def test_displaced_thermal_spectrum_matches_an_undoubled_physical_boltzmann_sum():
    initial,final,optical=_fields();limits=dict(maximum_states=10000,maximum_bytes=10**8)
    operator,source,audit=assemble_state_displaced_harmonic(initial,final,optical,300.,[1,1],32,limits)
    grid=np.arange(6500.,12501.,10.)
    actual,_=gaussian_lanczos_profile(operator,np.zeros((2,3)),grid,source_vectors=source,
        sigma_cm=50.,maximum_steps=1600,checkpoint_steps=20,relative_l1_tolerance=1e-10,reduce_components=False)
    n=48;a=np.diag(np.sqrt(np.arange(1,n+1)),1);q=(a+a.T)/np.sqrt(2);p=(a.T-a)/np.sqrt(2)
    q2=(q@q)[:n,:n];p2=-(p@p)[:n,:n];q=q[:n,:n];ho=np.diag(600.*np.arange(n));eye=np.eye(n)
    hi=ho+initial['linear_cm'][0]*q
    blocks=[]
    for s in range(2):
        block=ho+final['dvr_hamiltonian_cm'][s,s]*eye+final['linear_couplings_cm'][0,s,s]*q
        block+=.5*(final['potential_cm'][s,0,0]-600.)*q2
        blocks.append(block)
    hf=np.block([[blocks[0],100.*q],[100.*q,blocks[1]]])
    ei,ui=np.linalg.eigh(hi);ef,uf=np.linalg.eigh(hf)
    weight=np.exp(-(ei-ei[0])/(KB_CM_K*300.));weight/=weight.sum()
    mu=np.vstack([optical['dvr_dipoles_au'][s,0,0,0]*eye+optical['sam_derivatives_au'][0,s,0]*q for s in range(2)])
    amplitude=uf.T@mu@ui;exact=np.zeros(len(grid))
    for j in range(n):exact+=np.exp(-.5*((grid[:,None]-(ef-ei[j]))/50.)**2)@(weight[j]*abs(amplitude[:,j])**2)/(np.sqrt(2*np.pi)*50.)
    assert np.trapezoid(abs(actual-exact),grid)<2e-7
    assert audit['relative_source_strength_omission']<1e-10
    probe=np.random.default_rng(42).normal(size=(operator.shape[0],2));projected=probe.T@np.column_stack([operator@x for x in probe.T])
    np.testing.assert_allclose(projected,projected.T,atol=2e-8,rtol=1e-12)


def test_analytic_vg_conversion_retains_force_completion_and_optical_sum_rule():
    from matrix_trinity.state_displaced_oscillators import independent_vg_harmonic_models
    from matrix_trinity.vibronic_harmonic import harmonic_strength_sum_rule
    initial,final,optical=_fields(coupling=0.)
    models=independent_vg_harmonic_models(initial,final,optical)
    _,_,audit=assemble_state_displaced_harmonic(initial,final,optical,300.,[1,1],4,
        dict(maximum_states=10000,maximum_bytes=10**8))
    expected=sum(harmonic_strength_sum_rule(model,300.)['total'] for model in models)
    assert expected==pytest.approx(sum(audit['expected_strength_by_polarization_au2']),abs=2e-14)
    for s,model in enumerate(models):
        force=final['linear_couplings_cm'][0,s,s];g0=initial['linear_cm'][0]
        assert model.origin_cm==pytest.approx(final['dvr_hamiltonian_cm'][s,s]-(force**2-g0**2)/1200.)
    with pytest.raises(ValueError,match='uncoupled'):
        independent_vg_harmonic_models(*_fields())


def test_general_quadratic_conversion_matches_physical_boltzmann_trace():
    from matrix_trinity.state_displaced_oscillators import independent_quadratic_harmonic_models
    from matrix_trinity.vibronic_td import harmonic_vibronic_correlation
    from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS
    initial,final,optical=_fields(coupling=0.,forces=(150.,-200.))
    final['potential_cm']=np.array([[[550.]],[[780.]]])
    final['kinetic_cm']=np.array([[[640.]],[[690.]]])
    models=independent_quadratic_harmonic_models(initial,final,optical)
    n=48;a=np.diag(np.sqrt(np.arange(1,n+1)),1)
    q=(a+a.T)/np.sqrt(2);p=(a.T-a)/np.sqrt(2)
    q2=(q@q)[:n,:n];p2=-(p@p)[:n,:n];q=q[:n,:n]
    hi=.5*600.*(q2+p2)+initial['linear_cm'][0]*q
    ei,ui=np.linalg.eigh(hi);weight=np.exp(-(ei-ei[0])/(KB_CM_K*300.));weight/=weight.sum()
    times=np.linspace(0.,100.,17)
    for s,model in enumerate(models):
        h=.5*final['potential_cm'][s,0,0]*q2+.5*final['kinetic_cm'][s,0,0]*p2
        h+=final['linear_couplings_cm'][0,s,s]*q+final['dvr_hamiltonian_cm'][s,s]*np.eye(n)
        ef,uf=np.linalg.eigh(h)
        mu=optical['dvr_dipoles_au'][s,0,0,0]*np.eye(n)+optical['sam_derivatives_au'][0,s,0]*q
        strength=abs(uf.T@mu@ui)**2*weight[None,:]
        expected=np.einsum('ij,tij->t',strength,
            np.exp(-1j*PHASE_PER_CM_FS*times[:,None,None]*(ef[:,None]-ei[None,:])))
        actual=harmonic_vibronic_correlation(model,times,temperature_K=300.,workers=1)['correlation']
        np.testing.assert_allclose(actual,expected,atol=2e-10,rtol=2e-10)
