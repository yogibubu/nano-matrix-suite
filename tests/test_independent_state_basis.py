"""Independent physical eigenstates qualify the memory-bounded thermal basis."""
import numpy as np
from scipy.linalg import eigh
from scipy.special import eval_hermite,factorial
from numpy.polynomial.hermite import hermgauss
from matrix_trinity.independent_state_basis import independent_state_basis_plan,assemble_independent_state_thermal,independent_sector_profile
from matrix_trinity.gaussian_moment_gram import gaussian_linear_on_lowering_closures
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,harmonic_gaussian_generator
from matrix_trinity.thermofield_lvc import gaussian_lanczos_profile,KB_CM_K


def test_linear_gaussian_sector_matches_independent_quadrature():
    wi,wf=700.,1200.;ai=np.sqrt(700/wi);af=np.sqrt(700/wf);di,df=.3,-.6
    c,lam=.8,.25
    m=HarmonicVibronicModel([wi],[wf],[[ai/af*np.sqrt(wi/wf)]],[(di-df)/af],0.,
        [c+lam*di,0.,0.],[[lam*ai],[0.],[0.]])
    z=harmonic_gaussian_generator(m);word=np.arange(8)[:,None]
    actual=gaussian_linear_on_lowering_closures(word,word,z,m.transition_dipole_au[0]+z['ht_constant'][0],z['ht_linear'][0],maximum_entries=10000)
    nodes,weight=hermgauss(80);scale=np.sqrt(2/(1/ai**2+1/af**2))
    centre=(di/ai**2+df/af**2)/(1/ai**2+1/af**2);x=centre+scale*nodes
    initial=(x-di)/ai;final=(x-df)/af
    ground=np.exp(-.5*((centre-di)/ai)**2-.5*((centre-df)/af)**2)
    expected=np.empty((8,8))
    for f in range(8):
        for i in range(8):
            expected[f,i]=scale*ground/np.sqrt(np.pi*ai*af*2.**(i+f)*factorial(i)*factorial(f))*np.sum(weight*eval_hermite(i,initial)*eval_hermite(f,final)*(c+lam*x))
    np.testing.assert_allclose(actual,expected,atol=2e-13,rtol=2e-12)


def test_thermal_sector_operator_against_physical_boltzmann_trace():
    f=np.array([600.]);g0=np.array([.3]);e=np.diag([10000.,11000.]);g=np.array([[[1400.,50.],[50.,-1000.]]])
    off=g.copy();off[:,0,1]=off[:,1,0]=0.;kad=np.array([[[500.]],[[800.]]]);p=np.full((2,1,1),600.)
    zi=np.zeros((1,1,1));zf=np.zeros((1,2,2))
    initial=dict(frequencies_cm=f,linear_cm=g0,dvr_hamiltonian_cm=[[0.]],dvr_mixed_potential_cm=zi,dvr_mixed_momentum_imag_cm=zi)
    ad=dict(potential_cm=kad,kinetic_cm=p,linear_couplings_cm=off,dvr_hamiltonian_cm=e,dvr_mixed_potential_cm=zf,dvr_mixed_momentum_imag_cm=zf)
    final=dict(ad,linear_couplings_cm=g)
    mu=np.array([[1.,0.,0.],[.4,0.,0.]]);der=np.array([[[.02,0.,0.],[-.01,0.,0.]]])
    optical=dict(dvr_dipoles_au=mu[:,:,None,None],sam_derivatives_au=der)
    plan=independent_state_basis_plan(initial,ad,optical,optical,300.)
    # Equal unit costs make the independent benchmark domain explicit.
    for s in plan:s['weights']=np.ones(2,np.int64)
    limit=dict(maximum_states=20000,maximum_bytes=256*1024**2)
    h,src,audit=assemble_independent_state_thermal(initial,ad,final,optical,300.,plan,56,limit,coupled=True)
    dense=h@np.eye(h.shape[0]);np.testing.assert_allclose(dense,dense.T,atol=1e-12)
    grid=np.arange(5000.,18001.,10.)
    profile,report=independent_sector_profile(h,src,grid,sigma_cm=50.,maximum_steps=1024,checkpoint_steps=32,relative_l1_tolerance=1e-8)
    n=72;lower=np.diag(np.sqrt(np.arange(1,n)),1);x=(lower+lower.T)/np.sqrt(2)
    h0=np.diag(f[0]*np.arange(n))+g0[0]*x;ei,ui=eigh(h0)
    blocks=[np.diag(f[0]*np.arange(n))+e[s,s]*np.eye(n)+g[0,s,s]*x+.5*(kad[s,0,0]-f[0])*(x@x) for s in range(2)]
    hc=np.block([[blocks[0],g[0,0,1]*x],[g[0,0,1]*x,blocks[1]]]);ec,uc=eigh(hc)
    w=np.exp(-(ei-ei[0])/(KB_CM_K*300.));w/=w.sum()
    amplitude=uc.T@np.vstack([mu[s,0]*np.eye(n)+der[0,s,0]*x for s in range(2)])@ui
    expected=np.zeros(len(grid))
    for i in range(12):expected+=np.exp(-.5*((grid[:,None]-(ec-ei[i]))/50.)**2)@(w[i]*amplitude[:,i]**2)/(50*np.sqrt(2*np.pi))
    assert np.trapezoid(abs(profile-expected),grid)/audit['expected_source_strength_au2']<1e-5
    assert audit['relative_source_strength_omission']<1e-5
    assert not audit['hamiltonian_changed'] and not audit['coefficient_pruning_used']
