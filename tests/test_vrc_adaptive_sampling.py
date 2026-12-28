"""Independent normalization, analytic-integral and VRC measure checks."""
import numpy as np
import pytest
from scipy.integrate import quad
from matrix_kinetics.adaptive_sampling import HistogramTransport,adaptive_integrate,genetic_minimize,samc_design
from matrix_kinetics.vrc_adaptive import adaptive_canonical_flux,ResolvedTransportDesign
from matrix_kinetics.vrc_tst import CanonicalVRC,RigidFragment,PivotFacet
from matrix_kinetics.vrc_resolved import resolved_surface_flux


def test_autoregressive_density_is_absolutely_normalized():
    rng=np.random.default_rng(42);x=rng.random((512,3));w=np.exp(2*x[:,0]+3*x[:,0]*x[:,2])
    model=HistogramTransport.fit(x,w,bins=4,depth=2)
    cells=np.array(np.meshgrid(*[(np.arange(4)+.5)/4]*3,indexing='ij')).reshape(3,-1).T
    assert model.density(cells).mean()==pytest.approx(1.,abs=2e-14)
    replay=HistogramTransport.from_dict(model.to_dict())
    y,iw=model.sample(7,8)
    np.testing.assert_array_equal(model.density(y),replay.density(y))
    np.testing.assert_allclose(iw*model.density(y),1.,rtol=0,atol=2e-15)


@pytest.mark.parametrize('method',['rqmc','vegas','transport','samc_transport'])
def test_normalized_production_recovers_known_integral(method):
    def f(x):return np.exp(-((x[:,0]-.21)/.06)**2)+.4*np.exp(-((x[:,0]-.78)/.12)**2)
    exact=quad(lambda x:float(f(np.array([[x]]))[0]),0,1,epsabs=1e-12)[0]
    result=adaptive_integrate(f,1,method=method,pilot_power=8,production_power=10,replicates=8,seed=72,
        proxy=lambda x:(x[:,0]-.5)**2,samc_steps=256)
    assert abs(result['mean'][0]-exact)<max(6*result['standard_error'][0],3e-4)
    assert result['absolute_proposal_normalization'] and result['independent_production']


def test_genetic_search_respects_geometric_constraint():
    result=genetic_minimize(lambda x:(x[0]-.2)**2+(x[1]+.3)**2,[[-1,1],[-1,1]],
        feasible=lambda x:x.sum()<=0,seed=91,population=32,generations=35)
    assert result['x'].sum()<=0 and result['fun']<1e-3
    assert result['independent_validation_required'] and not result['global_optimum_claimed']


def engine_and_surface():
    atom=RigidFragment(np.zeros((1,3)),np.array([1.]))
    rotor=RigidFragment(np.array([[-.7,0,0],[.7,0,0]]),np.array([1.,1.]))
    potential=lambda x:np.zeros(len(x))
    engine=CanonicalVRC(atom,rotor,potential,potential_id='zero-test',rotationally_invariant=True)
    return engine,(PivotFacet((0,0,0),(0,0,0),4.),)


def test_adaptive_canonical_preserves_absolute_flux():
    engine,surface=engine_and_surface()
    reference=engine.estimate(surface,[298.,500.],seed=8,min_power=7,max_power=7,replicates=4)
    result=adaptive_canonical_flux(engine,surface,[298.,500.],seed=19,pilot_power=7,production_power=8,replicates=4)
    np.testing.assert_allclose(result['mean'],reference.rates_cm3_molecule_s,rtol=1e-11,atol=0)


def test_resolved_uniform_transport_keeps_original_measure():
    engine,surface=engine_and_surface()
    uniform=HistogramTransport.fit(np.array([[.2]*7,[.8]*7]),np.ones(2),uniform_fraction=1.)
    design=ResolvedTransportDesign([uniform])
    options=dict(reference='test',seed=91,power=7,replicates=4,shell_order=3)
    original=resolved_surface_flux(engine,surface,np.array([0.,100.,200.,500.]),np.array([0,5,10]),**options)
    adapted=resolved_surface_flux(engine,surface,np.array([0.,100.,200.,500.]),np.array([0,5,10]),sample_design=design,**options)
    # The all-uniform transport consumes an extra Sobol coordinate; compare
    # independent integration errors rather than assuming point identities.
    tolerance=8*(original.standard_error+adapted.standard_error)+1e-10*np.maximum(original.crp,1)
    assert np.all(abs(original.crp-adapted.crp)<tolerance)
