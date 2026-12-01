import numpy as np
import pytest
from scipy.constants import Boltzmann, h
from scipy.integrate import trapezoid
from matrix_kinetics.vrc_tst import RigidFragment, PivotFacet, CanonicalVRC
from matrix_kinetics.vrc_resolved import (positive_power_sum, resolved_surface_flux,
    rigid_partition_per_cm3, CM_J)


def test_threshold_moments_against_explicit_fractional_and_integer_sums():
    rng=np.random.default_rng(49);t=rng.normal(0,30,71);w=rng.random(71);e=np.linspace(-90,200,100)
    for exponent in (0.,.5,1.,2.,2.5,3.):
        reference=np.sum(np.where(e[:,None]>t,(np.maximum(e[:,None]-t,0))**exponent*w,0),axis=1)
        np.testing.assert_allclose(positive_power_sum(e,t,w,exponent),reference,atol=1e-6,rtol=1e-9)


@pytest.mark.parametrize('exponent', [1, 2])
def test_analytic_shell_matches_quadrature_split_at_opening(exponent):
    from matrix_kinetics.vrc_resolved import _polynomial_shell_sum

    energies = np.array([-20., -4., -3.95, 0., 10., 99., 1000., 10000.])
    potential = np.array([-4., 0., 13., 93., 100.])
    centrifugal = np.array([.3, .001, 12., .7, 0.])
    weights = np.array([.7, 5., .4, 11., 3.])
    nodes, gauss_weights = np.polynomial.legendre.leggauss(5)
    for j in (0, 3, 210):
        excess = energies[:, None] - potential
        upper = np.clip(np.sqrt(np.maximum(excess, 0.) /
                                np.where(centrifugal > 0., centrifugal, np.inf)), j, j+1.)
        upper[:, centrifugal == 0.] = j+1.
        half = (upper - j) / 2
        t = j + half[..., None] * (1 + nodes)
        kernel = t*t * np.maximum(excess[..., None] - centrifugal[None, :, None]*t*t, 0.)**exponent
        expected = (half * (kernel @ gauss_weights)) @ weights
        actual = _polynomial_shell_sum(energies, potential, centrifugal, weights, j, exponent)
        np.testing.assert_allclose(actual, expected, rtol=5e-12, atol=1e-10)


def test_resolved_pilot_refines_pairs_using_only_new_samples():
    from matrix_kinetics.vrc_resolved import ResolvedSurfaceFlux, _paired_pilot

    samples = {
        (0, 0): [[1., 1.], [3., 1.]],
        (1, 0): [[3., 8.], [1.2, 8.]],
        (2, 0): [[8., 12.], [8., 12.]],
        (0, 4): [[3., 1.], [3., 1.]],
        (1, 4): [[.8, 8.], [.8, 8.]],
    }
    calls = []
    def evaluate(index, *, sample_power, sample_start=0, cell_mask=None):
        calls.append((index, sample_power, sample_start))
        rows = np.asarray(samples[index, sample_start])[:, None, :]
        if cell_mask is not None:
            np.testing.assert_array_equal(cell_mask, [[True, False]])
            rows[:, ~cell_mask] = 0.
        return ResolvedSurfaceFlux(np.array([1., 2.]), np.array([0.]), rows.mean(0),
                                   rows.std(0), 'test', {'energy_evaluations': 4}, rows)

    selected, _, work = _paired_pilot(evaluate, lambda f, values: list(map(f, values)),
                                      3, 2, 3, .005)
    np.testing.assert_array_equal(selected, [[1, 0]])
    assert calls == [(0, 2, 0), (1, 2, 0), (2, 2, 0), (0, 3, 4), (1, 3, 4)]
    assert [step['cells'] for step in work] == [6, 2]


def test_analytic_separated_shell_matches_split_polar_quadrature():
    from scipy.integrate import quad
    from matrix_kinetics.vrc_resolved import _polar_shell_sum

    coefficient = np.array([.002, .22, 2., 25.])
    weights = np.array([1., .2, 7., 1.])
    energies = np.array([-10., 0., .01, .05, 3., 90., 1200.])
    for j in (0, 3, 100):
        expected = []
        for e in energies:
            value = 0.
            if e > 0.:
                for c, weight in zip(coefficient, weights):
                    stop = np.clip(np.sqrt(e / c), j, j+1)
                    def polar(t):
                        b = c*t*t
                        return t*t*(e*e-2*e*b/3+b*b/5)
                    lower = quad(polar, j, stop)[0]
                    upper = quad(lambda t: 8*e**2.5*t/(15*np.sqrt(c)), stop, j+1)[0]
                    value += weight*(lower+upper)
            expected.append(value)
        np.testing.assert_allclose(_polar_shell_sum(energies, coefficient, weights, j),
                                   expected, rtol=5e-13, atol=1e-13)


def test_resolved_sobol_suffix_reuses_prefix_and_masks_only_requested_cells():
    a = RigidFragment(np.array([[0,0,0],[1,0,0],[0,1,0]]), np.array([12.,1.,16.]))
    b = RigidFragment(np.array([[0,0,0],[0,0,1]]), np.array([16.,1.]))
    engine = CanonicalVRC(a, b, lambda x: np.zeros(len(x)), potential_id='sobol-suffix',
                          rotationally_invariant=True)
    facet = PivotFacet((.3,0.,0.), (0.,0.,.2), 4.)
    mask = np.array([[True,False,False], [False,True,True]])
    def run(power, **options):
        return resolved_surface_flux(engine, [facet], [50.,100.,200.], [0.,5.],
                                     power=power, seed=17, replicates=2, reference='free',
                                     shell_integration='analytic', **options)
    full, prefix, suffix = run(5), run(4), run(5, sample_start=16, cell_mask=mask)
    np.testing.assert_allclose(full.replicate_crp[:, mask],
        (prefix.replicate_crp[:, mask]+suffix.replicate_crp[:, mask])/2, rtol=1e-13)
    assert np.all(suffix.replicate_crp[:, ~mask] == 0.)
    assert (prefix.provenance['energy_evaluations'] + suffix.provenance['energy_evaluations']
            == full.provenance['energy_evaluations'])


def test_total_J_integration_recovers_independent_hard_sphere_canonical_flux():
    a=RigidFragment(np.array([[0,0,0],[1,0,0],[0,1,0]]),np.array([12.,1.,16.]))
    b=RigidFragment(np.array([[0,0,0],[0,0,1]]),np.array([16.,1.]))
    engine=CanonicalVRC(a,b,lambda x:np.zeros(len(x)),potential_id='free',rotationally_invariant=True)
    facet=PivotFacet((0.,0.,0.),(0.,0.,0.),4.)
    energy=np.arange(0,10001,20.)
    resolved=resolved_surface_flux(engine,[facet],energy,np.arange(151),reference='free',
        power=9,replicates=4,seed=444,shell_order=3)
    canonical=engine.estimate([facet],[200.,300.],min_power=5,max_power=5,replicates=2).rates_cm3_molecule_s
    q=rigid_partition_per_cm3(a,b,[200.,300.])
    calculated=[trapezoid(resolved.crp.sum(axis=0)*np.exp(-energy*CM_J/(Boltzmann*t)),energy*CM_J)/(h*qt)
        for t,qt in zip([200.,300.],q)]
    np.testing.assert_allclose(calculated,canonical,rtol=.015)
    assert resolved.as_microcanonical_flux().provenance['angular_definition'].startswith('total J')


def test_resolved_surface_energy_origin_covariance():
    a=RigidFragment(np.array([[0,0,0],[1,0,0],[0,1,0]]),np.array([12.,1.,16.]))
    b=RigidFragment(np.array([[0,0,0],[0,0,1]]),np.array([16.,1.]))
    from matrix_kinetics.vrc_tst import HARTREE_J
    offset=137.
    def run(shift):
        engine=CanonicalVRC(a,b,lambda x:np.full(len(x),shift*CM_J/HARTREE_J),
            potential_id=str(shift),rotationally_invariant=True)
        return resolved_surface_flux(engine,[PivotFacet((0,0,0),(0,0,0),4.)],
            np.arange(0.,2001.,100.)+shift,[0.,1.,5.],reference='explicit shifted origin',
            seed=17,power=5,replicates=2).crp
    np.testing.assert_allclose(run(0.),run(offset),atol=1e-11,rtol=1e-11)


def test_exact_separated_limit_matches_large_radius_without_potential_calls():
    a=RigidFragment(np.array([[0,0,0],[1,0,0],[0,1,0]]),np.array([12.,1.,16.]))
    b=RigidFragment(np.array([[0,0,0],[0,0,1]]),np.array([16.,1.]))
    engine=CanonicalVRC(a,b,lambda x:np.zeros(len(x)),potential_id='free',rotationally_invariant=True)
    kw=dict(reference='same separation zero',seed=14,power=6,replicates=2)
    e=np.array([100.,500.,1000.]);j=[0.,3.,10.]
    finite=resolved_surface_flux(engine,[PivotFacet((0,0,0),(0,0,0),1000.)],e,j,**kw)
    engine.energy=lambda x:(_ for _ in ()).throw(AssertionError('asymptotic limit must not evaluate a PES'))
    limit=resolved_surface_flux(engine,[PivotFacet((0,0,0),(0,0,0),10.)],e,j,separated_asymptote=True,**kw)
    np.testing.assert_allclose(limit.crp,finite.crp,rtol=2e-5)


def test_thermal_uncertainty_retains_correlations_between_state_cells():
    from matrix_kinetics.vrc_resolved import ResolvedSurfaceFlux,thermal_resolved_statistics
    a=RigidFragment(np.array([[0.,0.,0.]]),np.array([12.]))
    b=RigidFragment(np.array([[0.,0.,0.]]),np.array([16.]))
    e=np.array([100.,200.,300.]);rep=np.array([[[1.,2.,3.]],[[3.,2.,1.]],[[2.,2.,2.]]])
    result=ResolvedSurfaceFlux(e,np.array([0.]),rep.mean(axis=0),rep.std(axis=0)/np.sqrt(3),'same',{},rep)
    statistics=thermal_resolved_statistics(result,a,b,[300.])
    from matrix_kinetics.vrc_resolved import thermal_resolved_rate
    np.testing.assert_allclose(statistics['mean'],thermal_resolved_rate(result,a,b,[300.]),rtol=1e-14)
    assert statistics['standard_error'][0]>0
    assert len(statistics['replicate_rates'])==3


def test_parallel_surface_sampling_matches_serial_production():
    from matrix_kinetics.vrc_resolved import variational_resolved_flux
    a=RigidFragment(np.array([[0,0,0],[1,0,0],[0,1,0]]),np.array([12.,1.,16.]))
    b=RigidFragment(np.array([[0,0,0],[0,0,1]]),np.array([16.,1.]))
    def run(workers):
        engine=CanonicalVRC(a,b,lambda x:np.zeros(len(x)),potential_id='free',rotationally_invariant=True,
            workers=workers,evaluator_thread_safe=True)
        return variational_resolved_flux(engine,[[PivotFacet((0,0,0),(0,0,0),r)]for r in [3.,5.]],
            [100.,500.,1000.],[0.,4.],reference='same',seed=49,power=5,replicates=2,
            include_separated_asymptote=True)
    serial,parallel=run(1),run(2)
    np.testing.assert_array_equal(serial.crp,parallel.crp)
    np.testing.assert_array_equal(serial.replicate_crp,parallel.replicate_crp)


@pytest.mark.parametrize('sampling',['locked-inertia','balanced-inertia'])
def test_locked_inertia_importance_sampling_preserves_absolute_flux(sampling):
    a=RigidFragment(np.array([[0,0,0],[1,0,0],[0,1,0]]),np.array([12.,1.,16.]))
    b=RigidFragment(np.array([[0,0,0],[0,0,1]]),np.array([16.,1.]))
    engine=CanonicalVRC(a,b,lambda x:np.zeros(len(x)),potential_id='free-importance',rotationally_invariant=True)
    facet=PivotFacet((0.,0.,0.),(0.,0.,0.),4.)
    energy=np.arange(0.,10001.,20.)
    result=resolved_surface_flux(engine,[facet],energy,np.arange(151),reference='free',
        power=10,replicates=4,seed=444,shell_order=3,angular_sampling=sampling)
    from matrix_kinetics.vrc_resolved import thermal_resolved_statistics
    rates=thermal_resolved_statistics(result,a,b,[200.,300.])['mean']
    canonical=engine.estimate([facet],[200.,300.],min_power=5,max_power=5,replicates=2).rates_cm3_molecule_s
    np.testing.assert_allclose(rates,canonical,rtol=.005)
    assert result.provenance['angular_vector_sampling']==sampling


def test_balanced_separated_limit_has_exact_large_J_orbital_weight():
    a=RigidFragment(np.array([[0,0,0],[1,0,0],[0,1,0]]),np.array([14.,1.,1.]))
    b=RigidFragment(np.array([[0,0,0],[0,0,1.4]]),np.array([79.,1.]))
    engine=CanonicalVRC(a,b,lambda x:np.zeros(len(x)),potential_id='separated-weights',rotationally_invariant=True)
    result=resolved_surface_flux(engine,[PivotFacet((0,0,0),(0,0,0),10.)],
        np.array([100.,200.]),np.array([100.,150.]),reference='free',power=5,replicates=2,
        angular_sampling='balanced-inertia',separated_asymptote=True)
    # Above the fragment-rotation angular scale, a separated orbital shell
    # carries 2J+1 states, and the five rigid-rotor DOF give E^(5/2).
    np.testing.assert_allclose(result.crp[0]/201.,result.crp[1]/301.,rtol=1e-13)
    np.testing.assert_allclose(result.crp[:,1]/result.crp[:,0],2**2.5,rtol=1e-13)
    assert np.max(result.standard_error/result.crp)<1e-13


def test_contact_counts_sum_and_completed_surface_checkpoints_resume(tmp_path,monkeypatch):
    import matrix_kinetics.vrc_resolved as owner
    a=RigidFragment(np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),np.array([12.,1.,16.]))
    b=RigidFragment(np.array([[0.,0.,0.],[0.,0.,1.]]),np.array([16.,1.]))
    engine=CanonicalVRC(a,b,lambda x:np.zeros(len(x)),potential_id='checkpoint-contact-test',rotationally_invariant=True)
    surfaces=[[PivotFacet((-.2,0.,0.),(0.,0.,0.),r),PivotFacet((.2,0.,0.),(0.,0.,0.),r)]for r in (3.,4.)]
    settings=dict(reference='same',seed=19,power=4,replicates=2,shell_order=3,
        include_separated_asymptote=True,angular_sampling='balanced-inertia',
        checkpoint_directory=tmp_path,retain_contact_contributions=True)
    result=owner.variational_resolved_flux(engine,surfaces,[100.,300.,500.],[0.,2.],**settings)
    np.testing.assert_allclose(result.replicate_contact_crp.sum(axis=1),result.replicate_crp,rtol=1e-13)
    assert np.all(result.replicate_contact_crp>=0.)
    def unexpected(*args,**kwargs):raise AssertionError('completed surface recalculated')
    monkeypatch.setattr(owner,'resolved_surface_flux',unexpected)
    replay=owner.variational_resolved_flux(engine,surfaces,[100.,300.,500.],[0.,2.],**settings)
    np.testing.assert_array_equal(replay.replicate_crp,result.replicate_crp)
    np.testing.assert_array_equal(replay.replicate_contact_crp,result.replicate_contact_crp)
    engine.potential_id='different-physics'
    with pytest.raises(AssertionError,match='recalculated'):
        owner.variational_resolved_flux(engine,surfaces,[100.,300.,500.],[0.,2.],**settings)
