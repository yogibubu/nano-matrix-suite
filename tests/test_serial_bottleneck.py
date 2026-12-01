"""Two-TS elimination compared with a separately solved virtual-well balance."""
import numpy as np
import pytest
from matrix_kinetics.master_equation.molecular_inputs import ResolvedMicrocanonicalFlux
from matrix_kinetics.master_equation.serial_bottleneck import effective_two_transition_flux


def flux(values,reference='reactant-ground'):
    return ResolvedMicrocanonicalFlux([0.,100.,200.,0.,100.,200.],[0.,0.,0.,1.,1.,1.],
        values,reference,('SAM','LAM','rotation'),{'test_source':True})


def test_matches_eliminated_virtual_well_stationary_population():
    a=np.array([0.,2.,10.,0.,4.,8.]);b=np.array([1.,0.,3.,0.,6.,1.])
    result=effective_two_transition_flux(flux(a),flux(b),source='independent virtual-well balance')
    # Unit incoming reactant density, arbitrary positive per-state well DOS.
    rho=np.arange(1.,7.);loss=(a+b)/rho
    population=np.divide(a,loss,out=np.zeros(6),where=loss>0)
    independently_predicted_product=population*b/rho
    np.testing.assert_allclose(result.crp,independently_predicted_product,rtol=1e-14)
    assert np.all(result.crp<=np.minimum(a,b))


def test_symmetry_conversion_once_and_no_extra_M_or_path_factor():
    a=flux(np.full(6,12.));b=flux(np.full(6,3.))
    result=effective_two_transition_flux(a,b,outer_statistical_scale=.5,source='outer symmetry divisor two')
    np.testing.assert_allclose(result.crp,2.)
    np.testing.assert_array_equal(result.j,a.j)
    assert result.provenance['reference_rate_fitted'] is False


def test_limits_and_extreme_dynamic_range():
    a=flux([0.,1.,1e300,1e-300,1e300,1.]);b=flux([0.,1e300,1.,1e-300,1e300,1.])
    result=effective_two_transition_flux(a,b,source='limits')
    np.testing.assert_allclose(result.crp,[0.,1.,1.,5e-301,5e299,.5],rtol=1e-14,atol=0.)


@pytest.mark.parametrize('case',['reference','grid','scale','source'])
def test_rejects_unmatched_or_undefined_statistical_convention(case):
    a=flux(np.ones(6));b=flux(np.ones(6));kw={'source':'physical source'}
    if case=='reference':b=flux(np.ones(6),'other-zero')
    if case=='grid':b=ResolvedMicrocanonicalFlux(a.energy_cm+1,a.j,a.crp,a.reference,a.included_sectors,{})
    if case=='scale':kw['outer_statistical_scale']=0.
    if case=='source':kw['source']=''
    with pytest.raises(ValueError):effective_two_transition_flux(a,b,**kw)


def test_resolved_variational_counts_match_explicit_open_channel_sums():
    from matrix_kinetics.master_equation.serial_bottleneck import resolved_microvariational_flux
    energy=np.arange(6.);j=np.array([0.,1.]);r=[2.,3.,4.]
    thresholds=np.array([[[0.,2.,5.],[1.,1.,4.],[0.,3.,4.]],[[2.,3.,5.],[1.,4.,4.],[0.,4.,5.]]])
    weights=np.array([[1.,2.,3.],[3.,6.,9.]])
    expected=np.array([[min(sum(w for t,w in zip(surface,weight) if e>=t) for surface in block)
        for e in energy] for block,weight in zip(thresholds,weights)])
    result=resolved_microvariational_flux(energy,j,r,thresholds,weights,
        reference='physical-zero',included_sectors=('SAM','LAM','rotation'),source='supplied radial surfaces')
    np.testing.assert_allclose(result.crp.reshape(2,-1),expected)
    np.testing.assert_allclose(result.crp.reshape(2,-1)[:,-1],[6.,18.])
    assert not result.provenance['physical_channel_weights_normalized']


def test_state_multiplicity_is_not_converted_into_an_average_probability():
    from matrix_kinetics.master_equation.serial_bottleneck import resolved_microvariational_flux
    args=([0.,1.,2.],[0.],[2.,3.],np.zeros((1,2,2)))
    a=resolved_microvariational_flux(*args,[[1.,2.]],reference='zero',included_sectors=('SAM',),source='two states')
    b=resolved_microvariational_flux(*args,[[2.,4.]],reference='zero',included_sectors=('SAM',),source='doubled weights')
    np.testing.assert_array_equal(a.crp,[3.,3.,3.]);np.testing.assert_array_equal(b.crp,2*a.crp)
