import numpy as np
import pytest
from scipy.special import gamma,logsumexp
from matrix_kinetics.master_equation import StateMeasure,rates_from_crp
from matrix_kinetics.master_equation.inverse_laplace import arrhenius_flux
from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K


def states(width=1,size=4096):
    low=np.arange(size)*width;high=low+width
    # Exactly integrated rho(E)=E^2, independent analytic DOS reference.
    counts=(high**3-low**3)/3
    return StateMeasure('A',(low+high)/2,np.full(size,width),np.log(counts),'zero',('SAM',))


@pytest.mark.parametrize('exponent',[.5,1.,1.7,2.])
def test_ilt_positive_bin_integrals_reconstruct_canonical_rates(exponent):
    s=states();result=arrhenius_flux(s,A=2.3e6,exponent=exponent,activation_cm=300)
    np.testing.assert_allclose(rates_from_crp(s,result.crp),result.rates_s1,rtol=2e-14)
    for temperature in (100.,200.,300.):
        logs=s.thermal_log_weights(temperature);weights=np.exp(logs-logsumexp(logs))
        actual=weights@result.rates_s1
        expected=2.3e6*(temperature/300)**exponent*np.exp(-HC_OVER_KB_CM_K*300/temperature)
        assert actual==pytest.approx(expected,rel=2e-3)
    assert np.all(result.rates_s1>=0)
    assert np.all(result.rates_s1[s.energy_cm<300]==0)


def test_ilt_zero_exponent_shift_and_threshold_outside_domain():
    s=states(size=32)
    result=arrhenius_flux(s,A=3,exponent=0,activation_cm=4)
    density=np.exp(s.log_counts)
    np.testing.assert_allclose(result.rates_s1[4:],3*density[:-4]/density[4:])
    for exponent in (0.,.5):
        result=arrhenius_flux(s,A=3,exponent=exponent,activation_cm=1000)
        assert np.all(result.rates_s1==0)


def test_ilt_fractional_positive_convolution_matches_direct_bin_sum_with_holes():
    whole=states(size=90);keep=np.r_[0:20,35:90]
    s=StateMeasure('A',whole.energy_cm[keep],whole.width_cm[keep],whole.log_counts[keep],whole.reference,whole.sectors)
    result=arrhenius_flux(s,A=3,exponent=.3,activation_cm=10.2)
    difference=s.energy_cm[:,None]-s.energy_cm[None,:]-10.2
    integral=(np.maximum(difference+.5,0)**.3-np.maximum(difference-.5,0)**.3)/gamma(1.3)
    expected=3*(HC_OVER_KB_CM_K/300)**.3*(integral@np.exp(s.log_counts))/np.exp(s.log_counts)
    np.testing.assert_allclose(result.rates_s1,expected,atol=1e-13,rtol=1e-12)


def test_ilt_rejects_unjustified_negative_power_and_nonuniform_bins():
    s=states(size=20)
    with pytest.raises(ValueError,match='negative effective exponent'):
        arrhenius_flux(s,A=3,exponent=-.5,activation_cm=2)
    widths=s.width_cm.copy();widths[0]=.5
    s=StateMeasure('A',s.energy_cm,widths,s.log_counts,s.reference,s.sectors)
    with pytest.raises(ValueError,match='uniform'):
        arrhenius_flux(s,A=3,exponent=.5,activation_cm=2)


def test_ilt_repairs_underflowing_normalized_dos_without_losing_finite_rates():
    from scipy.special import gammaln,logsumexp
    logs=np.array([-1000.,-900.,0.,100.])
    s=StateMeasure('A',[.5,1.5,2.5,3.5],[1]*4,logs,'zero',('SAM',))
    result=arrhenius_flux(s,A=1,exponent=.5,activation_cm=0)
    assert result.crp is None and np.all(np.isfinite(result.log_crp))
    for j in range(4):
        difference=j-np.arange(j+1)
        kernel=(difference+.5)**.5-np.maximum(difference-.5,0)**.5
        log_flux=logsumexp(logs[:j+1]+np.log(kernel)-gammaln(1.5))+.5*np.log(HC_OVER_KB_CM_K/300)
        assert result.rates_s1[j]==pytest.approx(np.exp(log_flux-logs[j]),rel=2e-12)
    zero=arrhenius_flux(s,A=3,exponent=0,activation_cm=0)
    np.testing.assert_allclose(zero.rates_s1,3,rtol=2e-13)


@pytest.mark.parametrize('exponent',[-1.5,-.5,0,.5])
def test_analytic_dos_ilt_supports_negative_arrhenius_powers(exponent):
    from matrix_kinetics.master_equation.inverse_laplace import power_law_arrhenius_flux
    s=states(width=.5,size=12000)
    result=power_law_arrhenius_flux(s,density_power=2,density_origin_cm=0,
                                   A=2.3e6,exponent=exponent,activation_cm=300)
    for temperature in (100.,200.,300.):
        weights=np.exp(s.thermal_log_weights(temperature)-logsumexp(s.thermal_log_weights(temperature)))
        expected=2.3e6*(temperature/300)**exponent*np.exp(-HC_OVER_KB_CM_K*300/temperature)
        assert weights@result.rates_s1==pytest.approx(expected,rel=1e-5)
    assert np.all(result.rates_s1>=0)
    with pytest.raises(ValueError,match='do not match'):
        power_law_arrhenius_flux(s,density_power=3,density_origin_cm=0,A=1,exponent=-.5,activation_cm=3)
