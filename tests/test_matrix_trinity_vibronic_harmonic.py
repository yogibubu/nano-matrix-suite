"""Independent TI/analytic-TD checks for native ESALC/GF harmonic vibronics."""
from dataclasses import replace
from math import factorial
import numpy as np
import pytest
from matrix_trinity import (ESALCHarmonicState,HarmonicVibronicModel,harmonic_vibronic_from_esalc,
    harmonic_vibronic_ti,harmonic_vibronic_correlation,harmonic_vibronic_td,harmonic_strength_sum_rule)
from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS


def two_mode_model():
    angle=.37;j=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    return HarmonicVibronicModel([500.,850.],[630.,910.],j,[.7,-.45],21000.,[.8,.2j,.1],
        [[.12,.03j],[.04j,-.09],[.02,.06]])


def test_displaced_oscillator_poisson_progression_and_sum_rule():
    d=1.3;model=HarmonicVibronicModel([1000.],[1000.],[[1.]],[d],20000.,[1.,0.,0.],np.zeros((3,1)))
    result=harmonic_vibronic_ti(model,maximum_final_quanta=15,maximum_class=1)
    for line in result['lines']:
        n=line['final_quanta'][0];s=d*d/2
        assert line['weighted_strength_au2']==pytest.approx(np.exp(-s)*s**n/factorial(n),rel=1e-10)
    assert result['diagnostics']['captured_fraction']>1-1e-12
    t=np.linspace(0,300,117);tau=PHASE_PER_CM_FS*t
    correlation=harmonic_vibronic_correlation(model,t)['correlation']
    expected=np.exp(-1j*20000*tau)*np.exp((d*d/2)*(np.exp(-1j*1000*tau)-1))
    np.testing.assert_allclose(correlation,expected,rtol=2e-12,atol=2e-12)


def test_herzberg_teller_forbidden_band_and_thermal_hot_bands():
    model=HarmonicVibronicModel([700.],[700.],[[1.]],[0.],18000.,[0.,0.,0.],[[1.],[0.],[0.]])
    result=harmonic_vibronic_ti(model,operator='HT',maximum_final_quanta=3)
    assert len(result['lines'])==1 and result['lines'][0]['final_quanta']==[1]
    assert result['lines'][0]['strength_au2']==pytest.approx(.5)
    t=np.linspace(0,200,53);tau=PHASE_PER_CM_FS*t;temp=450.
    q=np.exp(-1.4387768775039338*700/temp)
    expected=np.exp(-1j*18000*tau)*(.5/(1-q))*(np.exp(-1j*700*tau)+q*np.exp(1j*700*tau))
    actual=harmonic_vibronic_correlation(model,t,temperature_K=temp,operator='HT')['correlation']
    np.testing.assert_allclose(actual,expected,atol=2e-12)


@pytest.mark.parametrize('kind',['absorption','emission'])
@pytest.mark.parametrize('temperature',[0.,300.])
def test_mixed_modes_ti_vs_independent_thermal_td_with_complex_ht(kind,temperature):
    model=two_mode_model()
    result=harmonic_vibronic_ti(model,temperature_K=temperature,kind=kind,
        maximum_initial_quanta=9,maximum_final_quanta=16,maximum_class=2,maximum_transitions=20000)
    t=np.linspace(0,200,51);lines=result['lines']
    spectral=sum(line['weighted_strength_au2']*np.exp(-1j*line['wavenumber_cm']*PHASE_PER_CM_FS*t) for line in lines)
    td=harmonic_vibronic_correlation(model,t,temperature_K=temperature,kind=kind)
    np.testing.assert_allclose(td['correlation'],spectral,atol=3e-7,rtol=3e-7)
    assert td['diagnostics']['zero_time_error']<1e-12
    assert result['diagnostics']['captured_fraction']>.99999
    assert not td['diagnostics']['finite_state_sum_used']


def test_esalc_producer_retains_both_gf_metrics_and_chart_invariance():
    f=np.array([[.12,.018],[.018,.22]]);g=np.array([[.8,.04],[.04,.6]])
    left=ESALCHarmonicState(f,g,np.zeros(2),'frozen-smith-esalc')
    right=ESALCHarmonicState(f*1.12,g*np.array([[1.1,1.],[1.,.9]]),np.array([.12,-.08]),'frozen-smith-esalc')
    dipole=np.array([1.,.2,.1]);gradient=np.array([[.3,.1],[.02,-.1],[.05,.02]])
    model=harmonic_vibronic_from_esalc(left,right,electronic_gap_cm=20000.,transition_dipole_au=dipole,transition_gradient_esalc_au=gradient)
    assert model.provenance['coordinate_map_orthogonality_error']>1e-3
    # Arbitrary invertible change of the common internal coordinates.
    c=np.array([[1.2,.25],[-.1,.8]]);cinv=np.linalg.inv(c)
    def transform(state):
        return ESALCHarmonicState(cinv.T@state.force_constants_hartree@cinv,c@state.metric_inverse_amu@c.T,
            c@state.reference_esalc,'changed-chart')
    changed=harmonic_vibronic_from_esalc(transform(left),transform(right),electronic_gap_cm=20000.,
        transition_dipole_au=dipole,transition_gradient_esalc_au=gradient@cinv)
    t=np.linspace(0,100,31)
    a=harmonic_vibronic_correlation(model,t,temperature_K=280.)['correlation']
    b=harmonic_vibronic_correlation(changed,t,temperature_K=280.)['correlation']
    np.testing.assert_allclose(a,b,atol=5e-12,rtol=5e-12)
    with pytest.raises(ValueError,match='same frozen ESALC'):harmonic_vibronic_from_esalc(left,replace(right,coordinate_identity='other'),electronic_gap_cm=20000.,transition_dipole_au=dipole)


def test_td_fourier_area_and_budget_failure_are_explicit():
    model=two_mode_model();result=harmonic_vibronic_td(model,time_step_fs=.5,time_points=2049,gaussian_sigma_cm=80.)
    rule=harmonic_strength_sum_rule(model)['total']
    assert result['diagnostics']['integrated_strength_au2']==pytest.approx(rule,rel=1e-10)
    assert result['diagnostics']['time_window_converged']
    assert result['diagnostics']['negative_density_area_au2']<1e-10
    with pytest.raises(MemoryError):harmonic_vibronic_correlation(model,[0.,1.],memory_budget_bytes=10)
    limited=harmonic_vibronic_ti(model,maximum_final_quanta=0,maximum_transitions=1)
    assert not limited['diagnostics']['converged']
    assert limited['diagnostics']['captured_fraction']<1


def workflow_request():
    f=np.array([[.12,.012],[.012,.19]])
    return dict(schema='matrix.trinity.esalc_vibronic_request.v1',
        initial=dict(force_constants_hartree=f.tolist(),metric_inverse_amu=[[.7,.02],[.02,.9]],
            reference_esalc=[0.,0.],coordinate_identity='native-frozen-esalc',label='S0'),
        final=dict(force_constants_hartree=(f*np.array([[1.15,.8],[.8,.9]])).tolist(),
            metric_inverse_amu=[[.72,.018],[.018,.87]],reference_esalc=[.15,-.07],
            coordinate_identity='native-frozen-esalc',label='S1'),
        electronic_gap_cm=21000.,transition_dipole_au=[1.,.1,.2],
        transition_gradient_esalc_au=[[.2,.03],[.04,-.1],[.01,.05]],temperature_K=300.,
        ti=dict(maximum_initial_quanta=3,maximum_final_quanta=10,maximum_class=2),
        td=dict(time_step_fs=.5,time_points=1025,gaussian_sigma_cm=100.))


def test_native_workflow_and_both_cli_frontends(tmp_path):
    import json
    from pathlib import Path
    from matrix_cli.cli import main
    request=workflow_request();source=tmp_path/'request.json';source.write_text(json.dumps(request))
    root=Path(__file__).resolve().parents[1]
    for owner in ('trinity','lock','sati'):
        target=tmp_path/(owner+'.json')
        assert main([owner,'vibronic',str(source),'--out',str(target)],repo_root=root)==0
        result=json.loads(target.read_text())
        assert result['model']['provenance']['coordinate_owner']=='SMITH/ESALC'
        assert result['comparison']['error_within_strength_bound']
        assert result['time_independent']['diagnostics']['captured_fraction']>.99999
        assert result['time_dependent']['diagnostics']['zero_time_error']<1e-12
    assert json.loads((tmp_path/'trinity.json').read_text())==json.loads((tmp_path/'lock.json').read_text())


def test_vertical_quadratic_relaxation_and_transition_property_transport():
    from matrix_gf.harmonic import CM_PER_HARTREE
    left=ESALCHarmonicState([[.1]],[[1.]],[0.],'common',gradient_hartree=[.01])
    right=ESALCHarmonicState([[.2]],[[1.]],[.2],'common',gradient_hartree=[-.02])
    model=harmonic_vibronic_from_esalc(left,right,electronic_gap_cm=20000.,
        transition_dipole_au=[1.,0.,0.],transition_gradient_esalc_au=[[.2],[0.],[0.]])
    assert model.electronic_gap_cm==pytest.approx(20000.+(-.001+.0005)*CM_PER_HARTREE)
    assert model.transition_dipole_au[0]==pytest.approx(.98)


def test_ht_interference_retained_and_mode_sign_covariance():
    model=two_mode_model();s=np.diag([-1.,1.]);t=np.linspace(0,70,17)
    changed=HarmonicVibronicModel(model.initial_frequencies_cm,model.final_frequencies_cm,
        model.mode_map@s,model.final_shift_dimensionless,model.electronic_gap_cm,
        model.transition_dipole_au,model.transition_gradient_dimensionless_au@s)
    a=harmonic_vibronic_correlation(model,t);b=harmonic_vibronic_correlation(changed,t)
    np.testing.assert_allclose(a['correlation'],b['correlation'],atol=2e-12)
    assert np.max(abs(a['components']['interference']))>1e-4
    assert abs(a['components']['interference'][0])<1e-12


def test_trinity_native_field_adapter_and_twenty_mode_td_without_level_enumeration():
    from matrix_trinity import SonicVPT2Input
    n=20;frequencies=np.linspace(500.,1800.,n)
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    f=np.diag((frequencies/HESSIAN_EIGENVALUE_TO_CM)**2)
    field=SonicVPT2Input(f,np.zeros((n,n,n)),np.zeros((n,n,n,n)),np.eye(n),
        np.zeros((n,n,n)),np.zeros((n,n,n,n)),0.)
    initial=ESALCHarmonicState.from_trinity(field,reference_esalc=np.zeros(n),coordinate_identity='native-field')
    final=ESALCHarmonicState.from_trinity(field,reference_esalc=np.full(n,.01),coordinate_identity='native-field')
    model=harmonic_vibronic_from_esalc(initial,final,electronic_gap_cm=22000.,transition_dipole_au=[1.,0.,0.])
    result=harmonic_vibronic_correlation(model,np.linspace(0,100,33),temperature_K=300.)
    assert result['diagnostics']['zero_time_error']<1e-11
    assert not result['diagnostics']['finite_state_sum_used']
    assert result['diagnostics']['estimated_chunk_workspace_bytes']<4*1024**2


def test_thermal_precision_and_integer_budget_guards():
    model=two_mode_model()
    with pytest.raises(FloatingPointError,match='partition function'):harmonic_strength_sum_rule(model,1e300)
    with pytest.raises(ValueError,match='integer'):harmonic_vibronic_ti(model,maximum_initial_quanta=True)
