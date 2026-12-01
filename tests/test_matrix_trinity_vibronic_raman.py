"""Independent KHD limits and infinite-intermediate Gaussian RR qualification."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pytest
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity import HarmonicVibronicModel,harmonic_resonance_raman
from matrix_trinity.vibronic_raman import _td_plan,_td_correlation,_dipoles
from tests.test_matrix_trinity_vibronic_harmonic import two_mode_model,workflow_request


def oscillator(displacement=0.,gradient=0.):
    return HarmonicVibronicModel([1000.],[1000.],[[1.]],[displacement],20000.,[1.,0.,0.],[[gradient],[0.],[0.]])


def test_elastic_khd_exact_resonant_and_antiresonant_with_units():
    laser=np.array([19900.,20000.,20500.]);gamma=150.;m=oscillator()
    r=harmonic_resonance_raman(m,laser,include_rayleigh=True,maximum_final_quanta=1,maximum_intermediate_quanta=0,gamma_cm=gamma)
    expected=CM_PER_HARTREE*(1/(20000-laser-1j*gamma)+1/(20000+laser+1j*gamma))
    elastic=np.flatnonzero(r['raman_shifts_cm']==0)[0]
    np.testing.assert_allclose(r['polarizability_au'][:,elastic,0,0],expected,rtol=1e-13)
    np.testing.assert_allclose(r['polarizability_au'][:,r['raman_shifts_cm']!=0],0,atol=1e-20)
    # For a rank-one tensor the rotational averages are |alpha|^2/5 and /15.
    ratio=r['isotropic_90deg_perpendicular_m2_sr'][:,elastic]/r['isotropic_90deg_parallel_m2_sr'][:,elastic]
    np.testing.assert_allclose(ratio,1/3,rtol=1e-13)
    td=harmonic_resonance_raman(m,laser,method='TD',include_rayleigh=True,maximum_final_quanta=1,gamma_cm=gamma,time_step_fs=2.,time_points=1025)
    np.testing.assert_allclose(td['polarizability_au'],r['polarizability_au'],rtol=1e-10,atol=2e-10)


def test_gaussian_offdiagonal_kernel_matches_explicit_complex_fc_ht_sum():
    m=two_mode_model();ground=np.array([[0,0],[1,0],[0,1],[1,1],[2,0]])
    from matrix_trinity.vibronic_ti import _occupation_array
    excited=_occupation_array(2,24,2,10000,1)
    table,_=_dipoles(m,ground,excited,500000,1)
    pairs=np.array([[1,0],[3,0],[2,1],[4,2]])
    states=np.column_stack([ground[pairs[:,0]],ground[pairs[:,1]]]);plan=_td_plan(states,True,500000)
    for tau in (0.,.0004,.0017,-.0017):
        exact=np.einsum('fma,fmb,m->fab',table[pairs[:,0]].conj(),table[pairs[:,1]],np.exp(-1j*(excited@m.final_frequencies_cm)*tau))
        np.testing.assert_allclose(_td_correlation(m,tau,plan),exact,rtol=2e-10,atol=2e-11)


def test_ti_td_complex_tensor_convergence_and_no_intermediate_enumeration():
    m=oscillator(.7,.12);kw=dict(gamma_cm=180.,maximum_final_quanta=2,include_rayleigh=True,workers=1)
    reference=harmonic_resonance_raman(m,[19800.,20500.],maximum_intermediate_quanta=24,**kw)
    coarse=harmonic_resonance_raman(m,[19800.,20500.],method='TD',time_step_fs=.5,time_points=2049,**kw)
    fine=harmonic_resonance_raman(m,[19800.,20500.],method='TD',time_step_fs=.25,time_points=4097,**kw)
    e1=np.max(abs(coarse['polarizability_au']-reference['polarizability_au']))
    e2=np.max(abs(fine['polarizability_au']-reference['polarizability_au']))
    assert e2<.26*e1
    assert e2/np.max(abs(reference['polarizability_au']))<6e-5
    assert not fine['diagnostics']['intermediate_states_enumerated']
    assert fine['diagnostics']['lifetime_window_tail_factors'][0]<1e-12


def test_missing_intermediate_bound_phase_covariance_and_thermal_antistokes():
    m=oscillator(.9,.1);kw=dict(gamma_cm=150.,include_rayleigh=True,maximum_final_quanta=2)
    small=harmonic_resonance_raman(m,[20100.],maximum_intermediate_quanta=1,**kw)
    full=harmonic_resonance_raman(m,[20100.],maximum_intermediate_quanta=24,**kw)
    error=np.linalg.norm(small['polarizability_au']-full['polarizability_au'],axis=(-2,-1))
    assert np.all(error<=small['diagnostics']['omitted_polarizability_frobenius_bound_au'][None,:]+1e-10)
    phase=np.exp(.67j)
    changed=harmonic_resonance_raman(replace(m,transition_dipole_au=m.transition_dipole_au*phase,transition_gradient_dimensionless_au=m.transition_gradient_dimensionless_au*phase),[20100.],maximum_intermediate_quanta=24,**kw)
    np.testing.assert_allclose(full['polarizability_au'],changed['polarizability_au'],atol=2e-12,rtol=2e-13)
    thermal=harmonic_resonance_raman(m,[20100.],temperature_K=500.,maximum_initial_quanta=2,maximum_final_quanta=2)
    assert np.any(thermal['raman_shifts_cm']>0) and np.any(thermal['raman_shifts_cm']<0)
    assert thermal['diagnostics']['initial_population_retained']<1


def test_two_electronic_surfaces_add_amplitudes_and_parallel_invariance():
    from matrix_trinity import ESALCHarmonicState,harmonic_vibronic_from_esalc
    request=workflow_request();a=ESALCHarmonicState(**request['initial']);b=ESALCHarmonicState(**request['final'])
    m=harmonic_vibronic_from_esalc(a,b,electronic_gap_cm=21000.,transition_dipole_au=[1,.2j,.1])
    one=harmonic_resonance_raman(m,[20800.],maximum_intermediate_quanta=8,workers=1)
    two=harmonic_resonance_raman([m,m],[20800.],maximum_intermediate_quanta=8,workers=4)
    np.testing.assert_allclose(two['polarizability_au'],2*one['polarizability_au'],atol=1e-12)
    np.testing.assert_allclose(two['isotropic_90deg_total_m2_sr'],4*one['isotropic_90deg_total_m2_sr'],rtol=2e-13)
    td1=harmonic_resonance_raman(m,[20800.],method='TD',time_points=65,workers=1)
    td4=harmonic_resonance_raman(m,[20800.],method='TD',time_points=65,workers=4)
    np.testing.assert_allclose(td1['polarizability_au'],td4['polarizability_au'],atol=0,rtol=0)
    assert td4['diagnostics']['estimated_parallel_workspace_bytes']<=256*1024**2
    with pytest.raises(ValueError,match='shared'):harmonic_resonance_raman([oscillator(),oscillator()],[20000.])


def test_raman_guards_reject_bad_inputs_and_budget_overflow():
    for kwargs in (dict(gamma_cm=0),dict(maximum_intermediate_quanta=True),dict(memory_budget_bytes=10),dict(maximum_dipole_pairs=1)):
        with pytest.raises((ValueError,MemoryError)):harmonic_resonance_raman(oscillator(.7),[20000.],**kwargs)
    with pytest.raises(MemoryError):harmonic_resonance_raman(oscillator(.7),[20000.],method='TD',memory_budget_bytes=10000)
    with pytest.raises(ValueError,match='momentum'):harmonic_resonance_raman(replace(oscillator(),transition_momentum_dimensionless_au=[[1],[0],[0]]),[20000.])
    with pytest.raises(ValueError,match='positive'):harmonic_resonance_raman(oscillator(),[0.])


def test_native_raman_cli_serialization(tmp_path):
    from matrix_cli.cli import main
    request=workflow_request();initial=request.pop('initial')
    surface={key:request[key] for key in ('final','electronic_gap_cm','transition_dipole_au','transition_gradient_esalc_au')}
    config=dict(schema='matrix.sati.resonance_raman_request.v1',initial=initial,surfaces=[surface],laser_wavenumbers_cm=[20800.,21200.],raman=dict(method='TI',maximum_intermediate_quanta=8,workers=2))
    source=tmp_path/'request.json';source.write_text(json.dumps(config));output=tmp_path/'result.json'
    assert main(['sati','raman',str(source),'--out',str(output)],repo_root=Path(__file__).resolve().parents[1])==0
    result=json.loads(output.read_text())
    assert result['schema']=='matrix.sati.resonance_raman_result.v1'
    assert 'real' in result['polarizability_au'] and result['method']=='TI'


def test_exact_carrier_quadrature_for_cubic_polynomials_and_three_points():
    from matrix_trinity.vibronic_raman import _exponential_weights
    from scipy.integrate import quad
    for count in (3,9):
        h=.07;times=np.arange(count)*h;s=np.array([0j,-.3+.2j,-.7+20j])
        weights=_exponential_weights(s,h,count)
        for degree in range(3 if count==3 else 4):
            actual=weights@(times**degree)
            expected=np.array([quad(lambda t:(t**degree*np.exp(z*t)).real,0,times[-1],epsabs=1e-13)[0]+1j*quad(lambda t:(t**degree*np.exp(z*t)).imag,0,times[-1],epsabs=1e-13)[0] for z in s])
            np.testing.assert_allclose(actual,expected,atol=2e-13,rtol=2e-12)


def test_native_chart_covariance_and_excited_mode_signs():
    from matrix_trinity import ESALCHarmonicState,harmonic_vibronic_from_esalc
    request=workflow_request();initial=ESALCHarmonicState(**request['initial']);final=ESALCHarmonicState(**request['final'])
    dipole=np.asarray(request['transition_dipole_au']);gradient=np.asarray(request['transition_gradient_esalc_au'])
    m=harmonic_vibronic_from_esalc(initial,final,electronic_gap_cm=21000,transition_dipole_au=dipole,transition_gradient_esalc_au=gradient)
    c=np.array([[1.2,.25],[-.1,.8]]);inverse=np.linalg.inv(c)
    def change(state):return replace(state,force_constants_hartree=inverse.T@state.force_constants_hartree@inverse,metric_inverse_amu=c@state.metric_inverse_amu@c.T,reference_esalc=c@state.reference_esalc,coordinate_identity='changed')
    transformed=harmonic_vibronic_from_esalc(change(initial),change(final),electronic_gap_cm=21000,transition_dipole_au=dipole,transition_gradient_esalc_au=gradient@inverse)
    a=harmonic_resonance_raman(m,[20900.],maximum_intermediate_quanta=12)
    b=harmonic_resonance_raman(transformed,[20900.],maximum_intermediate_quanta=12)
    np.testing.assert_allclose(a['raman_shifts_cm'],b['raman_shifts_cm'],atol=2e-11)
    np.testing.assert_allclose(a['isotropic_90deg_total_m2_sr'],b['isotropic_90deg_total_m2_sr'],atol=0,rtol=3e-11)
    sign=np.diag([-1,1])
    changed=replace(m,mode_map=sign@m.mode_map,final_shift_dimensionless=sign@m.final_shift_dimensionless)
    d=harmonic_resonance_raman(changed,[20900.],maximum_intermediate_quanta=12)
    np.testing.assert_allclose(a['polarizability_au'],d['polarizability_au'],atol=2e-12,rtol=2e-12)


def test_finite_temperature_td_including_antistokes_matches_ti():
    m=oscillator(.4,.1);kw=dict(temperature_K=500.,maximum_initial_quanta=2,maximum_final_quanta=2,gamma_cm=300.,include_rayleigh=True,workers=1)
    a=harmonic_resonance_raman(m,[19800.,20500.],maximum_intermediate_quanta=24,**kw)
    b=harmonic_resonance_raman(m,[19800.,20500.],method='TD',time_step_fs=.25,time_points=2049,**kw)
    np.testing.assert_allclose(a['polarizability_au'],b['polarizability_au'],atol=2e-4,rtol=2e-5)
