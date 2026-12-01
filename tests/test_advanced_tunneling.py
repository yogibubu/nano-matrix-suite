"""Scientific contracts for ESALC-I SCT and Miller/HDC occupation sampling."""
from itertools import permutations
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from matrix_gf.tunneling_path import internal_path_geometry,internal_connection
from matrix_kinetics.advanced_tunneling import (
    SCTPath,build_sct_path,kinetic_scale_cm,sct_transmission,sct_thermal_correction,
    miller_cumulative_probability,miller_hdc_thermal_flux,rates_from_cumulative_probability,
    transverse_hdc_energy_model,
)
from matrix_kinetics.rates import C_CM_S,HC_OVER_KB_CM_K
from matrix_trinity import TransitionStateField,solve_transition_state_normal_form
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy


def saddle(coupling=0.):
    c=np.zeros((2,)*3)
    for ids in set(permutations((0,0,1))):c[ids]=coupling
    return solve_transition_state_normal_form(TransitionStateField([-100.,200.],c,
        np.zeros((2,)*4),barrier_energy_cm=1000.,basis_id='native'))


def test_cubic_saddle_curvature_matches_irc_limit():
    k,w,a=1.,4.,.2
    c=np.zeros((2,)*3)
    for ids in set(permutations((0,0,1))):c[ids]=-2*a*w
    g=internal_path_geometry([0,0],np.diag([-k,w]),np.eye(2),np.zeros((2,)*3),cubic_hartree=c)
    expected=2*a*w/(w+2*k)
    assert g.curvature[1]==pytest.approx(expected)
    x=1e-5;y=.5*expected*x*x
    gradient=[-k*x-2*a*w*x*(y-a*x*x),w*(y-a*x*x)]
    hessian=[[-k-2*a*w*y+6*a*a*w*x*x,-2*a*w*x],[-2*a*w*x,w]]
    near=internal_path_geometry(gradient,hessian,np.eye(2),np.zeros((2,)*3))
    assert near.curvature[1]==pytest.approx(expected,rel=1e-8)


def test_nonlinear_internal_chart_cancels_coordinate_curvature():
    a=.7; w=4.
    c=np.zeros((2,)*3)
    for ids in set(permutations((0,0,1))):c[ids]=a*w
    dG=np.zeros((2,)*3);dG[0,1,0]=dG[1,0,0]=-a
    _,_,connection=internal_connection(np.eye(2),dG)
    assert connection[1,0,0]==pytest.approx(a)
    g=internal_path_geometry([0,0],np.diag([-1.,w]),np.eye(2),dG,cubic_hartree=c)
    np.testing.assert_allclose(g.curvature,0,atol=1e-14)
    x=.3
    G=np.array([[1.,-a*x],[-a*x,1+a*a*x*x]])
    dG[1,1,0]=2*a*a*x
    H=np.array([[-1+w*a*a*x*x,w*a*x],[w*a*x,w]])
    away=internal_path_geometry([-x,0],H,G,dG)
    np.testing.assert_allclose(away.curvature,0,atol=1e-13)


def test_curvature_is_invariant_under_linear_esalc_reparameterization():
    H=np.diag([-1.,4.]);C=np.zeros((2,)*3)
    for ids in set(permutations((0,0,1))):C[ids]=.4
    base=internal_path_geometry([0,0],H,np.eye(2),np.zeros((2,)*3),cubic_hartree=C)
    A=np.array([[2.,.4],[.3,1.]])
    inv=np.linalg.inv(A)
    transformed=internal_path_geometry([0,0],A.T@H@A,inv@inv.T,np.zeros((2,)*3),
        cubic_hartree=np.einsum('ijk,ia,jb,kc->abc',C,A,A,A))
    np.testing.assert_allclose(A@transformed.curvature,base.curvature,atol=1e-13)
    np.testing.assert_allclose(transformed.frequencies_cm,base.frequencies_cm)


@pytest.mark.parametrize('bad', ['metric','extra_saddle','transverse','tangent'])
def test_path_geometry_rejects_invalid_inputs(bad):
    kw=dict(gradient_hartree=[0,0],hessian_hartree=np.diag([-1.,4.]),
        metric_inverse_amu=np.eye(2),metric_first_inverse_amu=np.zeros((2,)*3),cubic_hartree=np.zeros((2,)*3))
    if bad=='metric':kw['metric_inverse_amu']=np.diag([-1.,1.])
    if bad=='extra_saddle':kw['hessian_hartree']=-np.eye(2)
    if bad=='transverse':kw.update(gradient_hartree=[1,0],tangent=[0,1])
    if bad=='tangent':kw['tangent']=[0,1]
    with pytest.raises(ValueError):internal_path_geometry(**kw)


def parabola(mass=1.):
    s=np.linspace(-np.sqrt(20),np.sqrt(20),401)
    v=1000-50*s*s
    return SCTPath(s,v,np.full(len(s),mass),np.zeros(len(s)),np.zeros(len(s)),'harmonic','test')


def test_uniformized_parabolic_transmission_and_zero_curvature():
    path=parabola();energy=np.array([970.,990.,1000.,1010.,1030.])
    omega=np.sqrt(100*kinetic_scale_cm())
    exact=expit(2*np.pi*(energy-1000)/omega)
    np.testing.assert_allclose(sct_transmission(path,energy),exact,atol=3e-5)
    np.testing.assert_allclose(sct_transmission(path,energy),sct_transmission(path,energy,model='zct'),atol=0)
    assert sct_transmission(path,[-1,2001]).tolist()==[0.,1.]


def test_sct_mass_increases_subbarrier_transmission():
    assert sct_transmission(parabola(.8),[970])[0]>sct_transmission(parabola(),[970])[0]


def test_parabolic_thermal_limit_and_classical_rate_application():
    path=parabola();T=300.
    result=sct_thermal_correction(path,[T],classical_rates_s1=[2.])
    x=HC_OVER_KB_CM_K*np.sqrt(100*kinetic_scale_cm())/(2*T)
    assert result['tunneling_factors'][0]==pytest.approx(x/np.sin(x),rel=2e-5)
    assert result['rates_s1'][0]==pytest.approx(2*result['tunneling_factors'][0])


def native_minimum(w=(100.,200.),cubic=0.,quartic=0.):
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM,CM_PER_HARTREE
    w=np.asarray(w);n=len(w)
    gamma=np.sqrt(w*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    C=np.zeros((n,)*3);Q=np.zeros((n,)*4)
    # Dimensionless modal input values transported back to this native chart.
    C[(0,)*3]=cubic*gamma[0]**3/CM_PER_HARTREE
    Q[(0,)*4]=quartic*gamma[0]**4/CM_PER_HARTREE
    return SonicVPT2Input(np.diag((w/HESSIAN_EIGENVALUE_TO_CM)**2),C,Q,np.eye(n),
        np.zeros((n,)*3),np.zeros((n,)*4),0.,'complete')


def test_anharmonic_zpe_has_no_fermi_resonance_or_hdc_parameters():
    source=native_minimum(cubic=12.,quartic=24.)
    r=anharmonic_zero_point_energy(source)
    # <q^4>/24=1/32, cubic q^3/6 second order=-11*f3^2/(288*w).
    exact=150+24/32-11*12**2/(288*100)
    assert r['zero_point_cm']==pytest.approx(exact)
    assert not r['hdc_regularization'] and not r['resonance_denominators']
    a=transverse_hdc_energy_model(source,basis_id='node',beta_cm2=0.)
    b=transverse_hdc_energy_model(source,basis_id='node',beta_cm2=1e7)
    assert a.zero_point_cm==b.zero_point_cm==r['zero_point_cm']


def test_sct_anharmonic_zpe_independent_of_hdc():
    H=np.diag([-1e-4,4e-4]);C=np.zeros((2,)*3)
    geom=internal_path_geometry([0,0],H,np.eye(2),np.zeros((2,)*3),cubic_hartree=C)
    arc=np.linspace(-2,2,9);electronic=1000-100*arc*arc
    harmonic=build_sct_path(arc,electronic,[geom]*9,basis_id='esalc-i')
    exact_zpe=np.full(9,123.4)
    anharmonic=build_sct_path(arc,electronic,[geom]*9,transverse_zero_point_cm=exact_zpe,basis_id='esalc-i')
    np.testing.assert_allclose(anharmonic.adiabatic_potential_cm,electronic+exact_zpe)
    np.testing.assert_allclose(anharmonic.effective_mass_ratio,harmonic.effective_mass_ratio)
    np.testing.assert_allclose(harmonic.effective_mass_ratio,1.)


def test_miller_reuses_certified_transmission_and_cumulative_rates():
    nf=saddle();energies=np.linspace(1050,1150,101)
    result=miller_cumulative_probability(nf,energies,[[0]],action_interval=(-2,2))
    exact=expit(2*np.pi*(energies-1100)/100)
    np.testing.assert_allclose(result['cumulative_probability'],exact,atol=1e-12)
    rates=rates_from_cumulative_probability(energies,exact,temperatures_K=[300.],
        log_reactant_partition=[0.],reactant_density_per_cm=np.ones(101))
    np.testing.assert_allclose(rates['microcanonical_rates_s1'],C_CM_S*exact)
    assert rates['finite_window'] and not rates['tails_included']


def test_hdc_action_integration_matches_direct_channel_flux():
    T=300.;lo,hi=-1.,1.;nf=saddle();cut=2;beta=HC_OVER_KB_CM_K/T
    r=miller_hdc_thermal_flux(nf,action_interval=[lo,hi],temperatures_K=[T],
        log_reactant_partition=[0.],max_total_quanta=cut,reactant_floor_cm=0.,
        method='enumeration',action_points=129)
    direct=sum(quad(lambda I:C_CM_S*100*expit(2*np.pi*I)*np.exp(-beta*(1000+100*I+200*(n+.5))),lo,hi)[0]
        for n in range(cut+1))
    assert r['rates_s1'][0]==pytest.approx(direct,rel=1e-6)
    assert r['ground_origin']=='unregularized_perturbative_vacuum'
    assert not r['unstable_mode_sampled'] and not r['global_rate_claimed']


def test_existing_wang_landau_matches_small_enumerated_bath():
    common=dict(action_interval=[-1.,1.],temperatures_K=[300.],log_reactant_partition=[0.],
        max_total_quanta=2,reactant_floor_cm=0.,action_points=17)
    exact=miller_hdc_thermal_flux(saddle(),method='enumeration',**common)
    sampled=miller_hdc_thermal_flux(saddle(),method='wang_landau',replicas=3,
        sampling_controls=dict(energy_bins=4,steps=10000,minimum_visits_per_bin=2,check_interval=100),**common)
    assert sampled['rates_s1'][0]==pytest.approx(exact['rates_s1'][0],rel=.08)
    assert sampled['occupation_count']==3
    assert sampled['standard_error_s1'][0]>=0


@pytest.mark.parametrize('options', [dict(reactant_floor_cm=2000.),dict(action_points=4),dict(max_total_quanta=0)])
def test_miller_rejects_bad_support_and_controls(options):
    args=dict(action_interval=[-1,1],temperatures_K=[300],log_reactant_partition=[0],
        max_total_quanta=2,reactant_floor_cm=0.,method='enumeration');args.update(options)
    with pytest.raises(ValueError):miller_hdc_thermal_flux(saddle(),**args)


def test_centrifugal_dominant_mass_uses_curvature_direction_frequency():
    from matrix_gf.tunneling_path import InternalPathGeometry
    s=np.linspace(-2,2,9);k=.1;w=200.
    geom=InternalPathGeometry(np.array([1.,0]),np.array([0.,k]),np.array([k]),
        np.array([[0.],[1.]]),np.array([w]),k,0.,'declared')
    path=build_sct_path(s,1000-100*s*s,[geom]*9,basis_id='esalc')
    t=np.sqrt(kinetic_scale_cm()/w)
    np.testing.assert_allclose(path.effective_mass_ratio,np.exp(-2*k*t-(k*t)**2),atol=1e-14)


def test_sct_hdc_wang_landau_cvt_matches_finite_harmonic_partition():
    from matrix_kinetics.advanced_tunneling import sct_hdc_cvt_rates
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    s=np.linspace(-2,2,5);electronic=1000-100*s*s;zpe=np.full(5,100.)
    path=SCTPath(s,electronic+zpe,np.ones(5),np.zeros(5),np.zeros(5),'perturbative','test')
    models=[HDCPolynomialEnergy(100.,np.array([200.]),np.zeros((1,1)),coordinate_id=f'test:{i}') for i in range(5)]
    T=300.;beta=HC_OVER_KB_CM_K/T
    r=sct_hdc_cvt_rates(path,electronic,models,temperatures_K=[T],log_reactant_partition=[0.],
        max_total_quanta=2,replicas=2,
        sampling_controls=dict(energy_bins=4,steps=10000,minimum_visits_per_bin=2,check_interval=100))
    expected=C_CM_S/beta*np.exp(-beta*1100)*sum(np.exp(-beta*200*n) for n in range(3))*r['tunneling_factors'][0]
    assert r['rates_s1'][0]==pytest.approx(expected,rel=.08)
    assert np.all(r['variational_node_indices']==2)


def native_request(method='miller'):
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    from dataclasses import asdict
    from matrix_trinity.vibronic_workflow import vibronic_json_value
    H=np.diag([-100/CM_PER_HARTREE,(200/HESSIAN_EIGENVALUE_TO_CM)**2])
    native=SonicVPT2Input(H,np.zeros((2,)*3),np.zeros((2,)*4),np.eye(2),
        np.zeros((2,)*3),np.zeros((2,)*4),0.,'complete')
    request=dict(schema='matrix.kinetics.advanced_tunneling_request.v1',method=method,
        basis_id='synthetic-esalc-i',saddle_field=asdict(native),electronic_barrier_cm=1000.)
    if method=='miller':
        request.update(energies_cm=[1050.,1100.,1150.],bath_states=[[0]],transmission={'action_interval':[-2,2]})
    elif method in {'sct','zct'}:
        s=np.linspace(-2,2,5)
        nodes=[dict(gradient_hartree=[-100*x/CM_PER_HARTREE,0.],hessian_hartree=H,
            metric_inverse_amu=np.eye(2),metric_first_inverse_amu=np.zeros((2,)*3),tangent=[1.,0.]) for x in s]
        nodes[2]['cubic_hartree']=native.cubic_sonic
        request.update(path=dict(arc_bohr_sqrt_amu=s,electronic_potential_cm=1000-50*s*s,
            nodes=nodes,asymptotes_confirmed=True,
            transverse_fields=[asdict(native_minimum((200.,))) for _ in s]),energies_cm=[1100.])
    else:
        request['thermal_flux']=dict(action_interval=[-1,1],temperatures_K=[300.],
            log_reactant_partition=[0.],max_total_quanta=2,reactant_floor_cm=0.,action_points=17)
        if method.endswith('wang_landau'):
            request['thermal_flux']['sampling_controls']=dict(energy_bins=4,steps=10000,
                minimum_visits_per_bin=2,check_interval=100)
    return vibronic_json_value(request)


@pytest.mark.parametrize('method',['sct','zct','miller','miller_hdc_wang_landau','miller_hdc_enumeration'])
def test_all_native_workflow_routes(method):
    from matrix_kinetics.tunneling_workflow import run_advanced_tunneling_workflow
    result=run_advanced_tunneling_workflow(native_request(method))
    assert result['schema']=='matrix.kinetics.advanced_tunneling_result.v1'
    assert result['method']==method
    if method in {'sct','zct'}:
        assert result['result']['probabilities']==pytest.approx([.5])
        assert result['result']['path']['transverse_energy_model']=='unregularized_perturbative_transverse_ground_state'


@pytest.mark.parametrize('change',['cubic','origin','asymptote','transverse'])
def test_sct_workflow_requires_shared_saddle_and_transverse_fields(change):
    from matrix_kinetics.tunneling_workflow import run_advanced_tunneling_workflow
    r=native_request('sct')
    if change=='cubic':r['path']['nodes'][2]['cubic_hartree'][0][0][0]=.1
    if change=='origin':r['electronic_barrier_cm']=999.
    if change=='asymptote':r['path']['asymptotes_confirmed']=False
    if change=='transverse':r['path']['transverse_fields'][0]['harmonic_sonic'][0][0]*=2
    with pytest.raises(ValueError):run_advanced_tunneling_workflow(r)


@pytest.mark.parametrize('method',['sct','zct','miller','miller_hdc_wang_landau','miller_hdc_enumeration'])
def test_keymaker_protocol_and_cli_dispatch(method,tmp_path,capsys,monkeypatch):
    import json
    from matrix_core import load_keymaker_protocol_library
    from matrix_gui.keymaker_cli import run
    import matrix_kinetics.tunneling_workflow as workflow
    p=load_keymaker_protocol_library().resolve_action('prediction_assignment','kinetics.advanced_tunneling',options={'method':method})
    assert p.protocol_id=='kinetics-esalc-tunneling.v1' and p.status=='approved'
    request=tmp_path/'request.json';request.write_text(json.dumps(native_request(method)))
    seen=[]
    def owner(path):seen.append(path);return {'method':method}
    monkeypatch.setattr(workflow,'run_advanced_tunneling_request',owner)
    assert run(['--kinetics-tunneling',str(request)])==0
    assert seen==[request]
    assert json.loads(capsys.readouterr().out)['method']==method


def test_ground_zpe_is_finite_at_exact_coupled_fermi_resonance():
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    source=native_minimum()
    gamma=np.sqrt(np.array([100.,200.])*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    coupling=12.
    for key in set(permutations((0,0,1))):
        source.cubic_sonic[key]=coupling*np.prod(gamma[list(key)])/CM_PER_HARTREE
    energy=anharmonic_zero_point_energy(source)
    exact=150-coupling**2/(32*200)-coupling**2/(16*(2*100+200))
    assert energy['zero_point_cm']==pytest.approx(exact)
    assert not energy['resonance_denominators']


def test_isotopic_mass_scaling_of_the_zct_action():
    H=parabola()
    D=SCTPath(np.sqrt(2)*H.arc_bohr_sqrt_amu,H.adiabatic_potential_cm,
        H.effective_mass_ratio,H.turning_distance_bohr_sqrt_amu,H.curvature_norm,'harmonic','deuterium-toy')
    energy=np.array([970.,990.])
    pH=sct_transmission(H,energy,model='zct')
    pD=sct_transmission(D,energy,model='zct')
    from scipy.special import logit
    np.testing.assert_allclose(logit(pD),np.sqrt(2)*logit(pH),atol=1e-8)
    assert np.all(pD<pH)
