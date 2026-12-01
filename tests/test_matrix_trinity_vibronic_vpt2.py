"""Independent polynomial, Schrödinger residual and two-surface SAM checks."""
from dataclasses import replace
from itertools import product
import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.special import eval_hermite, factorial
from numpy.polynomial.hermite import hermgauss
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, ESALCHarmonicState
from matrix_trinity.vibronic_vpt2 import (SAMVPT2Field, NonresonantVPT2Error,
    sam_vpt2_wavefunction, vpt2_vibronic_ti)


def field(w=(500.,), cubic=12., quartic=5.):
    n=len(w); c=np.zeros((n,)*3); q=np.zeros((n,)*4)
    for i in range(n): c[(i,)*3]=cubic; q[(i,)*4]=quartic
    return SAMVPT2Field(w,c,q)


def model(wi=(500.,), wf=(630.,), shift=.6):
    n=len(wi)
    return HarmonicVibronicModel(wi,wf,np.eye(n),np.full(n,shift),20000.,
        [1.,.2j,.1],np.full((3,n),.07j))


def dense(field, cap=20):
    """Independent q,p matrices and explicit tensor contractions."""
    n=len(field.frequencies_cm); lower=np.diag(np.sqrt(np.arange(1,cap)),1)
    q=(lower+lower.T)/np.sqrt(2); p=1j*(lower.T-lower)/np.sqrt(2)
    basis=list(product(range(cap),repeat=n)); dim=len(basis)
    eye=np.eye(cap)
    def lift(a,i):
        result=np.ones((1,1),complex)
        for k in range(n):result=np.kron(result,a if k==i else eye)
        return result
    qs=[lift(q,i) for i in range(n)]; ps=[lift(p,i) for i in range(n)]
    h0=np.diag([np.dot(field.frequencies_cm,np.array(s)+.5) for s in basis])
    v3=np.zeros((dim,dim),complex);v4=v3.copy()
    for i,j,k in product(range(n),repeat=3):
        v3+=field.cubic_cm[i,j,k]/6*(qs[i]@qs[j]@qs[k])
        v3+=field.metric_first_cm[i,j,k]/2*(ps[i]@qs[k]@ps[j])
    for i,j,k,l in product(range(n),repeat=4):
        v4+=field.quartic_cm[i,j,k,l]/24*(qs[i]@qs[j]@qs[k]@qs[l])
        v4+=field.metric_second_cm[i,j,k,l]/4*(ps[i]@qs[k]@qs[l]@ps[j])
    v4+=np.eye(dim)*field.constant_shift_cm
    return basis,h0,v3,v4


@pytest.mark.parametrize('state',[0,1,4])
def test_wavefunction_matches_independent_resolvent_and_normalization(state):
    f=field(); basis,h0,v1,v2=dense(f)
    result=sam_vpt2_wavefunction(f,(state,))
    energy=h0.diagonal().real; delta=energy[state]-energy
    mask=np.arange(len(basis))!=state
    first=np.zeros(len(basis),complex); first[mask]=v1[mask,state]/delta[mask]
    second=np.zeros_like(first)
    second[mask]=(v2[:,state]+v1@first-v1[state,state]*first)[mask]/delta[mask]
    second[state]=-.5*np.vdot(first,first)
    for order,expected in [(1,first),(2,second)]:
        actual=np.array([result.orders[order].get(s,0) for s in basis])
        np.testing.assert_allclose(actual,expected,atol=3e-17)
    assert abs(2*result.orders[2][(state,)]+sum(abs(c)**2 for c in result.orders[1].values()))<1e-16
    expected_e2=v2[state,state]+v1[state]@first
    np.testing.assert_allclose(result.energy_orders_cm[2],expected_e2.real,atol=2e-15)


def test_mixed_modes_kinetic_terms_and_quartic_offdiagonal_support():
    f=field((470.,730.),cubic=6.,quartic=2.)
    c=f.cubic_cm.copy(); q=f.quartic_cm.copy()
    from itertools import permutations
    for s in set(permutations((0,0,1))):c[s]=3.
    for s in set(permutations((0,0,0,1))):q[s]=4.
    g1=np.zeros((2,)*3);g1[0,0,1]=.4
    g2=np.zeros((2,)*4);g2[0,0,0,0]=.1
    f=replace(f,cubic_cm=c,quartic_cm=q,metric_first_cm=g1,metric_second_cm=g2)
    result=sam_vpt2_wavefunction(f,(0,0));basis,h0,v1,v2=dense(f,cap=7)
    e=h0.diagonal().real; first=np.zeros(len(e),complex);first[1:]=v1[1:,0]/(e[0]-e[1:])
    second=np.zeros_like(first);second[1:]=(v2[:,0]+v1@first)[1:]/(e[0]-e[1:]);second[0]=-.5*np.vdot(first,first)
    np.testing.assert_allclose([result.orders[1].get(s,0) for s in basis],first,atol=2e-17)
    np.testing.assert_allclose([result.orders[2].get(s,0) for s in basis],second,atol=2e-17)


def test_resonant_first_and_second_order_fail_without_term_omission():
    c=np.zeros((2,)*3)
    from itertools import permutations
    for s in set(permutations((0,0,1))):c[s]=1.
    f=SAMVPT2Field([500.,1000.],c,np.zeros((2,)*4))
    with pytest.raises(NonresonantVPT2Error) as info:sam_vpt2_wavefunction(f,(0,1))
    assert info.value.diagnostic['order']==1
    q=np.zeros((2,)*4)
    for s in set(permutations((0,0,1,1))):q[s]=1.
    f=SAMVPT2Field([500.,500.],np.zeros((2,)*3),q)
    with pytest.raises(NonresonantVPT2Error) as info:sam_vpt2_wavefunction(f,(2,0))
    assert info.value.diagnostic['order']==2
    # Degeneracy without an active coupling is allowed.
    sam_vpt2_wavefunction(replace(f,quartic_cm=np.zeros_like(q)),(2,0))


def test_harmonic_limit_matches_existing_fc_ht_and_zpe_convention():
    from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
    m=model(); fi=field(cubic=0.,quartic=0.);ff=field((630.,),0.,0.)
    result=vpt2_vibronic_ti(m,fi,ff,final_states=[[i] for i in range(7)],workers=2)
    reference=harmonic_vibronic_ti(m,maximum_final_quanta=6,maximum_class=1,workers=1)
    np.testing.assert_allclose(result['strengths_au2'],[r['strength_au2'] for r in reference['lines']],atol=3e-16)
    np.testing.assert_allclose(result['wavenumbers_cm'],[r['wavenumber_cm'] for r in reference['lines']],atol=1e-11)
    np.testing.assert_array_equal(result['amplitude_orders_au'][:,1:],0.)


def quad_matrix_element(m, source, target):
    """Independent Gauss-Hermite quadrature for unequal/displaced oscillators."""
    wi=m.initial_frequencies_cm[0]; wf=m.final_frequencies_cm[0]
    a=wi+wf; center=-np.sqrt(wf)*m.final_shift_dimensionless[0]/a
    nodes,weights=hermgauss(70);x=center+nodes*np.sqrt(2/a)
    qi=np.sqrt(wi)*x; qf=np.sqrt(wf)*x+m.final_shift_dimensionless[0]
    gaussian=np.exp(-.5*(qi**2+qf**2)+nodes**2)
    scale=(wi*wf)**.25/np.sqrt(np.pi)*np.sqrt(2/a)
    polynomial=eval_hermite(source,qi)*eval_hermite(target,qf)/np.sqrt(2.**(source+target)*factorial(source)*factorial(target))
    return scale*np.einsum('t,t,tc->c',weights,gaussian*polynomial,
        m.transition_dipole_au[None,:]+qi[:,None]*m.transition_gradient_dimensionless_au[:,0][None,:])


@pytest.mark.parametrize('kind',['absorption','emission'])
def test_two_surface_amplitude_orders_against_independent_quadrature(kind):
    m=model(); fi=field(); ff=field((630.,),cubic=-9.,quartic=7.)
    result=vpt2_vibronic_ti(m,fi,ff,kind=kind,final_states=[[0],[1],[4]],workers=2)
    oriented=m if kind=='absorption' else m.emission_model()
    if kind=='emission':fi,ff=ff,fi
    source=sam_vpt2_wavefunction(fi,(0,))
    for row,target in enumerate((0,1,4)):
        final=sam_vpt2_wavefunction(ff,(target,));expected=np.zeros((3,3),complex)
        for order in range(3):
            for k in range(order+1):
                for i,ci in source.orders[k].items():
                    for f,cf in final.orders[order-k].items():
                        expected[order]+=ci*np.conj(cf)*quad_matrix_element(oriented,i[0],f[0])
        np.testing.assert_allclose(result['amplitude_orders_au'][row],expected,atol=4e-16)
    assert not result['diagnostics']['harmonic_completeness_certificate_used']
    assert not result['diagnostics']['target_space_complete']


def test_wavefunction_and_energy_asymptotic_order_against_diagonalization():
    f=field(cubic=30.,quartic=8.);basis,h0,v1,v2=dense(f)
    result=sam_vpt2_wavefunction(f,(0,))
    errors=[]
    for lam in (.3,.15):
        eig,vec=eigh(h0+lam*v1+lam**2*v2)
        psi=vec[:,0];psi*=np.sign(psi[0].real)
        approximation=np.array([sum(lam**order*result.orders[order].get(s,0) for order in range(3)) for s in basis])
        errors.append(np.linalg.norm(psi-approximation))
        assert abs(eig[0]-np.dot(result.energy_orders_cm,[1,lam,lam**2]))<.001
    assert errors[0]/errors[1]>7.5


def test_identical_surfaces_cancel_spurious_fc_intensity_through_order_two():
    f=field();m=model(wf=(500.,),shift=0.)
    result=vpt2_vibronic_ti(m,f,f,final_states=[[i] for i in range(9)],operator='FC',workers=1)
    expected=np.zeros((9,3,3),complex);expected[0,0]=m.transition_dipole_au
    np.testing.assert_allclose(result['amplitude_orders_au'],expected,atol=3e-16)


def test_validation_populations_coverage_and_budgets():
    m=model();fi=field();ff=field((630.,))
    with pytest.raises(ValueError,match='complete quartic'):replace(fi,quartic_coverage='semidiagonal')
    with pytest.raises(ValueError,match='populations'):vpt2_vibronic_ti(m,fi,ff,initial_states=[[1]],final_states=[[0]])
    with pytest.raises(MemoryError,match='harmonic-pair'):vpt2_vibronic_ti(m,fi,ff,final_states=[[0]],maximum_harmonic_pairs=1)
    with pytest.raises(MemoryError,match='cache'):vpt2_vibronic_ti(m,fi,ff,final_states=[[0]],maximum_integrals=1)
    with pytest.raises(NonresonantVPT2Error):sam_vpt2_wavefunction(fi,(0,),maximum_correction_norm=1e-6)
    result=vpt2_vibronic_ti(m,fi,ff,initial_states=[[0],[1]],initial_populations=[.6,.3],final_states=[[0]])
    assert result['diagnostics']['initial_population_retained']==pytest.approx(.9)


def test_native_esalc_adapter_matches_trinity_gauge_and_field_energies():
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_vpt2
    from matrix_trinity.vibronic_harmonic import harmonic_vibronic_from_esalc
    f2=np.array([[.2,.01],[.01,.12]]);g=np.diag([.5,.7]);z3=np.zeros((2,)*3);z4=np.zeros((2,)*4)
    c=z3.copy();c[0,0,0]=.003;q=z4.copy();q[1,1,1,1]=.001
    native=SonicVPT2Input(f2,c,q,g,z3,z4,1.3)
    h=ESALCHarmonicState(f2,g,np.zeros(2),'native-test')
    field=SAMVPT2Field.from_trinity(native,h)
    model=harmonic_vibronic_from_esalc(h,h,electronic_gap_cm=20000.,transition_dipole_au=[1.,0.,0.])
    result=vpt2_vibronic_ti(model,field,field,final_states=[[0,0]])
    assert result['strengths_au2'][0]==pytest.approx(1.)
    trinity=solve_sonic_vpt2(native)
    ours=sam_vpt2_wavefunction(field,(0,0))
    assert ours.energy_orders_cm.sum()==pytest.approx(trinity.zero_point_cm,abs=2e-10)
    with pytest.raises(ValueError,match='gauge'):
        vpt2_vibronic_ti(model,replace(field,basis_id='wrong'),field,final_states=[[0,0]])


def test_native_request_and_cli_produce_the_same_explicit_targets(tmp_path):
    import json
    from pathlib import Path
    from matrix_trinity import run_esalc_vpt2_vibronic_workflow
    from matrix_cli.commands.trinity import dispatch
    from argparse import ArgumentParser
    from matrix_cli.parsers.trinity import add_commands
    path=Path(__file__).resolve().parents[1]/'examples/trinity/vpt2/one_sam.json'
    request=json.loads(path.read_text()); result=run_esalc_vpt2_vibronic_workflow(request)
    assert result['result']['diagnostics']['evaluated_transitions']==5
    assert result['status']=='explicit_nonresonant_targets_evaluated'
    output=tmp_path/'result.json'
    parser=ArgumentParser();sub=parser.add_subparsers(dest='command')
    add_commands(sub,root=path.parents[3])
    args=parser.parse_args(['sati','vpt2',str(path),'--out',str(output)])
    assert dispatch(args,parser,path.parents[3])==0
    assert json.loads(output.read_text())==result
    request['initial']['anharmonic']['quartic_coverage']='semidiagonal'
    with pytest.raises(ValueError,match='complete quartic'):run_esalc_vpt2_vibronic_workflow(request)
    request['initial']['anharmonic']['quartic_coverage']='complete'
    del request['initial']['anharmonic']['metric_model']
    with pytest.raises(ValueError,match='explicitly declare'):run_esalc_vpt2_vibronic_workflow(request)


def test_mode_phase_covariance_with_mixed_duschinsky_and_complex_momentum_ht():
    wi=np.array([470.,730.]);wf=np.array([540.,870.])
    fi=field(wi);ff=field(wf,cubic=-9.,quartic=7.)
    from itertools import permutations
    c=fi.cubic_cm.copy();q=ff.quartic_cm.copy()
    for key in set(permutations((0,0,1))):c[key]=2.
    for key in set(permutations((0,0,0,1))):q[key]=1.
    fi=replace(fi,cubic_cm=c);ff=replace(ff,quartic_cm=q)
    m=HarmonicVibronicModel(wi,wf,[[.9,-.4],[.2,1.1]],[.4,-.2],20000.,
        [1.,.1j,0.],[[.03j,.02],[.01,.04j],[0.,.02]],
        transition_momentum_dimensionless_au=[[.01,.02j],[.03j,.01],[.02,0.]])
    options=dict(initial_states=[[0,0],[1,0]],initial_populations=[.7,.2],final_states=[[0,0],[1,0],[2,1]],workers=2)
    first=vpt2_vibronic_ti(m,fi,ff,**options)
    si=np.array([-1.,1.]);sf=np.array([1.,-1.])
    def flip(f,s):
        return replace(f,cubic_cm=f.cubic_cm*np.einsum('i,j,k->ijk',s,s,s),
            quartic_cm=f.quartic_cm*np.einsum('i,j,k,l->ijkl',s,s,s,s))
    changed=replace(m,mode_map=sf[:,None]*m.mode_map*si,final_shift_dimensionless=sf*m.final_shift_dimensionless,
        transition_gradient_dimensionless_au=m.transition_gradient_dimensionless_au*si,
        transition_momentum_dimensionless_au=m.transition_momentum_dimensionless_au*si)
    second=vpt2_vibronic_ti(changed,flip(fi,si),flip(ff,sf),**options)
    phase=np.prod(si**first['initial_quanta'],axis=1)*np.prod(sf**first['final_quanta'],axis=1)
    np.testing.assert_allclose(second['amplitude_orders_au'],first['amplitude_orders_au']*phase[:,None,None],atol=2e-16)
    np.testing.assert_allclose(second['strengths_au2'],first['strengths_au2'],atol=3e-16)


def test_h2o_cation_gdv_data_against_independent_three_dimensional_quadrature():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'benchmarks/sati_h2o_ionization_b3lyp/compare.py'
    spec=importlib.util.spec_from_file_location('sati_water_reference',path)
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    di,fi,ui,_=reference.read('h2o');df,ff,uf,_=reference.read('h2o_plus')
    m=reference.make_model(di,df,ui,uf);states=[(0,0,0),(1,0,0),(0,1,0),(0,0,1),(2,0,0)]
    result=vpt2_vibronic_ti(m,fi,ff,final_states=states,operator='FC',workers=2)
    independent=reference.quadrature(m,fi,ff,states)
    np.testing.assert_allclose(result['amplitude_orders_au'][:,:,0],independent,atol=2e-12)
    assert result['strengths_au2'][0]==pytest.approx(.76698331,abs=5e-9)
    assert result['strengths_au2'][4]>100*result['strength_orders_au2'][4,0]
