"""Numerical regression of the five general LOCK methodological extensions."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import runpy
import threading
import time

import numpy as np
import pytest

from matrix_rovib import (
    LAMRotationSurface, solve_lam_rotation, transport_spectral_subspaces,
    select_spectral_parameters, downfold_ordered_operators,
    lam_ordered_effective_hamiltonian, LOCKTask, LOCKResourceExecutor,
    conditional_qc_noise, advance_qc_campaign,
)
from matrix_rovib.structure_spectrum import fit_structure_pes_spectra
from matrix_rovib.lam_rotation import _rotational_operators


def test_projector_transport_preserves_rotated_degenerate_span():
    angle=.83
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    cross=np.eye(4,dtype=complex);cross[:2,:2]=rotation
    result=transport_spectral_subspaces([0,0,10,20],[0,0,10,20],cross)
    assert result['minimum_principal_overlap']==pytest.approx(1.)
    assert result['minimum_state_overlap']<.8
    block=result['subspaces'][0]
    polar=np.array(block['polar_rotation']['real'])+1j*np.array(block['polar_rotation']['imag'])
    np.testing.assert_allclose(rotation@polar,np.eye(2),atol=1.e-14)
    assert not block['individually_resolved']


def test_projector_transport_keeps_quasidegenerate_hamiltonian_nondiagonal():
    rotation=np.array([[1,1],[-1,1]])/np.sqrt(2)
    r=transport_spectral_subspaces([0,1.e-7],[0,2.e-7],rotation,gap_tolerance=1.e-6)
    h=np.array(r['subspaces'][0]['transported_hamiltonian']['real'])
    assert abs(h[0,1])>1.e-8
    np.testing.assert_allclose(np.linalg.eigvalsh(h),[0,2.e-7],atol=1.e-20)


@pytest.mark.parametrize('left,right,cross',[
    ([0,0],[0],np.array([[1.],[0.]])),
    ([0],[0,0],np.array([[1.,0.]])),
])
def test_projector_transport_rejects_incomplete_degenerate_boundary(left,right,cross):
    with pytest.raises(ValueError,match='span|partner'):
        transport_spectral_subspaces(left,right,cross,diagnostic_indices=[0])


def test_projector_fingerprints_only_resolve_inside_the_matched_span():
    cross=np.array([[1,1],[-1,1]],complex)/np.sqrt(2)
    a=transport_spectral_subspaces([0,0],[0,0],cross,reference_features=np.eye(2),
        current_features=np.eye(2)[::-1],feature_weight=.5)
    assert a['mapping']=={0:1,1:0}
    assert a['minimum_principal_overlap']==pytest.approx(1.)


def test_projector_rectangular_non_degenerate_matching():
    r=transport_spectral_subspaces([0,2],[0,2,9],np.array([[1,0,0],[0,1,0]]))
    assert r['mapping']=={0:0,1:1}


def test_identifiability_distinguishes_contrasts_from_individual_constants():
    a=np.array([[1.,2.],[2.,4.]])
    r=select_spectral_parameters(a,['a','b'],[1.,1.],augmented_jacobian=np.vstack([a,[1,0]]))
    assert r['experimental']['rank']==1 and r['augmented']['rank']==2
    assert r['rank_gain_from_predicates']==1
    np.testing.assert_allclose(r['experimental']['individual_identifiability'],[.2,.8])
    assert len(r['experimental']['conditional_selected_parameters'])==1
    assert all(p['status']=='predicate-supported' for p in r['information_sources'])


def test_identifiability_is_invariant_to_parameter_units_and_completes_short_nullspace():
    a=np.array([[1.,2.,0.]])
    r=select_spectral_parameters(a,['a','b','c'],[1.,1.,1.])
    other=select_spectral_parameters(a*np.array([1000.,.001,1]),['a','b','c'],[.001,1000.,1.])
    np.testing.assert_allclose(r['experimental']['observable_projector'],other['experimental']['observable_projector'])
    assert len(r['experimental']['null_scaled_directions'])==2


def synthetic_structure_problem(two_systems=False, redundant=False):
    q=np.arange(7)*2*np.pi/7
    base=LAMRotationSurface((q,),20*(1-np.cos(q)),np.full((7,1,1),100.),
        np.zeros((7,3,1)),np.broadcast_to(np.diag([1000.,700.,500.]),(7,3,3)),(True,))
    systems=['a','b'] if two_systems else ['a']
    class Builder:
        def __call__(self,p):
            r=np.array(base.R_MHz,copy=True);r[:,0,0]+=p['x']+2*p.get('z',0.)
            return {name:replace(base,R_MHz=r) for name in systems}
        def derivatives(self,p):
            direction=np.zeros_like(base.R_MHz);direction[:,0,0]=1.
            return {name:dict(x=dict(R_MHz=direction),**(dict(z=dict(R_MHz=2*direction)) if redundant else {})) for name in systems}
    builder=Builder();truth=builder(dict(x=3.5,z=0))['a']
    solved=solve_lam_rotation(truth,j_values=(0,1),lam_state_count=3)
    observations=[dict(lower=dict(J=0,reference_index=0),upper=dict(J=1,reference_index=k),
        frequency_MHz=float(solved.blocks[1].energies_MHz[k]-solved.blocks[0].energies_MHz[0]),
        uncertainty_MHz=.01) for k in (0,3,6)]
    request=dict(schema='matrix.lock.structure_pes_fit.v1',
        datasets=[dict(system=name,request=dict(schema='matrix.lock.lam_spectral_fit.v1',
            lam_states=3,variables=[],observations=deepcopy(observations))) for name in systems],
        variables=[dict(name='x',kind='pes',initial=0.,scale=1.,lower=-10.,upper=10.)],
        options=dict(max_nfev=25,return_spectral_sensitivities=True))
    if redundant:request['variables'].append(dict(name='z',kind='pes',initial=0.,scale=1.,lower=-10.,upper=10.))
    return builder,request


def test_conditional_selection_refits_native_model_and_preserves_restart():
    builder,request=synthetic_structure_problem(redundant=True)
    request['options']['parameter_selection']=dict(mode='refit',source='experimental',verify_nonlinear=True)
    result=fit_structure_pes_spectra(builder,request)
    assert result['success'],result
    values={v['name']:v['value'] for v in result['variables']}
    assert values['x']+2*values['z']==pytest.approx(3.5,abs=1.e-6)
    assert len(result['parameter_selection']['fixed_values'])==1
    assert 'nonlinear_comparison' in result['parameter_selection']
    assert np.linalg.matrix_rank(result['covariance'])==1
    resumed=fit_structure_pes_spectra(builder,result['restart_request'])
    assert resumed['success']
    assert resumed['parameter_selection']['refined_parameters']==result['parameter_selection']['refined_parameters']


def test_parallel_structural_fit_matches_serial_under_one_budget():
    builder,request=synthetic_structure_problem(two_systems=True)
    serial=fit_structure_pes_spectra(builder,request)
    request['options']['execution_budget']=dict(workers=2,memory_budget_bytes=10**7)
    parallel=fit_structure_pes_spectra(builder,request)
    assert serial['success'] and parallel['success']
    np.testing.assert_allclose(parallel['covariance'],serial['covariance'],rtol=1.e-10)
    np.testing.assert_allclose(parallel['spectral_sensitivities']['jacobian_MHz_per_parameter'],
                               serial['spectral_sensitivities']['jacobian_MHz_per_parameter'],atol=1.e-9)
    assert max(len(w['keys']) for w in parallel['execution_budget']['waves'])==2


def two_level_terms():
    return np.diag([0.,100.]),[
        dict(rotation_word=[0],matrix_MHz=np.array([[0,2.],[2.,0]]),source='coupling'),
        dict(rotation_word=[0,0],matrix_MHz=np.diag([3.,1.]),source='rotation')]


def test_ordered_downfold_matches_exact_levels_and_converges_with_order():
    h0,terms=two_level_terms()
    m=downfold_ordered_operators(h0,terms,[0],maximum_order=4)
    rot=_rotational_operators(1,'Ir')[0]
    t=.2
    full=np.kron(h0,np.eye(3))+t*np.kron(terms[0]['matrix_MHz'],rot)+t*t*np.kron(terms[1]['matrix_MHz'],rot@rot)
    exact=np.linalg.eigvalsh(full)[:3]
    err2=np.max(abs(np.linalg.eigvalsh(m.hamiltonian(1,scale=t,order=2))-exact))
    err4=np.max(abs(np.linalg.eigvalsh(m.hamiltonian(1,scale=t))-exact))
    assert err4<err2/30
    assert max(m.invariance_residual_by_order.values())<1.e-10
    assert m.second_order_external_contributions
    np.testing.assert_allclose(m.hamiltonian(1),m.hamiltonian(1).conj().T,atol=1.e-13)


def test_ordered_downfold_fourth_order_coefficient_is_the_analytic_two_level_value():
    h0,terms=two_level_terms();m=downfold_ordered_operators(h0,terms,[0],maximum_order=4)
    # E=3x²-4x²/100 + (16/100³ + 4(1-3)/100²)x⁴ + O(x⁶).
    coefficient=sum(a[0,0] for (w,_),a in m.coefficients.items() if len(w)==4)
    assert coefficient==pytest.approx(16/100**3+4*(1-3)/100**2,abs=1.e-14)


def test_ordered_downfold_preserves_energy_origin_and_active_gauge_spectra():
    h0,terms=two_level_terms()
    m=downfold_ordered_operators(h0,terms,[0],maximum_order=4)
    shifted=downfold_ordered_operators(h0+np.eye(2)*1.e8,terms,[0],maximum_order=4)
    np.testing.assert_allclose(shifted.hamiltonian(1)-np.eye(3)*1.e8,m.hamiltonian(1),atol=1.e-8)
    u=np.array([[1,1j],[1j,1]])/np.sqrt(2)
    rotated=downfold_ordered_operators(u.conj().T@h0@u,
        [dict(r,matrix_MHz=u.conj().T@r['matrix_MHz']@u) for r in terms],[0],maximum_order=4)
    np.testing.assert_allclose(np.linalg.eigvalsh(rotated.hamiltonian(1)),np.linalg.eigvalsh(m.hamiltonian(1)),atol=1.e-11)


def test_ordered_second_order_matches_existing_noncommuting_manifold_reduction():
    from matrix_rovib.lam_manifold import effective_lam_manifold
    rng=np.random.default_rng(88);h0=np.diag([0.,.001,90.,130.])
    linear=[]
    for _ in range(3):
        a=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4));linear.append((a+a.conj().T)*.1)
    linear=np.array(linear);quadratic=np.zeros((3,3,4,4),complex)
    terms=[dict(rotation_word=[a],matrix_MHz=linear[a],source=f'L{a}') for a in range(3)]
    new=downfold_ordered_operators(h0,terms,[0,1],maximum_order=2)
    old=effective_lam_manifold(h0,linear,quadratic,[0,1])
    np.testing.assert_allclose(new.hamiltonian(2),old.hamiltonian(2),atol=1.e-12)


@pytest.mark.parametrize('kwargs', [dict(maximum_terms=1),dict(memory_budget_bytes=1)])
def test_ordered_expansion_obeys_coefficient_and_memory_limits(kwargs):
    h0,terms=two_level_terms()
    with pytest.raises(MemoryError):downfold_ordered_operators(h0,terms,[0],**kwargs)


def test_ordered_expansion_closes_degenerate_active_manifold():
    m=downfold_ordered_operators(np.diag([0,0,50.]),[],[0])
    assert m.active_states==(0,1)
    with pytest.raises(ValueError,match='Hermitian'):
        downfold_ordered_operators(np.diag([0,50]),[
            dict(rotation_word=[0,1],matrix_MHz=np.eye(2),source='bad')],[0])


@pytest.mark.parametrize('reduction',['A','S'])
def test_native_ordered_adapter_matches_full_production_all_operator_families(reduction):
    from matrix_rovib.lam_fit import _projected_coupled_hamiltonian
    from matrix_rovib.general_lam_operator import GeneralLAMOperatorManifest,GeneralLAMOperatorTerm
    builder,_=synthetic_structure_problem();base=builder(dict(x=0))['a']
    n=len(base.coordinates[0]);surface=replace(base,
        quartic_distortion_MHz=np.full((n,5),1.e-5),sextic_distortion_MHz=np.full((n,7),1.e-7),
        distortion_reduction=reduction,
        p2_rotational_metric_MHz=np.broadcast_to(np.eye(3)*1.e-4,(n,1,3,3)),
        p_rotational_cubic_MHz=np.full((n,1,3),1.e-5),
        p_rotational_anticommutator_MHz=np.full((n,1,3,3),1.e-6),pi2_rotation_MHz=np.array([1.e-6,2.e-6,3.e-6]))
    manifest=GeneralLAMOperatorManifest(dict(c=.001),(
        GeneralLAMOperatorTerm(label='word',parameter='c',harmonics=(0,),functions=('constant',),
            momentum_axes=(0,),rotation_word=(0,1,2)),))
    request=dict(lam_states=n,variables=[],operator_manifest=manifest.to_dict())
    m=lam_ordered_effective_hamiltonian(surface,request,active_states=range(n),maximum_order=6)
    from matrix_rovib import solve_lam_basis
    basis=solve_lam_basis(surface,state_count=n)
    full=_projected_coupled_hamiltonian(surface,basis.vectors,2,basis,
        operator_manifest=manifest,operator_parameters_MHz=dict(c=.001))
    np.testing.assert_allclose(np.linalg.eigvalsh(m.hamiltonian(2)),np.linalg.eigvalsh(full),atol=1.e-8)


def test_execution_budget_waves_and_cache_reuse_are_deterministic():
    tasks=[LOCKTask('a',50,10,2),LOCKTask('b',50,10,1),LOCKTask('c',50,10,3)]
    with LOCKResourceExecutor(workers=3,memory_budget_bytes=140,cache_budget_bytes=10) as executor:
        assert executor.map(lambda k:k,tasks)==['a','b','c']
        assert [w['keys'] for w in executor.history]==[['c','a'],['b']]
    built=[]
    with LOCKResourceExecutor(memory_budget_bytes=10000,cache_budget_bytes=300) as executor:
        def build():built.append(1);return (np.eye(2),True)
        first=executor.cached_arrays('factor',dict(source=1),build)
        second=executor.cached_arrays('factor',dict(source=1),build)
        assert first is second and len(built)==1 and not first[0].flags.writeable
        executor.cached_arrays('factor',dict(source=2),build)
        assert len(built)==2


def test_execution_rejects_impossible_memory_and_nested_execution():
    with LOCKResourceExecutor(memory_budget_bytes=100) as executor:
        with pytest.raises(MemoryError):executor.map(lambda k:k,[LOCKTask('x',90,20)])
        with pytest.raises(RuntimeError,match='nested'):
            executor.map(lambda k:executor.map(lambda j:j,[LOCKTask('inner',1)]),[LOCKTask('outer',1)])


def test_conditional_qc_noise_matches_direct_joint_gaussian_conditioning():
    c0=np.diag([1.,1.4]);ha=np.array([[1.,.3]])
    joint=np.zeros((5,5));joint[:2,:2]=c0;joint[2:4,2:4]=[[.4,.2],[.2,.6]];joint[4,4]=.7
    observations=np.array([[1.,.3,1.,0.,0.],[1.,2.,0.,0.,1.]])
    conditioned=joint-joint@observations.T@np.linalg.solve(observations@joint@observations.T,observations@joint)
    post=conditioned[:2,:2]
    cross,noise=conditional_qc_noise(c0,ha,[[.4]],[[.6]],[[.2]],post,[0,1])
    np.testing.assert_allclose(cross,conditioned[:2,3:4],atol=1.e-14)
    np.testing.assert_allclose(noise,conditioned[3:4,3:4],atol=1.e-14)


def test_qc_selection_uses_parameter_noise_correlation():
    from matrix_rovib import select_qc_candidates
    r=select_qc_candidates([[1.]],[[1.]],
        [dict(id='a',design=[[1.]],noise_covariance=[[1.]])],
        parameter_observation_cross_covariance=[[-.25]])
    assert r['posterior_parameter_covariance'][0][0]==pytest.approx(1-.75**2/1.5)
    with pytest.raises(ValueError,match='positive semidefinite'):
        select_qc_candidates([[1.]],[[1.]],
            [dict(id='a',design=[[1.]],noise_covariance=[[1.]])],
            parameter_observation_cross_covariance=[[2.]])


@pytest.fixture
def physical_campaign(tmp_path):
    from matrix_smith import write_sonic_build_sections_from_cartesian,build_eckart_constrained_gic_chart
    from matrix_rovib import build_physical_lam_producer
    source=Path(__file__).resolve().parents[1]/'data/lcb26/geometries/PCS2/acetic_acid.xyz'
    definition=write_sonic_build_sections_from_cartesian(source,tmp_path/'chart.xyzin',source_kind='xyz',symmetrize=True)
    chart=build_eckart_constrained_gic_chart(definition,np.asarray(definition.reference_coordinates_angstrom),
        np.array([12.,12.,1.,1.,1.,16.,16.,1.]),tolerance=1.e-13)
    lam=np.zeros((definition.rank,1));lam[-1]=1
    producer=build_physical_lam_producer(dict(schema='matrix.lock.physical_producer.v1',systems=[dict(
        name='a',chart=chart,coordinates=[np.linspace(-.02,.02,5).tolist()],periodic=[False],
        lam_gic_map=lam.tolist(),potential=dict(representation='terms',energy_kind='electronic',
            terms=[dict(parameter='curvature',factors=[dict(function='power',order=2)])]))]))
    values=dict(curvature=1.2e7)
    truth=solve_lam_rotation(producer(values)['a'],j_values=(0,1),lam_state_count=5)
    observations=[dict(lower=dict(J=0,reference_index=0),upper=dict(J=1,reference_index=k),
        frequency_MHz=float(truth.blocks[1].energies_MHz[k]-truth.blocks[0].energies_MHz[0]),
        uncertainty_MHz=1.) for k in (0,3,6,9)]
    request=dict(schema='matrix.lock.structure_pes_fit.v1',producer=producer.to_specification(),
        datasets=[dict(system='a',request=dict(schema='matrix.lock.lam_spectral_fit.v1',lam_states=5,
            variables=[],observations=observations))],
        variables=[dict(name='curvature',kind='pes',initial=1.e7,scale=1.e6)],options=dict(max_nfev=30))
    reference=dict(coordinate=[0.],**producer.qc_geometry('a',[0.],values))
    candidates=[dict(id=f'p{i}',noise_covariance=np.eye(2).tolist(),job=dict(system='a',
        coordinate=[q],reference_coordinate=[0.],**producer.qc_geometry('a',[q],values)))
        for i,q in enumerate((-.008,.009,.015))]
    config=dict(fit_request=request,candidates=candidates,
        qc_request=dict(atoms=['C','C','H','H','H','O','O','H'],route='#p B3LYP/6-31G(d) Force',
            reference=reference,qm_prior_values=dict(curvature=1.e7),qm_prior_covariance=[[4.e12]],
            producer_specification=producer.to_specification(),reference_energy_sigma_MHz=.2),
        acquisition=dict(batch_size=1,maximum_rounds=2))
    return config


def write_synthetic_qc_outputs(cycle,curvature=1.2e7):
    from matrix_rovib.tunneling_coordinates import HARTREE_TO_MHZ
    ledger=json.loads(cycle.read_text());contract=ledger['contract']
    for index,job in enumerate(ledger['jobs']):
        log=cycle.parent/job['log'];fchk=cycle.parent/job['fchk']
        if log.exists() and fchk.exists():continue
        source=contract['reference'] if index==0 else contract['candidates'][index-1]['job']
        q=source['coordinate'][0];xyz=np.array(source['geometry_angstrom'])
        energy=-100.+curvature*q*q/HARTREE_TO_MHZ
        gradient=np.zeros_like(xyz)
        if index:
            tangent=np.array(source['cartesian_tangents_angstrom']).reshape(-1)
            gradient=(tangent*(2*curvature*q/HARTREE_TO_MHZ)/(tangent@tangent)).reshape(-1,3)
        def array(label,kind,a):
            a=np.asarray(a).reshape(-1)
            text=' '.join(str(int(v)) if kind=='I' else f'{float(v):.16e}' for v in a)
            return f'{label:<40} {kind} N= {len(a):12d}\n{text}\n'
        content=('LOCK synthetic sequential QC\nSP RB3LYP 6-31G(d)\n'
            +f"{'Total Energy':<40} R {energy:.16e}\n"
            +array('Atomic numbers','I',[6,6,1,1,1,8,8,1])
            +array('Current cartesian coordinates','R',xyz/.529177210903)
            +array('Cartesian Gradient','R',gradient*.529177210903))
        fchk.write_text(content)
        log.write_text(f'SCF Done: E(RB3LYP) = {energy:.16f} A.U. after 10 cycles\nNormal termination of Gaussian 16\n')


def test_sequential_campaign_imports_two_batches_and_never_double_counts_qm(tmp_path,physical_campaign,monkeypatch):
    import hashlib,subprocess
    def forbidden(*args,**kwargs):raise AssertionError('QC campaign must never launch an executable')
    monkeypatch.setattr(subprocess,'run',forbidden)
    root=tmp_path/'campaign'
    first=advance_qc_campaign(root,physical_campaign)
    assert first['status']=='awaiting_QC' and len(first['rounds'])==1
    waiting=advance_qc_campaign(root,physical_campaign)
    assert waiting['accepted_fit']==first['accepted_fit']
    cycle1=root/first['rounds'][0]['cycle']
    write_synthetic_qc_outputs(cycle1)
    old=json.loads(cycle1.read_text())
    hashes={j['id']:hashlib.sha256((cycle1.parent/j['fchk']).read_bytes()).hexdigest() for j in old['jobs']}
    second=advance_qc_campaign(root,physical_campaign)
    assert second['status']=='awaiting_QC' and len(second['rounds'])==2
    assert len(set(second['rounds'][-1]['cumulative_ids']))==2
    cycle2=root/second['rounds'][-1]['cycle'];new=json.loads(cycle2.read_text())
    for job in new['jobs'][:len(old['jobs'])]:
        assert hashlib.sha256((cycle2.parent/job['fchk']).read_bytes()).hexdigest()==hashes[job['id']]
    # The original QM information is identical, not the previous posterior.
    assert new['contract']['qm_prior_values']==old['contract']['qm_prior_values']
    assert new['contract']['qm_prior_covariance']==old['contract']['qm_prior_covariance']
    write_synthetic_qc_outputs(cycle2)
    done=advance_qc_campaign(root,physical_campaign)
    assert done['status']=='budget_exhausted'
    assert len(done['acquired_ids'])==2
    final=json.loads((root/done['accepted_fit']['path']).read_text())
    assert final['success']
    assert len(final['restart_request']['qm_information_sources'])==1
    assert abs(final['variables'][0]['value']-1.2e7)<20
    assert advance_qc_campaign(root,physical_campaign)==done


def test_campaign_configuration_hash_rejects_modified_parameters(tmp_path,physical_campaign):
    root=tmp_path/'campaign'
    advance_qc_campaign(root,physical_campaign)
    other=deepcopy(physical_campaign);other['qc_request']['qm_prior_values']['curvature']+=1
    with pytest.raises(ValueError,match='configuration changed'):
        advance_qc_campaign(root,other)


def test_native_downfold_eliminates_external_lam_states_and_improves_order():
    from matrix_rovib.lam_fit import _projected_coupled_factors
    from matrix_rovib import solve_lam_basis
    builder,_=synthetic_structure_problem();surface=builder(dict(x=0))['a']
    rho=np.zeros_like(surface.rho);rho[:,0,0]=.07*np.cos(surface.coordinates[0])
    surface=replace(surface,rho=rho)
    request=dict(variables=[],lam_states=7)
    model=lam_ordered_effective_hamiltonian(surface,request,active_states=[0],maximum_order=4)
    basis=solve_lam_basis(surface,state_count=7);t=.02
    rot=tuple(t*a for a in _rotational_operators(1,'Ir'))
    factors=_projected_coupled_factors(surface,basis.vectors,1,basis,
        rotation_algebra=(rot,np.eye(3)))
    full=sum(np.kron(a,b) for a,b in factors)
    expected=np.linalg.eigvalsh(full)[:3]
    error2=np.max(abs(np.linalg.eigvalsh(model.hamiltonian(1,scale=t,order=2))-expected))
    error4=np.max(abs(np.linalg.eigvalsh(model.hamiltonian(1,scale=t))-expected))
    assert error4<error2/10
    assert model.external_states and model.second_order_external_contributions


def test_global_fit_exports_ordered_native_operators():
    from matrix_rovib import fit_global_lam_spectra
    systems,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_joint_parallel.py')))['problem']()
    request['rotational_observables']=[dict(system='a',active_states=[0],maximum_rotation_order=4)]
    result=fit_global_lam_spectra(systems,request)
    assert result['success']
    assert result['manifold_observables'][0]['schema']=='matrix.lock.ordered_effective_hamiltonian.v1'
    assert result['manifold_observables'][0]['uncertainty_propagated'] is False


def test_resource_executor_drains_running_tasks_before_releasing_failed_phase():
    started=threading.Event();completed=threading.Event()
    def task(key):
        if key=='bad':
            assert started.wait(timeout=2.)
            raise ValueError('deliberate task failure')
        started.set();time.sleep(.01);completed.set()
        return key
    with LOCKResourceExecutor(workers=2,memory_budget_bytes=100) as executor:
        with pytest.raises(ValueError,match='deliberate'):
            executor.map(task,[LOCKTask('bad',10),LOCKTask('wait',10)])
        assert completed.is_set()
        assert executor.map(lambda k:k,[LOCKTask('next',10)])==['next']


def test_analytic_qc_design_is_not_lost_against_a_large_energy_offset(physical_campaign):
    from matrix_rovib.qc_cycle import _physical_qc_design,physical_qc_predictions
    spec=deepcopy(physical_campaign['qc_request']['producer_specification'])
    spec['systems'][0]['potential']['constant_MHz']=1.e12
    candidates=physical_campaign['candidates'];reference=physical_campaign['qc_request']['reference']
    design=_physical_qc_design(spec,['curvature'],candidates,reference)
    for i,record in enumerate(candidates):
        q=record['job']['coordinate'][0]
        np.testing.assert_allclose(design[2*i:2*i+2,0],[q*q,2*q],atol=1.e-16)
    # This deliberately loses the tiny energy derivative to floating-point
    # cancellation; the production design must not be built this way.
    v=physical_qc_predictions(spec,dict(curvature=1.e7),candidates,reference)
    w=physical_qc_predictions(spec,dict(curvature=1.e7+1),candidates,reference)
    assert not np.allclose(w-v,design[:,0],rtol=1.e-6,atol=1.e-12)


def test_public_extension_exports_match_both_supported_api_entry_points():
    import matrix_rovib
    from matrix_rovib import api
    for name in ('transport_spectral_subspaces','select_spectral_parameters',
                 'downfold_ordered_operators','lam_ordered_effective_hamiltonian',
                 'LOCKResourceExecutor','map_lock_refits','conditional_qc_noise','advance_qc_campaign'):
        assert getattr(matrix_rovib,name) is getattr(api,name)


def test_ordered_hermiticity_validation_is_stable_for_projected_zero_entries():
    rng=np.random.default_rng(134)
    a=rng.normal(size=(6,6))+1j*rng.normal(size=(6,6))
    u,_=np.linalg.qr(a)
    h0=u@np.diag(np.arange(6.)*1.e5)@u.conj().T
    operator=np.eye(6)*1.e6
    model=downfold_ordered_operators(h0,[dict(rotation_word=[0,0],matrix_MHz=operator,
        source='large_diagonal')],range(6),maximum_order=2)
    rot=_rotational_operators(1,'Ir')[0]
    exact=np.kron(h0,np.eye(3))+np.kron(operator,rot@rot)
    np.testing.assert_allclose(np.linalg.eigvalsh(model.hamiltonian(1)),np.linalg.eigvalsh(exact),atol=1.e-8)
