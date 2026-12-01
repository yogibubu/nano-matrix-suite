import numpy as np
import pytest
from matrix_gf import solve_tabulated_pair_vscf,qualify_tabulated_pair_vscf


def harmonic(count=1):
    q=np.linspace(-6,6,161)
    frequencies=np.arange(1,count+1)*100.
    return [q]*count,[.5*f*q*q for f in frequencies],.5*frequencies


def test_harmonic_bases_domains_and_moments_are_qualified():
    grids,values,f=harmonic(2)
    state,report=qualify_tabulated_pair_vscf(grids,values,f,
        domains=[[[-4.,4.]]*2,[[-5.,5.]]*2,[[-6.,6.]]*2],
        moment_powers=[(2,0),(0,2),(2,2)],moment_tolerance=1e-4)
    assert report['qualified']
    assert state.energy==pytest.approx(150.,abs=1e-6)
    np.testing.assert_allclose(state.moments([(2,0),(0,2),(2,2),(4,0)]),[.5,.5,.25,.75],atol=1e-6)


def test_narrow_domain_cannot_be_qualified_by_mesh_refinement():
    q=np.linspace(-1.5,1.5,9);v=50*q*q-.2*q**4
    _,report=qualify_tabulated_pair_vscf([q],[v],[50.],domains=[[[ -.75,.75]],[[-1.125,1.125]],[[-1.5,1.5]]])
    assert not report['qualified'] and not report['domain_passed']
    assert not report['boundary_passed']


def test_reuses_pair_vscf_and_double_counting_energy():
    q=np.linspace(-4,4,41);v=50*q*q;pair=.2*q[:,None]**2*q[None,:]**2
    result=solve_tabulated_pair_vscf([q,q],[v,v],[50.,50.],points=41,
        pair_potentials={(0,1):dict(coordinates=(q,q),values=pair)})
    assert result.solution.iterations>1 and result.energy>100.
    assert result.fixed_point_residual<1e-7
    np.testing.assert_allclose(result.energy,sum(e[0] for e in result.solution.modal_energies)-result.solution.double_counting_energy)
    assert result.moments([(2,2)])[0]<.25


def test_pair_coverage_and_pure_increment_contract_are_enforced():
    q=np.linspace(-3,3,17);p=np.linspace(-1,1,5)
    record=dict(coordinates=(p,p),values=p[:,None]**2*p[None,:]**2)
    with pytest.raises(ValueError,match='pair support'):
        solve_tabulated_pair_vscf([q,q],[q*q,q*q],[1.,1.],pair_potentials={(0,1):record})
    record=dict(coordinates=(q,q),values=np.ones((17,17)))
    with pytest.raises(ValueError,match='origin cuts'):
        solve_tabulated_pair_vscf([q,q],[q*q,q*q],[1.,1.],pair_potentials={(0,1):record})


@pytest.mark.parametrize('failure',['extrapolate','complex','fraction','grid','modals'])
def test_invalid_or_unsupported_models_fail_explicitly(failure):
    grids,values,kinetic=harmonic();kwargs={}
    if failure=='extrapolate':kwargs['domains']=[(-7,7)]
    if failure=='complex':values=[values[0].astype(complex)+1j]
    if failure=='fraction':kwargs['boundary_fraction']=0
    if failure=='grid':grids=[grids[0][::-1]]
    if failure=='modals':kwargs['retained_modals']=True
    with pytest.raises(ValueError):solve_tabulated_pair_vscf(grids,values,kinetic,**kwargs)


def test_tabulated_modals_feed_the_native_lock_tensor_adapter():
    from matrix_rovib import LAMRotationSurface,contract_lam_tabulated_vscf_fields
    q,potential,kinetic=harmonic()
    state,report=qualify_tabulated_pair_vscf(q,potential,kinetic,
        domains=[[[-4,4]],[[-5,5]],[[-6,6]]],moment_tolerance=1e-4)
    path=np.linspace(-1,1,3)
    surface=LAMRotationSurface(coordinates=(path,),potential_MHz=path**2,
        F_MHz=np.ones((3,1,1)),rho=np.zeros((3,3,1)),R_MHz=np.broadcast_to(np.eye(3),(3,3,3)),periodic=(False,))
    specification=dict(frequencies_cm=np.full((3,1),100.),tensor_surfaces={'R_MHz':dict(
        coefficients=np.broadcast_to(np.stack([np.eye(3),.2*np.eye(3)]),(3,2,3,3)),
        active_powers=np.zeros((2,0),int),contracted_powers=[[0],[2]],
        reference='absolute',coefficient_frame='reference')})
    with pytest.raises(ValueError,match='qualified'):
        contract_lam_tabulated_vscf_fields(surface,specification,[state]*3)
    contracted=contract_lam_tabulated_vscf_fields(surface,specification,[state]*3,qualification_reports=[report]*3)
    np.testing.assert_allclose(contracted.R_MHz,np.broadcast_to(1.1*np.eye(3),(3,3,3)),atol=1e-7)
    assert contracted.metadata['tabulated_vscf_tensor_contraction']['numerical_qualification_passed']
    exploratory=contract_lam_tabulated_vscf_fields(surface,specification,[state]*3,require_qualified=False)
    assert not exploratory.metadata['tabulated_vscf_tensor_contraction']['numerical_qualification_passed']


def test_physical_field_observables_participate_in_qualification():
    q,potential,kinetic=harmonic()
    field=np.stack([q[0]**2,q[0]**4],axis=-1)
    evaluator=lambda state:state.contract_field((0,),(q[0],),field)
    state,report=qualify_tabulated_pair_vscf(q,potential,kinetic,
        domains=[[[-4,4]],[[-5,5]],[[-6,6]]],observable_evaluator=evaluator,observable_tolerance=1e-4)
    assert report['qualified'] and report['independent_domain_passed']
    np.testing.assert_allclose(evaluator(state),[.5,.75],atol=1e-5)


def test_native_adapter_rejects_double_contraction():
    # The existing production surface bridge already provides this metadata.
    from types import SimpleNamespace
    from matrix_rovib import contract_lam_tabulated_vscf_fields
    surface=SimpleNamespace(metadata={'tabulated_vscf_tensor_contraction':{'numerical_qualification_passed':True}})
    with pytest.raises(ValueError,match='already'):
        contract_lam_tabulated_vscf_fields(surface,{},[])
