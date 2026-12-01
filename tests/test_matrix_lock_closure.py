from pathlib import Path
import runpy
import numpy as np
import pytest
from matrix_rovib.closure_diagnostics import diagnose_spectral_fit,grouped_spectral_residuals
from matrix_rovib.lam_qualification import converge_lam_basis,_evaluate


def problem():
    return runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()


def test_closure_diagnosis_distinguishes_experimental_and_augmented_rank():
    d=diagnose_spectral_fit([2.,-2.,0.],[[1.,1.],[1.,1.],[0.,1.]],
        [0.,0.],[-np.inf]*2,[np.inf]*2,[1.,1.],data_count=2)
    assert d['experimental']['rank']==1 and d['augmented']['rank']==2
    assert d['stationarity']['converged']
    assert d['whitened_data_rms']==2.


def test_closure_diagnosis_is_invariant_to_parameter_units():
    rng=np.random.default_rng(82);j=rng.normal(size=(10,3));r=rng.normal(size=10)
    units=np.array([1.e-9,1.e6,3.]);x=np.ones(3);lo=np.zeros(3);hi=np.ones(3)*2
    a=diagnose_spectral_fit(r,j,x,lo,hi,np.ones(3),data_count=8)
    b=diagnose_spectral_fit(r,j/units,x*units,lo*units,hi*units,units,data_count=8)
    np.testing.assert_allclose(a['experimental']['singular_values'],b['experimental']['singular_values'])
    assert a['bounds']==b['bounds']
    assert a['stationarity']['joint_correction_norm']==pytest.approx(b['stationarity']['joint_correction_norm'])


def test_groups_do_not_pool_training_with_validation():
    rows=grouped_spectral_residuals([0.,0.],[1.,10.],[1.,2.],['training','validation'],['A','A'])
    assert [r['rms_MHz'] for r in rows]==[1.,10.]
    assert rows[1]['weighted_rms']==5.


def test_capped_space_is_not_certified_as_full_representation():
    surface,request=problem()
    q=converge_lam_basis(surface,request,dict(axes=['lam_states'],maximum_lam_states=3,maximum_rounds=1))
    assert not q.report['converged']
    assert q.report['history'][0]['status']=='budget_exhausted'


def test_convergence_reports_l1_frequency_budget():
    surface,request=problem()
    q=converge_lam_basis(surface,request,dict(axes=['lam_states','grid'],maximum_rounds=4,
        frequency_budget_MHz=[1.e-3,2.e-3]))
    assert q.report['converged']
    assert q.report['numerical_budget']['maximum_budget_ratio']<=1.


def test_refinement_jacobian_keeps_original_nonunit_scale_fields():
    surface,request=problem()
    request['variables']=[dict(path='potential.scale',initial=.73,scale=.1)]
    request['options']['basis_response_states']=20
    a=_evaluate(surface,request)
    b=_evaluate(surface,request,reference=(a['solved'],surface,a['context']))
    np.testing.assert_allclose(a['jacobian'],b['jacobian'],rtol=1.e-10,atol=1.e-8)


@pytest.mark.parametrize('shape,orders',[((12,),(3,)),((9,8),(3,2))])
def test_full_symmetry_blocks_match_independent_dense_hamiltonian(shape,orders):
    factory=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fourier_lam.py')))['surface_model']
    from matrix_rovib.lam_rotation import solve_lam_rotation
    surface=factory(shape,orders)
    solved=solve_lam_rotation(surface,j_values=[1,3],lam_state_count=9,diagonalizer_backend='scipy')
    b=solved.basis
    for j,block in solved.blocks.items():
        # Include the same native quartic covariant field via production
        # factors; construct the complete matrix independently of sectors.
        from matrix_rovib.lam_fit import _projected_coupled_factors
        factors=_projected_coupled_factors(surface,b.vectors,j,b)
        h=sum(np.kron(left,right) for left,right in factors)
        expected=np.linalg.eigvalsh(h)
        np.testing.assert_allclose(block.energies_MHz,expected,rtol=0,atol=1.e-8)
        np.testing.assert_allclose(h@block.vectors,block.vectors*block.energies_MHz,rtol=0,atol=1.e-8)
        for sector in set(b.symmetry_sectors):
            primitive=np.repeat(np.asarray(b.symmetry_sectors)==sector,2*j+1)
            cols=np.array([lev.symmetry_sector==sector for lev in block.levels])
            weights=np.sum(abs(block.vectors[primitive][:,cols])**2,axis=0)
            np.testing.assert_allclose(weights,1.,atol=1.e-10)


def test_grid_refinement_preserves_translation_orders_and_nyquist_parity():
    from matrix_rovib.lam_qualification import _probe
    factory=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fourier_lam.py')))['surface_model']
    surface=factory((30,),(3,))
    refined,_=_probe(surface,dict(options={}), 'grid',dict(growth_factor=1.25,maximum_grid_sizes=[42]))
    assert refined.grid_shape==(42,)
    assert _probe(surface,dict(options={}), 'grid',dict(growth_factor=1.25,maximum_grid_sizes=[34])) is None


@pytest.mark.parametrize('budget',[0.,-1.,float('nan')])
def test_invalid_common_frequency_budget_is_rejected(budget):
    surface,request=problem()
    with pytest.raises(ValueError,match='budget'):
        converge_lam_basis(surface,request,dict(frequency_budget_MHz=budget))


def test_retained_span_continuity_is_basis_rotation_invariant_and_detects_loss():
    from matrix_rovib.closure_diagnostics import retained_space_continuity
    a=np.eye(4)[:,:2];u=np.array([[0.,1.],[-1.,0.]])
    assert retained_space_continuity(a,a@u)['continuous']
    assert retained_space_continuity(a,np.eye(4)[:,:3])['continuous']
    assert not retained_space_continuity(a,np.eye(4)[:,1:3])['continuous']
    assert not retained_space_continuity(a,np.eye(4)[:,:1])['continuous']


def test_refinement_must_exceed_the_actual_symmetry_closed_count():
    from matrix_rovib.lam_qualification import _probe
    surface,request=problem()
    request['lam_states']=2
    # A request for 2 may already retain 3 after a symmetry closure. The
    # budget of 3 cannot supply a new independent truncation comparison.
    assert _probe(surface,request,'lam_states',dict(maximum_lam_states=3),lam_state_count=3) is None
