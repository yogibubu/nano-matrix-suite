"""Fixed Galerkin contraction changes the operator, never the trial space."""
from dataclasses import replace
from pathlib import Path
import runpy
import numpy as np
import pytest
from matrix_rovib import solve_lam_basis,solve_lam_rotation


@pytest.mark.parametrize('shape,orders',[((12,),(3,)),((9,8),(3,2))])
def test_fixed_full_span_matches_recomputed_complete_eigenspace(shape,orders):
    factory=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fourier_lam.py')))['surface_model']
    surface=factory(shape,orders);basis=solve_lam_basis(surface,state_count=int(np.prod(shape)))
    changed=replace(surface,potential_MHz=1.3*surface.potential_MHz,F_MHz=.85*surface.F_MHz,
                    rho=.7*surface.rho,R_MHz=1.04*surface.R_MHz)
    fixed=solve_lam_rotation(changed,j_values=[0,1,3],lam_state_count=int(np.prod(shape)),lam_basis=basis,reproject_lam_core=True)
    moving=solve_lam_rotation(changed,j_values=[0,1,3],lam_state_count=int(np.prod(shape)))
    assert fixed.basis is basis
    for j in fixed.blocks:
        np.testing.assert_allclose(fixed.blocks[j].energies_MHz,moving.blocks[j].energies_MHz,atol=1.e-7,rtol=0)


@pytest.mark.parametrize('path,value',[
    ('potential.scale',.73),('F.scale',1.19),('rho.scale',.79),('R.0.0.scale',.81),
])
def test_fixed_span_analytic_response_matches_independent_displaced_spectra(path,value):
    from matrix_rovib.lam_global_fit import _backend,_measure
    surface,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    rho=np.array(surface.rho,copy=True);rho[...,0,0]=.12;surface=replace(surface,rho=rho)
    request['lam_states']=7;request['variables']=[dict(path=path,initial=1.,scale=.1)]
    request['options'].update(lam_contraction='fixed',basis_response_states=20)
    b=_backend(surface,request);x=np.array([value]);pred,j,_=_measure(b,x,derivatives=True)
    step=1.e-5
    numerical=(_measure(b,x+step,derivatives=False)[0]-_measure(b,x-step,derivatives=False)[0])/(2*step)
    np.testing.assert_allclose(j[:,0],numerical,rtol=2.e-5,atol=2.e-5)
    assert b['options']['basis_response_states']==0
    assert b['predict'](x)[2].basis is b['predict'](b['x0'])[2].basis
    # The optimizer may promote only accepted points. Promotion must retain
    # original observable identities and the same frozen variational span.
    assert b['promote_accepted'](x)
    after,after_j,_=_measure(b,x,derivatives=True)
    np.testing.assert_allclose(after,pred,atol=1.e-8)
    np.testing.assert_allclose(after_j,j,atol=1.e-7)
    assert not b['promote_accepted'](x)


def test_fixed_projection_requires_explicit_basis():
    surface,_=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    with pytest.raises(ValueError,match='explicit basis'):
        solve_lam_rotation(surface,j_values=[0],lam_state_count=3,reproject_lam_core=True)


def test_translation_labels_use_physical_mixed_radix_sectors():
    from matrix_rovib.lam_external_labels import product_translation_sector
    assert product_translation_sector((0,1),(3,3))==1
    assert product_translation_sector((1,1),(3,3))==4
    assert product_translation_sector((1,-1),(3,3))==5
    assert product_translation_sector((1,2,3),(2,3,5))==28


def test_erham_labels_resolve_the_declared_band_and_inverted_doublet():
    from types import SimpleNamespace as S
    from matrix_rovib.lam_external_labels import resolve_lam_erham_level
    levels=[S(index=0,energy_MHz=-100.,symmetry_sector=1,torsional_state=0,Ka=1,Kc=2),
            S(index=1,energy_MHz=10.,symmetry_sector=1,torsional_state=1,Ka=1,Kc=1),
            S(index=2,energy_MHz=20.,symmetry_sector=1,torsional_state=1,Ka=1,Kc=2)]
    result=S(blocks={2:S(levels=levels)})
    lower=resolve_lam_erham_level(result,J=2,label=2,translation_labels=(0,1),orders=(3,3),torsional_state=1)
    upper=resolve_lam_erham_level(result,J=2,label=3,translation_labels=(0,1),orders=(3,3),torsional_state=1)
    assert lower.index==1 and upper.index==2


@pytest.mark.parametrize('family,count',[('quartic',5),('sextic',7)])
def test_affine_rotational_distortion_derivatives_are_exact(family,count):
    from matrix_rovib.lam_global_fit import _backend,_measure
    surface,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    surface=replace(surface,**{family+'_distortion_MHz':np.ones(surface.grid_shape+(count,))})
    request['variables']=[dict(path=f'{family}.0.scale',initial=-.001,scale=.005,lower=-1.,upper=1.)]
    request['options']['lam_contraction']='fixed';b=_backend(surface,request);x=b['x0']
    _,j,_=_measure(b,x,derivatives=True);h=1.e-5
    numerical=(_measure(b,x+h,derivatives=False)[0]-_measure(b,x-h,derivatives=False)[0])/(2*h)
    np.testing.assert_allclose(j[:,0],numerical,atol=1.e-6,rtol=1.e-6)


def test_fixed_constant_two_motion_product_rule_with_nonunit_scales():
    from matrix_rovib.lam_global_fit import _backend, _measure
    factory=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fourier_lam.py')))['surface_model']
    surface=factory((9,8),(3,2))
    f=np.broadcast_to(np.array([[210.,-7.],[-7.,180.]]),surface.grid_shape+(2,2)).copy()
    rho=np.broadcast_to(np.array([[.12,-.08],[.04,.06],[0.,0.]]),surface.grid_shape+(3,2)).copy()
    surface=replace(surface,F_MHz=f,rho=rho)
    paths=['F.scale','F.0.1.scale','rho.scale','rho.1.0.scale',
           'potential.fourier.sin,sin.3,2','R.fourier.cos,constant.3,0.0.0']
    x=np.array([1.13,.91,.82,1.07,2.,.3])
    request=dict(schema='matrix.lock.lam_spectral_fit.v1',lam_states=18,levels_per_j=16,
        observations=[dict(frequency_MHz=100.,uncertainty_MHz=.1,
            lower=dict(J=0,reference_index=0),upper=dict(J=1,reference_index=i)) for i in range(10)],
        variables=[dict(path=p,initial=float(v),scale=.1,lower=-10.,upper=10.) for p,v in zip(paths,x)],
        options=dict(lam_contraction='fixed',basis_response_states=0,tracking='overlap'))
    backend=_backend(surface,request)
    _,jac,_=_measure(backend,x,derivatives=True)
    for k in range(len(x)):
        step=np.zeros(len(x));step[k]=1.e-5
        numerical=(_measure(backend,x+step,derivatives=False)[0]-_measure(backend,x-step,derivatives=False)[0])/(2.e-5)
        np.testing.assert_allclose(jac[:,k],numerical,rtol=2.e-5,atol=2.e-5)
