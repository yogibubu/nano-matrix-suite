from dataclasses import replace
import numpy as np
import pytest
from matrix_rovib import LAMRotationSurface
from matrix_rovib.adaptive_couplings import NModeCouplingBlock,build_nmode_lam_surface,select_nmode_couplings


def problem():
    path=np.linspace(-1,1,5);active=np.array([-1.,0.,1.]);q,z=np.meshgrid(path,active,indexing='ij')
    frequencies=np.column_stack((40+2*path**2,60+path**2))
    potential=(10*q**2+30*z**2+.5*np.sum(frequencies,axis=1)[:,None])*29979.2458
    shape=potential.shape
    surface=LAMRotationSurface(coordinates=(path,active),potential_MHz=potential,
        F_MHz=np.broadcast_to(np.diag([50000.,70000.]),shape+(2,2)).copy(),
        rho=np.zeros(shape+(3,2)),R_MHz=np.broadcast_to(np.diag([1000.,700.,500.]),shape+(3,3)),periodic=(False,False))
    spec=dict(potential_reference='harmonic-transverse-zpe',active_dimension=1,active_grid=active,
        one_mode_coefficients_cm=[np.zeros((5,1)),np.zeros((5,1))],one_mode_powers=[[(4,)],[(4,)]],
        frequencies_cm=frequencies,maximum_quanta=4)
    blocks=[NModeCouplingBlock('important',active_pairs=((0,np.full((5,1),.1),((2,2),),0,0),)),
        NModeCouplingBlock('negligible',active_pairs=((1,np.full((5,1),1e-10),((2,2),),0,0),))]
    request=dict(schema='matrix.lock.lam_spectral_fit.v1',lam_states=15,variables=[],
        observations=[dict(label=str(k),lower=dict(J=0,reference_index=0),upper=dict(J=1,reference_index=k),
            frequency_MHz=0.,uncertainty_MHz=.01) for k in (3,18,33)])
    return surface,spec,blocks,request


def test_native_spectral_selection_omits_negligible_block():
    surface,spec,blocks,request=problem()
    result=select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=.01)
    assert result.report['qualified']
    assert result.report['selected_blocks']==['important']
    assert result.report['omitted_blocks']==['negligible']
    assert not result.report['experimental_data_used_for_selection']
    assert result.report['maximum_error_ratio']<=1


def test_vscf_surface_preserves_supplied_kinetics_and_prevents_double_counting():
    surface,spec,blocks,_=problem()
    contracted=build_nmode_lam_surface(surface,spec,blocks)
    assert contracted.F_MHz is surface.F_MHz
    assert contracted.R_MHz is surface.R_MHz
    assert np.max(abs(contracted.potential_MHz-surface.potential_MHz))>1
    with pytest.raises(ValueError,match='twice'):build_nmode_lam_surface(contracted,spec,blocks)
    bad=dict(spec,potential_reference='unknown')
    with pytest.raises(ValueError,match='harmonic transverse ZPE'):build_nmode_lam_surface(surface,bad,blocks)


def test_mandatory_prerequisite_blocks_are_retained():
    surface,spec,blocks,request=problem()
    blocks[0]=replace(blocks[0],prerequisites=('negligible',))
    result=select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=.01,mandatory_names=('important',))
    assert result.report['selected_blocks']==['important','negligible']
    assert result.report['qualified']


def test_exhausted_selection_budget_does_not_certify_missing_blocks():
    surface,spec,blocks,request=problem()
    result=select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=.01,maximum_evaluations=2)
    assert not result.report['qualified']
    assert result.report['evaluation_count']==2


def test_cyclic_coupling_prerequisites_rejected():
    surface,spec,blocks,request=problem()
    blocks=[replace(blocks[0],prerequisites=('negligible',)),replace(blocks[1],prerequisites=('important',))]
    with pytest.raises(ValueError,match='cyclic'):select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=.01)
