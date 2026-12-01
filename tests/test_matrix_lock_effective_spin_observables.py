from dataclasses import replace
import numpy as np
import pytest

from tests.test_matrix_lock_native_spin_effective import problem
from matrix_rovib.native_spin_effective import build_native_lam_spin_operator, reduce_native_spin_operator
from matrix_rovib.spin_effective_observables import (
    native_spin_dipole_operators,native_spin_effective_dipoles,native_spin_effective_spectrum,
)
from matrix_rovib.spin_reduction_control import qualify_native_spin_reduction
from matrix_rovib import solve_spin_hyperfine_lam_rotation,spin_hyperfine_lam_transitions


def setup(two_S=1):
    surface,lam,model=problem(two_S)
    dipole=np.ones(surface.grid_shape+(3,));dipole[...,0]+=.1*np.cos(surface.coordinates[0])
    return replace(surface,dipole_au=dipole),lam,model


@pytest.mark.parametrize('spin',[0,1,2])
def test_effective_dipoles_and_spectra_have_exact_full_space_limit(spin):
    surface,lam,model=setup(spin)
    exact=solve_spin_hyperfine_lam_rotation(surface,lam,model,f_max=1.5,
        assembly_backend='python',diagonalizer_backend='numpy')
    blocks={b.two_F:build_native_lam_spin_operator(surface,lam,model,two_F=b.two_F) for b in exact.blocks}
    models={f:reduce_native_spin_operator(b,range(len(b.basis)),maximum_order=2) for f,b in blocks.items()}
    raw=native_spin_dipole_operators(surface,lam,blocks.values())
    effective=native_spin_effective_dipoles(surface,lam,models)
    for key,mu in raw.items():
        w=models[key[0]].embedding();v=models[key[1]].embedding()
        np.testing.assert_allclose(effective[key],w.conj().T@mu@v,atol=1e-12)
        assert np.sum(abs(effective[key])**2)==pytest.approx(np.sum(abs(mu)**2),rel=1e-12)
    result,lines=native_spin_effective_spectrum(surface,lam,models)
    reference=spin_hyperfine_lam_transitions(surface,lam,exact)
    for a,b in zip(result.blocks,exact.blocks,strict=True):
        np.testing.assert_allclose(a.energies_MHz,b.energies_MHz,atol=1e-8)
    assert sum(l.line_strength_D2 for l in lines)==pytest.approx(sum(l.line_strength_D2 for l in reference),rel=1e-9)


def test_order_matching_and_E1_rules():
    surface,lam,model=setup()
    block=build_native_lam_spin_operator(surface,lam,model,two_F=2)
    partial=reduce_native_spin_operator(block,[0,1,2],maximum_order=4)
    a=native_spin_effective_dipoles(surface,lam,{2:partial},order=1)[2,2]
    b=native_spin_effective_dipoles(surface,lam,{2:partial},order=4)[2,2]
    assert np.max(abs(a-b))>1e-14
    with pytest.raises(ValueError):partial.embedding(order=5)
    # Forbidden total angular momenta have no dipole operator.
    blocks=[build_native_lam_spin_operator(surface,lam,model,two_F=f) for f in (0,4)]
    raw=native_spin_dipole_operators(surface,lam,blocks)
    assert (0,0) not in raw and (0,4) not in raw


def test_bounded_controller_certifies_reduction_against_full_reference():
    surface,lam,model=setup()
    result=qualify_native_spin_reduction(surface,lam,model,two_f_values=[0,2],
        frequency_budget_MHz=1e-5,strength_budget=1e-7,maximum_evaluations=8)
    assert result.report['qualified'] and result.report['reduction_qualified']
    assert result.report['full_reference_diagonalizations']==2
    assert result.report['evaluations']<=8
    assert result.report['history'][-1]['maximum_strength_error']<=1e-7


def test_controller_enlarges_whole_LAM_parents_and_labels_full_fallback():
    surface,lam,model=setup()
    adaptive=qualify_native_spin_reduction(surface,lam,model,two_f_values=[2],orders=(1,),
        frequency_budget_MHz=1e-10,strength_budget=1e-12,maximum_evaluations=4,fallback_full=False)
    assert len(adaptive.report['history'])>=2
    assert adaptive.report['history'][-1]['lam_parents']==[0,1]
    full=qualify_native_spin_reduction(surface,lam,model,two_f_values=[2],orders=(1,),
        frequency_budget_MHz=1e-8,strength_budget=1e-14,maximum_evaluations=1)
    assert full.report['qualified'] and not full.report['reduction_qualified']
    assert full.report['status']=='full_fallback' and full.order==0
    failed=qualify_native_spin_reduction(surface,lam,model,two_f_values=[2],orders=(1,),
        frequency_budget_MHz=1e-14,strength_budget=1e-14,maximum_evaluations=1,fallback_full=False)
    assert not failed.report['qualified']


def test_controller_checks_memory_before_dense_native_build(monkeypatch):
    surface,lam,model=setup()
    import matrix_rovib.spin_reduction_control as control
    monkeypatch.setattr(control,'build_native_lam_spin_operator',lambda *a,**k:pytest.fail('must guard before assembly'))
    with pytest.raises(MemoryError):
        qualify_native_spin_reduction(surface,lam,model,two_f_values=[2],frequency_budget_MHz=.1,
            strength_budget=.1,memory_budget_bytes=1)


def test_full_reference_cannot_certify_subprecision_budget():
    surface,lam,model=setup()
    result=qualify_native_spin_reduction(surface,lam,model,two_f_values=[2],
        frequency_budget_MHz=1e-18,strength_budget=1e-14,maximum_evaluations=1)
    assert not result.report['qualified']
    assert result.report['status']=='full_precision_limit'
