"""General spectral continuation: physical spectra, restart and finite failure."""
import numpy as np
import pytest
from matrix_rovib.subspace_transport import continue_spectral_coupling


def model():
    return np.array([0.,1.,2.3]),np.array([[.1,.2,.04],[.2,-.2,.12],[.04,.12,.08]])


def test_preserves_physical_eigenpairs_and_tracks_all_selected_labels():
    e,v=model();a=continue_spectral_coupling(e,v,initial_steps=2,minimum_state_overlap=.99)
    np.testing.assert_allclose(np.sort(a['values']),np.linalg.eigvalsh(np.diag(e)+v),atol=1e-12)
    np.testing.assert_allclose((np.diag(e)+v)@a['vectors'],a['vectors']*a['values'],atol=1e-12)
    assert a['minimum']>=.99 and a['rejected']>0 and a['position']==1


def test_complex_hermitian_coupling_and_step_refinement():
    e,v=model();v=v.astype(complex);v[0,1]=.2j;v[1,0]=-.2j
    a=continue_spectral_coupling(e,v,initial_steps=4)
    b=continue_spectral_coupling(e,v,initial_steps=16)
    np.testing.assert_allclose(a['values'],b['values'],atol=1e-12)
    np.testing.assert_allclose(abs(a['vectors'].conj().T@b['vectors']),np.eye(3),atol=1e-12)


def test_checkpoint_resume_does_not_restart_completed_steps():
    e,v=model();saved=[]
    class Interrupted(Exception):pass
    def checkpoint(s):
        saved.append(s)
        if s['accepted']==2:raise Interrupted
    with pytest.raises(Interrupted):continue_spectral_coupling(e,v,initial_steps=8,checkpoint=checkpoint)
    a=continue_spectral_coupling(e,v,initial_steps=8,resume=saved[-1])
    b=continue_spectral_coupling(e,v,initial_steps=8)
    np.testing.assert_allclose(a['values'],b['values'],atol=1e-12)
    assert a['accepted']==b['accepted'] and a['accepted']>2
    with pytest.raises(ValueError,match='restart'):
        continue_spectral_coupling(e,v*2,initial_steps=8,resume=saved[-1])


def test_unresolved_degenerate_individual_labels_are_not_accepted():
    with pytest.raises(RuntimeError,match='unresolved'):
        continue_spectral_coupling([0.,0.],[[0.,1.],[1.,0.]],minimum_step=1/128)


def test_attempt_budget_is_finite_and_no_success_checkpoint_is_fabricated():
    e,v=model()
    with pytest.raises(RuntimeError,match='budget'):
        continue_spectral_coupling(e,v,initial_steps=8,maximum_attempts=1)


@pytest.mark.parametrize('kwargs',[{'initial_steps':0},{'maximum_attempts':True},
    {'minimum_state_overlap':1.1},{'minimum_step':0.},{'diagnostic_indices':[8]},
    {'diagnostic_indices':[]},{'gap_tolerance':-1.}])
def test_invalid_controls_are_rejected(kwargs):
    e,v=model()
    with pytest.raises(ValueError):continue_spectral_coupling(e,v,**kwargs)


def test_nonhermitian_or_nonfinite_input_is_rejected():
    with pytest.raises(ValueError):continue_spectral_coupling([0.,1.],[[0.,1.],[0.,0.]])
    with pytest.raises(ValueError):continue_spectral_coupling([0.,np.nan],np.eye(2))
