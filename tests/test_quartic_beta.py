"""Principal beta production and preservation of the independent control API."""
from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from matrix_rovib import (
    QuarticBetaPrimitives, QuarticBetaResult,
    centrifugal_response_reference_from_normal_operators,
    quartic_vibrational_betas,
)
from matrix_rovib.native_rotor import NativeRotorParameters, rotational_hamiltonian


def quadratic_rotor_field():
    # Exact oscillator at fixed Ja: E_v=(v+1/2)*sqrt(w*(w+t*Ja^2)).
    # Its v-dependent Ja^4 coefficient is -t^2/(8*w).
    n, w, t = 1, 200., .03
    b2 = np.zeros((n,n,3,3)); b2[0,0,0,0] = t
    B = np.array([3., 2., 1.]); kin = 1.
    m2 = np.zeros_like(b2); m2[0,0,0,0] = -kin*t/(2*B[0]**2)
    p = QuarticBetaPrimitives(
        [w], B, np.zeros((1,)*3), np.zeros((1,)*4),
        np.zeros((3,1,1)), np.zeros((1,3,3)), b2, np.zeros_like(b2),
        np.zeros((1,3,3)), m2, kin,
    )
    return p, -t*t/(8*w)


@pytest.mark.parametrize('reduction', ['A','S'])
def test_principal_beta_matches_exact_oscillator(reduction):
    p, expected = quadratic_rotor_field()
    direct = quartic_vibrational_betas(p, reduction=reduction)
    reference = quartic_vibrational_betas(p, reduction=reduction, method='reference')
    np.testing.assert_allclose(direct.beta_cm, [[0,0,expected,0,0]], atol=1e-18)
    np.testing.assert_allclose(reference.beta_cm, direct.beta_cm, atol=1e-18)
    np.testing.assert_allclose(sum(direct.parts_cm.values()), direct.beta_cm, atol=1e-18)


def test_input_preserves_four_distinct_quartic_and_copies_inputs():
    n=4; f4=np.zeros((n,)*4)
    for word in permutations(range(n)):
        f4[word]=.123
    p=QuarticBetaPrimitives(
        np.arange(n)+100., [3.,2.,1.], np.zeros((n,)*3), f4,
        np.zeros((3,n,n)), np.zeros((n,3,3)),
        np.zeros((n,n,3,3)), np.zeros((n,n,3,3)),
    )
    f4[...] = 0
    assert np.count_nonzero(p.quartic_cm) == 1
    assert .123 in p.quartic_cm
    assert not p.quartic_cm.flags.writeable


def test_exact_degeneracy_retains_coupled_route():
    p,_=quadratic_rotor_field()
    with pytest.raises(ValueError,match='symmetric rotor'):
        quartic_vibrational_betas(replace(p,rotation_cm=[3.,1.,1.]))
    with pytest.raises(MemoryError,match='budget'):
        quartic_vibrational_betas(p,method='reference',maximum_workspace_bytes=1)


def test_lock_state_shift_has_correct_sign_and_reduction():
    values=np.array([[.001,.002,.003,.004,.005]])
    r=QuarticBetaResult(values,(0,),('DJ','DJK','DK','d1','d2'),'S','algebraic',{})
    ground=NativeRotorParameters(30000.,20000.,10000.,quartic_MHz=(1.,2.,3.,4.,5.))
    excited=r.apply_to_lock(ground,[2])
    np.testing.assert_allclose(excited.quartic_MHz,np.array(ground.quartic_MHz)-2*r.beta_MHz[0])
    assert ground.quartic_MHz == (1.,2.,3.,4.,5.)
    assert np.isfinite(rotational_hamiltonian(excited,3)).all()
    with pytest.raises(ValueError,match='occupations'):
        r.apply_to_lock(ground,[.5])
    with pytest.raises(ValueError,match='matching Watson'):
        r.apply_to_lock(replace(ground,reduction='A'),[1])


def test_existing_general_control_is_called_unchanged(monkeypatch):
    import matrix_rovib.centrifugal_response as owner
    sentinel=object();calls=[]
    def control(*args,**kwargs):
        calls.append((args,kwargs));return sentinel
    monkeypatch.setattr(owner,'centrifugal_response_from_normal_operators',control)
    assert centrifugal_response_reference_from_normal_operators('field',excited_states=(1,)) is sentinel
    assert calls == [(('field',),{'excited_states':(1,)})]
