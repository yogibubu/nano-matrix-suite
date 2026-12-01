"""Independent stable-sector and reactive Weyl limits of partial normal forms."""
from itertools import permutations
import numpy as np
import pytest
from matrix_trinity.transition_state import TransitionStateField, transition_state_channel_matrix
from matrix_trinity.reactive_normal_form import reaction_only_normal_form


def test_all_stable_cubic_and_quartic_terms_survive():
    c = np.zeros((3,)*3); q = np.zeros((3,)*4)
    for k in set(permutations((1, 1, 2))): c[k] = 6.
    q[2, 2, 2, 2] = 24.
    result = reaction_only_normal_form(TransitionStateField([-100., 7., 23.], c, q))
    # No resonance at 2*7 = 23: this term must nevertheless remain explicit.
    m = transition_state_channel_matrix(result, 0., [[2, 0], [0, 1]])
    np.testing.assert_allclose(m[0, 1], 1.5, atol=1e-12)
    # <n|q^4|n> = 3*(2n^2+2n+1)/4; no stable cubic second-order correction.
    np.testing.assert_allclose(np.diag(m), [2.5*7+.5*23+.75, .5*7+1.5*23+3.75])
    assert not result.generator_cubic and not result.generator_quartic
    assert result.diagnostics['all_stable_couplings_retained']


def test_reactive_quantum_quartic_keeps_weyl_constant():
    result = reaction_only_normal_form(TransitionStateField([-10.], np.zeros((1,)*3), np.full((1,)*4, 24.)))
    for action in (-.4, 0., .7):
        m = transition_state_channel_matrix(result, action, np.empty((1, 0), int))
        np.testing.assert_allclose(m, [[10*action+1.5*action**2-3/8]], atol=1e-12)
    with pytest.raises(ValueError, match='fixes its window'):
        reaction_only_normal_form(result.field, resonance_window_cm=1.)


def test_retained_stable_perturbation_recovers_full_normal_form():
    from dataclasses import replace
    from matrix_trinity.transition_state import solve_transition_state_normal_form
    c=np.zeros((2,)*3);q=np.zeros((2,)*4)
    for indices,value in [((0,0,0),.8),((0,1,1),1.2),((0,0,1),.7),((1,1,1),.9)]:
        for k in set(permutations(indices)):c[k]=value
    for indices,value in [((0,0,0,0),1.3),((0,0,1,1),.6),((1,1,1,1),.4)]:
        for k in set(permutations(indices)):q[k]=value
    field=TransitionStateField([-11.,7.],c,q)
    partial=reaction_only_normal_form(field);full=solve_transition_state_normal_form(field)
    basis=np.arange(9)[:,None]; action=.37
    v3=transition_state_channel_matrix(replace(partial,polynomial=partial.normal_cubic),action,basis)
    v4=transition_state_channel_matrix(replace(partial,polynomial=partial.normal_quartic),action,basis)
    for n in (0,1,2):
        energy=11*action+7*(n+.5)+v3[n,n]+v4[n,n]
        energy+=sum(abs(v3[m,n])**2/(7*(n-m)) for m in range(9) if m!=n)
        expected=transition_state_channel_matrix(full,action,[[n]])[0,0]
        np.testing.assert_allclose(energy,expected,atol=2e-12)
