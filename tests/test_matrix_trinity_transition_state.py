"""Analytic saddle limits, independent complex scaling, resonances and input gates."""
from itertools import permutations
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.special import expit
from matrix_trinity import (
    TransitionStateField, solve_transition_state_normal_form,
    transition_state_channel_matrix, transition_state_transmission,
    transition_state_transform_operator, run_transition_state_workflow,
)


def scalar(cubic=0., quartic=0.):
    return TransitionStateField([-10.], np.full((1,)*3, cubic), np.full((1,)*4, quartic))


@pytest.mark.parametrize('cubic,quartic', [(0., 0.), (0., 24.), (6., 0.), (6., 24.), (-6., -24.)])
def test_analytic_one_dimensional_quantum_saddle(cubic, quartic):
    result = solve_transition_state_normal_form(scalar(cubic, quartic))
    a, b = cubic/6, quartic/24
    for action in (-.4, 0., .7):
        expected = 10*action+(1.5*b+15*a*a/40)*action**2-3*b/8-7*a*a/160
        actual = transition_state_channel_matrix(result, action, np.empty((1,0), int))
        np.testing.assert_allclose(actual, [[expected]], atol=1e-12)


def test_exact_parabolic_transmission_and_local_bracket():
    result = solve_transition_state_normal_form(scalar())
    output = transition_state_transmission(result, 3., np.empty((1,0), int))
    np.testing.assert_allclose(output['probabilities'], [expit(2*np.pi*.3)])
    with pytest.raises(ValueError, match='outside'):
        transition_state_transmission(result, 30., np.empty((1,0), int))
    curved = solve_transition_state_normal_form(scalar(quartic=240.))
    with pytest.raises(ValueError, match='monotonicity'):
        transition_state_transmission(curved, 0., np.empty((1,0), int))


def test_coupled_saddle_matches_independent_complex_scaled_rspt():
    # Direct matrix algebra on two padded oscillators, with bilinear (not
    # absolute-square) virtual products after the outgoing complex rotation.
    lam, omega = 11., 7.
    f3 = np.zeros((2,)*3); f4 = np.zeros((2,)*4)
    for ids, value in [((0,0,0), .8), ((0,1,1), 1.2), ((0,0,1), .7), ((1,1,1), .9)]:
        for key in set(permutations(ids)): f3[key] = value
    for ids, value in [((0,0,0,0), 1.3), ((0,0,1,1), .6), ((1,1,1,1), .4)]:
        for key in set(permutations(ids)): f4[key] = value
    g1 = np.zeros_like(f3); g2 = np.zeros_like(f4)
    g1[0,0,0] = .17; g2[0,0,0,0] = .13
    field = TransitionStateField([-lam,omega], f3, f4, g1, g2)
    result = solve_transition_state_normal_form(field)
    dim = 9
    lower = np.diag(np.sqrt(np.arange(1,dim)), 1)
    q = (lower+lower.T)/np.sqrt(2); p = (lower-lower.T)/np.sqrt(2)/1j
    qr = np.kron(q, np.eye(dim))*np.exp(1j*np.pi/4)
    pr = np.kron(p, np.eye(dim))*np.exp(-1j*np.pi/4)
    qb = np.kron(np.eye(dim), q)
    v3 = (.8/6*qr@qr@qr+1.2/2*qr@qb@qb+.7/2*qr@qr@qb
          +.9/6*qb@qb@qb+.17/2*pr@qr@pr)
    v4 = (1.3/24*qr@qr@qr@qr+.6/4*qr@qr@qb@qb
          +.4/24*qb@qb@qb@qb+.13/4*pr@qr@qr@pr)
    energies = np.array([-1j*lam*(r+.5)+omega*(b+.5) for r in range(dim) for b in range(dim)])
    for nr, nb in [(0,0), (1,0), (0,1), (1,2)]:
        idx = nr*dim+nb
        ref = energies[idx]+v4[idx,idx]+sum(v3[idx,k]*v3[k,idx]/(energies[idx]-e)
                                          for k,e in enumerate(energies) if k != idx)
        samples = [transition_state_channel_matrix(result, x, [[nb]])[0,0] for x in [-1.,0.,1.]]
        a = samples[1]; b = (samples[2]-samples[0])/2; c = (samples[2]+samples[0])/2-a
        action = -1j*(nr+.5)
        np.testing.assert_allclose(a+b*action+c*action**2, ref, atol=2e-12)


def test_stable_fermi_resonance_is_retained_in_channel_matrix():
    f3 = np.zeros((3,)*3)
    for key in set(permutations((1,1,2))):f3[key] = 6.
    result = solve_transition_state_normal_form(TransitionStateField([-100.,40.,80.],f3,np.zeros((3,)*4)))
    matrix = transition_state_channel_matrix(result, 0., [[2,0],[0,1]])
    np.testing.assert_allclose(matrix[0,1], 1.5, atol=1e-12)
    assert result.diagnostics['retained_bath_resonances']
    assert all(k[0] == k[1] for k in result.polynomial)


def test_operator_transform_and_empty_bath():
    result = solve_transition_state_normal_form(scalar())
    operator = transition_state_transform_operator(result, ((((0, ('q',)),), 1.),))
    assert not operator['first_order'] and not operator['second_order']
    assert operator['total'] == operator['bare']


@pytest.mark.parametrize('frequencies', [[10.],[-10.,-20.],[-10.,0.],[-10.,np.nan]])
def test_index_one_validation(frequencies):
    n = len(frequencies)
    with pytest.raises(ValueError, match='exactly one'):
        TransitionStateField(frequencies,np.zeros((n,)*3),np.zeros((n,)*4))


def test_workflow_and_resource_guards():
    path = Path(__file__).resolve().parents[1]/'examples/trinity/transition_state/coupled_saddle.json'
    request = json.loads(path.read_text())
    result = run_transition_state_workflow(request)
    assert result['result']['diagnostics']['quartic_coverage'] == 'semidiagonal_model'
    assert len(result['result']['transmission']) == 2
    request['unexpected'] = 1
    with pytest.raises(ValueError, match='unknown'):run_transition_state_workflow(request)
    result = solve_transition_state_normal_form(scalar())
    with pytest.raises(MemoryError):
        transition_state_channel_matrix(result, 0., np.empty((1,0),int), maximum_dense_bytes=1)


def test_native_signed_wilson_gf_adapter():
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
    source = SonicVPT2Input(np.diag([-500.**2,300.**2])/HESSIAN_EIGENVALUE_TO_CM**2,
                           np.zeros((2,)*3),np.zeros((2,)*4),np.eye(2),
                           np.zeros((2,)*3),np.zeros((2,)*4),0.)
    field = TransitionStateField.from_trinity(source)
    np.testing.assert_allclose(field.signed_frequencies_cm, [-500.,300.])
    result = solve_transition_state_normal_form(field)
    np.testing.assert_allclose(transition_state_channel_matrix(result, .2, [[0],[1]]),
                               np.diag([250.,550.]))


def test_degenerate_bath_rotation_preserves_channel_spectrum():
    n = 3; f3 = np.zeros((n,)*3); f4 = np.zeros((n,)*4)
    for key in set(permutations((0,1,1))):f3[key] = 4.
    f4[1,1,1,1] = 3.; f4[2,2,2,2] = 1.
    rotation = np.eye(n); angle = .37
    rotation[1:,1:] = [[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]
    transformed3 = np.einsum('abc,ai,bj,ck->ijk',f3,rotation,rotation,rotation)
    transformed4 = np.einsum('abcd,ai,bj,ck,dl->ijkl',f4,rotation,rotation,rotation,rotation)
    basis = [[a,b] for a in range(3) for b in range(3-a)]
    first = solve_transition_state_normal_form(TransitionStateField([-100.,40.,40.],f3,f4))
    second = solve_transition_state_normal_form(TransitionStateField([-100.,40.,40.],transformed3,transformed4))
    for action in [-.3,0.,.4]:
        a = np.linalg.eigvalsh(transition_state_channel_matrix(first,action,basis))
        b = np.linalg.eigvalsh(transition_state_channel_matrix(second,action,basis))
        np.testing.assert_allclose(a,b,atol=2e-11)


def test_cli_transition_state(tmp_path):
    from matrix_core import cli
    source = Path(__file__).resolve().parents[1]/'examples/trinity/transition_state/coupled_saddle.json'
    output = tmp_path/'result.json'
    assert cli.main(['trinity','transition-state',str(source),'--out',str(output)]) == 0
    assert json.loads(output.read_text())['schema'] == 'matrix.trinity.transition_state_result.v1'
