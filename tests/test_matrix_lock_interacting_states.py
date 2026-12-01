import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_rovib.contracted_rovib import (
    ContractedRovibModel, ContractedVibrationalState, ContractedVibrationalCoupling,
    contracted_coupling_matrix, retain_contracted_manifold, solve_contracted_rovib,
)
from matrix_rovib.native_rotor import NativeRotorParameters
from matrix_trinity.contracted_coriolis import contract_modal_coriolis


def model():
    rotor = NativeRotorParameters(10., 8., 6.)
    return ContractedRovibModel(tuple(ContractedVibrationalState(str(i), e, rotor)
        for i, e in enumerate((0., 0.01, 90., 500.))), (
            ContractedVibrationalCoupling(0, 1, 0., 'Coriolis', (2,), 3.),
            ContractedVibrationalCoupling(1, 2, 2., 'DD')))


def test_coriolis_closure_uses_declared_J_range_and_is_transitive():
    m = model()
    small, report = retain_contracted_manifold(m, [0], j_values=[0])
    assert report['original_indices'] == [0]
    full, report = retain_contracted_manifold(m, [0], j_values=[0, 1, 2])
    assert report['original_indices'] == [0, 1, 2]
    assert len(small.states) == 1
    # Exactly disconnected fourth state can be removed without changing roots.
    for a, b in zip(solve_contracted_rovib(m, j_values=[0, 2]).blocks,
                    solve_contracted_rovib(full, j_values=[0, 2]).blocks, strict=True):
        assert a.energies_MHz[:len(b.energies_MHz)] == pytest.approx(b.energies_MHz)


def test_complex_phase_covariance_roundtrip_and_ordered_adjoint():
    m = model()
    copy = ContractedRovibModel.from_dict(json.loads(json.dumps(m.to_dict())))
    phased = replace(m, couplings=tuple(replace(c, value_MHz=-c.value_MHz,
        imaginary_MHz=-c.imaginary_MHz) if c.left == 0 else c for c in m.couplings))
    reference = solve_contracted_rovib(m, j_values=[2]).blocks[0]
    for candidate in (copy, phased):
        block = solve_contracted_rovib(candidate, j_values=[2]).blocks[0]
        assert block.hermiticity_error_MHz == 0
        assert block.energies_MHz == pytest.approx(reference.energies_MHz)
    c = replace(m.couplings[0], rotation_word=(0, 1))
    assert not np.allclose(contracted_coupling_matrix(m, c, 2),
                           contracted_coupling_matrix(m, c, 2).conj().T)


def test_modal_metric_contraction_is_analytic_before_projection():
    states = [(0, 0), (1, 1), (2, 0), (1, 0), (0, 1)]
    g = np.zeros((5, 5, 2))
    g[0, 2, 1] = g[2, 0, 1] = 4.
    g[1, 2, 0] = g[2, 1, 0] = -2.
    g[0, 3, 0] = g[3, 0, 0] = 3.
    c = contract_modal_coriolis(states, g)
    assert c[0, 0, 1] == pytest.approx(-1j)
    assert c[1, 0, 2] == pytest.approx(-1.5j*np.sqrt(2))
    assert c == pytest.approx(c.conj().swapaxes(-1, -2))
    assert np.diagonal(c, axis1=1, axis2=2) == pytest.approx(0)
    # Arbitrary phase of one normal mode changes state phases, not spectrum.
    phases = (-1.)**np.asarray(states)[:, 0]
    flipped = g.copy()
    for i in range(5):
        for j in range(5):
            for k in range(2):
                flipped[i, j, k] *= (-1.)**((i == 0)+(j == 0)+(k == 0))
    assert contract_modal_coriolis(states, flipped) == pytest.approx(c*phases[None, :, None]*phases[None, None, :])
    with pytest.raises(MemoryError):
        contract_modal_coriolis(states, g, maximum_bytes=1)


@pytest.mark.parametrize('js', [[], [-1], [0.5], [True]])
def test_manifold_rejects_invalid_angular_range(js):
    with pytest.raises(ValueError):
        retain_contracted_manifold(model(), [0], j_values=js)


def test_trinity_native_handoff_uses_metric_and_requires_deperturbed_rotors():
    from matrix_rovib.lock_contracted import build_lock_contracted_model, CM_TO_MHZ
    states = ((1, 0), (0, 1))
    gvpt2 = SimpleNamespace(states=states, frequencies_cm=[10., 11.],
                            deperturbed_cm=[10., 11.], blocks=())
    g = np.zeros((5, 5, 2))
    g[0, 2, 1] = g[2, 0, 1] = .01
    rovib = SimpleNamespace(alpha_cm=np.zeros((2, 3)), ground_b_cm=np.array([1., .8, .6]), metric_first_cm=g)
    m = build_lock_contracted_model(gvpt2, rovib, diabatic_rotational_constants_cm=[[1., .8, .6]]*2)
    assert len(m.couplings) == 1
    assert m.couplings[0].imaginary_MHz == pytest.approx(.005*CM_TO_MHZ)
    assert m.couplings[0].rotation_word == (0,)
    with pytest.raises(ValueError, match='double counting'):
        build_lock_contracted_model(gvpt2, rovib, coriolis_matrices_cm=contract_modal_coriolis(states, g))


def test_public_interaction_interfaces():
    import matrix_rovib as lock
    from matrix_rovib import api
    import matrix_trinity as trinity
    assert lock.retain_contracted_manifold is retain_contracted_manifold
    assert api.retain_contracted_manifold is retain_contracted_manifold
    assert trinity.contract_modal_coriolis is contract_modal_coriolis


def test_degenerate_complex_partner_basis_allows_diagonal_coriolis():
    rotor = NativeRotorParameters(10., 8., 6.)
    states = tuple(ContractedVibrationalState(str(i), 20., rotor) for i in range(2))
    real_partners = ContractedRovibModel(states, (ContractedVibrationalCoupling(0, 1, 0., 'Coriolis', (0,), 2.),))
    complex_partners = ContractedRovibModel(states, (
        ContractedVibrationalCoupling(0, 0, -2., 'Coriolis', (0,)),
        ContractedVibrationalCoupling(1, 1, 2., 'Coriolis', (0,))))
    a = solve_contracted_rovib(real_partners, j_values=[3]).blocks[0]
    b = solve_contracted_rovib(complex_partners, j_values=[3]).blocks[0]
    assert a.energies_MHz == pytest.approx(b.energies_MHz)
