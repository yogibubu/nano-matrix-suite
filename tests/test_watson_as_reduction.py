"""Regression controls for the spectroscopic Watson bases in isolated LOCK states."""
import numpy as np
import pytest


@pytest.mark.parametrize("representation,zxy", [("Ir", (0, 1, 2)), ("IIr", (1, 2, 0)), ("IIIr", (2, 0, 1))])
def test_s_basis_has_spectroscopic_octic_and_sextic_ladders(representation, zxy):
    from matrix_rovib.native_rotor import angular_momentum_operators, centrifugal_distortion_operators

    axes = angular_momentum_operators(5, "Ir")
    z, x, y = (axes[i] for i in zxy)
    j2 = 30 * np.eye(11)
    u = [np.linalg.matrix_power(x + 1j*y, 2*m) +
         np.linalg.matrix_power(x - 1j*y, 2*m) for m in range(1, 5)]
    ops = centrifugal_distortion_operators(5, "S", representation, convention="spectroscopic")
    np.testing.assert_allclose(ops[2], np.linalg.matrix_power(z, 4), atol=1e-12)
    np.testing.assert_allclose(ops[9:12], (j2 @ j2 @ u[0], j2 @ u[1], u[2]), atol=1e-9)
    np.testing.assert_allclose(ops[17:], (j2 @ j2 @ j2 @ u[0], j2 @ j2 @ u[1],
                                         j2 @ u[2], u[3]), atol=1e-8)


@pytest.mark.parametrize("rep,abc", [("Ir", (12., 5., 3.)), ("IIr", (12., 5., 3.)), ("IIIr", (12., 9., 3.))])
@pytest.mark.parametrize("reduction", ["A", "S"])
def test_watson_contact_reproduces_unreduced_levels_as_an_angular_series(rep, abc, reduction):
    from matrix_rovib import reduce_watson_series
    from matrix_rovib.native_rotor import angular_momentum_operators, rotational_hamiltonian

    words = {
        0: {2: {(i, i): a for i, a in enumerate(abc)}},
        1: {2: {(1, 1): .09, (2, 2): -.04}},
        2: {4: {(1,)*4: .2, (0,)*4: -.1, (0, 1, 1, 1): .03, (1, 1, 1, 0): .03}},
        4: {6: {(2,)*6: .008}},
        6: {8: {(1,)*8: -.004}},
    }
    series = reduce_watson_series(words, taylor_order=6, maximum_order=8,
                                  reduction=reduction, representation=rep)
    rotor = series.evaluate(taylor_scale=.27)
    assert rotor.parameters.reduction == reduction
    assert rotor.parameters.representation == rep
    assert np.linalg.norm(rotor.parameters.octic_MHz) > 0
    j = 4
    np.testing.assert_allclose(rotational_hamiltonian(rotor.parameters, j),
                               rotor.hamiltonian(j), atol=2e-13)
    axes = angular_momentum_operators(j, rep)
    errors = []
    for scale in (.35, .175):
        raw = np.zeros((2*j+1, 2*j+1), dtype=complex)
        for p, graded in words.items():
            for g, polynomial in graded.items():
                for word, c in polynomial.items():
                    term = np.eye(2*j+1, dtype=complex)
                    for i in word:
                        term = term @ axes[i]
                    raw += c * scale**g * .27**p * term
        expected = np.linalg.eigvalsh(raw)
        got = np.linalg.eigvalsh(rotor.hamiltonian(j, scale=scale))
        errors.append(np.max(np.abs(got-expected)))
    assert errors[1] < 2e-8
    assert errors[1] < errors[0] / 30


def test_centrifugal_response_exposes_watson_s_differences():
    from matrix_rovib.centrifugal_response import CentrifugalResponse
    from matrix_rovib.ordered_downfold import OrderedEffectiveHamiltonian

    def state(bending):
        words = {(0, 0): 9., (1, 1): 5., (2, 2): 2., (1,)*4: -.0003}
        words[(0,)*4] = -(.002 if bending else .001)
        return OrderedEffectiveHamiltonian(
            {(w, ()): np.array([[x]]) for w, x in words.items()},
            (0,), (), 4, None, {}, {},
        )

    response = CentrifugalResponse(state(False), {1: state(True)})
    (quartic,) = response.watson_difference(1, reduction="S")
    np.testing.assert_allclose(quartic, (0, 0, -.001, 0, 0), atol=1e-14)


@pytest.mark.parametrize("rep,abc", [("Ir", (12., 3.00001, 3.)), ("IIIr", (12.00001, 12., 3.))])
def test_s_contact_retains_orthorhombic_sector_near_symmetry(rep, abc):
    from matrix_rovib import reduce_watson
    from matrix_rovib.native_rotor import angular_momentum_operators

    graded = {
        2: {(i, i): a for i, a in enumerate(abc)},
        4: {(1,)*4: -.0003},
        6: {(0,)*6: 1e-6},
        8: {(2,)*8: 1e-9},
    }
    reduced = reduce_watson(graded, maximum_order=8, reduction="S", representation=rep)
    axes = angular_momentum_operators(5, rep)
    for scale, tolerance in ((1., 3e-7), (.5, 1e-9)):
        raw = sum(v*scale**n*np.linalg.matrix_power(axes[word[0]], n)
                  for n, words in graded.items() for word, v in words.items())
        np.testing.assert_allclose(np.linalg.eigvalsh(reduced.hamiltonian(5, scale=scale)),
                                   np.linalg.eigvalsh(raw), atol=tolerance, rtol=0)
