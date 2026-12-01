import numpy as np
import pytest

from matrix_rovib import centrifugal_response_from_normal_operators
from matrix_rovib.ram import CM1_TO_MHZ
from matrix_trinity.normal_rovib import curvilinear_normal_operators, rectilinear_watson_operators


def field(frequency, coupling, diagonal_difference, rectilinear=False):
    g0 = np.diag([frequency, 12., 6., 4.])
    g1 = np.zeros((4, 4, 1))
    g2 = np.zeros((4, 4, 1, 1))
    g1[1, 1, 0] = 2 * np.sqrt(2.) * coupling
    g2[1, 1, 0, 0] = 4 * diagonal_difference
    f3, f4 = np.zeros((1,)*3), np.zeros((1,)*4)
    dipole = tuple(np.zeros((3,) + (1,)*r) for r in range(4))
    metadata = dict(coordinate_id="one-mode-check", provenance="analytic two-level model")
    if rectilinear:
        return rectilinear_watson_operators(
            [frequency], f3, f4, (g0[1:, 1:], g1[1:, 1:], g2[1:, 1:]),
            np.zeros((3, 1, 1)), dipole, **metadata,
        )
    return curvilinear_normal_operators(
        [frequency], f3, f4, (g0, g1, g2), dipole, podolsky_cm=0., **metadata,
    )


@pytest.mark.parametrize("rectilinear", [False, True])
def test_isolated_response_matches_exact_two_level_expansion(rectilinear):
    # For x=J_a², the relative matrix is [[0, bx], [bx, gap+dx]].
    # The lower root has coefficients -b²/gap, b²d/gap², (b⁴-b²d²)/gap³.
    gap, b, d = 100., 2., 3.
    result = centrifugal_response_from_normal_operators(
        field(gap, b, d, rectilinear), [(0,), (1,)], [0., gap], np.eye(2), excited_states=(1,),
    )
    expected = (-b*b/gap, b*b*d/gap**2, (b**4-b*b*d*d)/gap**3)
    for degree, coefficient in zip((4, 6, 8), expected, strict=True):
        word = (0,)*degree
        lower = sum(matrix[0, 0] for (w, _), matrix in result.reference.coefficients.items() if w == word)
        difference = sum(value for (w, _), value in result.coefficient_difference(1, degree).items() if w == word)
        assert lower / CM1_TO_MHZ == pytest.approx(coefficient, abs=1e-12)
        assert difference / CM1_TO_MHZ == pytest.approx(-2*coefficient, abs=1e-12)


def test_resonant_partner_is_not_treated_as_an_isolated_state():
    with pytest.raises(ValueError, match="coupled polyad"):
        centrifugal_response_from_normal_operators(
            field(100., 2., 3.), [(0,), (1,)], [0., .001], np.eye(2),
        )


def test_two_level_response_feeds_native_watson_parameters():
    gap, b, d = 100., 2., 3.
    result = centrifugal_response_from_normal_operators(
        field(gap, b, d), [(0,), (1,)], [0., gap], np.eye(2),
        excited_states=(1,), maximum_order=4,
    )
    reduced = result.reference.watson_a()
    quartic, = result.watson_a_difference(1)
    assert np.asarray(quartic) / CM1_TO_MHZ == pytest.approx((0., 0., 2*b*b/gap, 0., 0.), abs=1e-12)
    for J in (1, 3):
        assert np.allclose(reduced.hamiltonian(J), result.reference.hamiltonian(J), atol=1e-6)


@pytest.mark.parametrize("representation", ["Ir", "Il"])
def test_cylindrical_words_match_body_fixed_matrices(representation):
    from matrix_rovib import normal_order_angular
    from matrix_rovib.native_rotor import angular_momentum_operators

    angular = angular_momentum_operators(3, representation)
    z, x, y = angular if representation == "Ir" else angular[::-1]
    cylindrical = z, x - 1j*y, x + 1j*y

    def evaluate(words, operators):
        total = np.zeros((7, 7), dtype=complex)
        for word, value in words.items():
            product = np.eye(7, dtype=complex)
            for axis in word:
                product = product @ operators[axis]
            total += value * product
        return total

    words = {(0, 1, 0, 1, 2, 1, 0, 2): .25j, (2, 1): 1., (): 2.}
    normal = normal_order_angular(words, representation=representation)
    assert all(tuple(sorted(word)) == word for word in normal)
    assert np.allclose(evaluate(words, angular), evaluate(normal, cylindrical), atol=1e-10)


def test_watson_contact_uses_nested_commutators_through_octic():
    from matrix_rovib import reduce_watson_a
    from matrix_rovib.native_rotor import angular_momentum_operators
    from matrix_rovib.ordered_downfold import OrderedEffectiveHamiltonian

    # Jb^4 requires a contact in Ir; the tilted quadratic word also exercises
    # the first-degree generator used to remove subleading axis rotations.
    words = {
        (0, 0): 9., (1, 1): 5., (2, 2): 2.,
        (1, 1, 1, 1): .5, (0, 1, 1, 1): .12, (1, 1, 1, 0): .12,
        (2,)*6: .02, (1,)*8: -.001,
    }
    ordered = OrderedEffectiveHamiltonian(
        {(word, ()): np.array([[value]]) for word, value in words.items()},
        (0,), (), 8, None, {}, {},
    )
    errors = {}
    for grade in (4, 6, 8):
        graded = {n: {word: value for word, value in words.items() if len(word) == n}
                  for n in range(grade + 1)}
        graded[4].update({(0, 1): .09, (1, 0): .09})
        reduced = reduce_watson_a(graded, maximum_order=grade)
        assert np.linalg.norm(reduced.coefficients_by_grade[grade]) > 0
        J = 3
        ja, jb, _ = angular_momentum_operators(J)
        errors[grade] = []
        for scale in (.30, .15):
            source = ordered.hamiltonian(J, scale=scale) + .09*scale**4*(ja@jb + jb@ja)
            errors[grade].append(np.max(np.abs(np.linalg.eigvalsh(reduced.hamiltonian(J, scale=scale))
                                               - np.linalg.eigvalsh(source))))
        assert errors[grade][0] / errors[grade][1] > 2**(grade+1)
    assert all(octic < sextic < quartic for octic, sextic, quartic in
               zip(errors[8], errors[6], errors[4], strict=True))


def test_contact_requires_distinct_leading_principal_constants():
    from matrix_rovib import reduce_watson_a

    with pytest.raises(ValueError, match="distinct leading rotational constants"):
        reduce_watson_a({2: {(0, 0): 10., (1, 1): 3., (2, 2): 3.}})


def test_closed_contractions_match_ordered_downfold_through_octic():
    from matrix_rovib import centrifugal_coefficients_from_ladders, downfold_ordered_operators
    from matrix_trinity.normal_rovib import contract_normal_operators
    from matrix_trinity.occupation_operators import ladder_polynomial_from_qp

    operators = [
        ((0,), [(.09, (("p", 0),))]),
        ((1,), [(.10, (("q", 0),))]),
        ((0, 0), [(3., ()), (.12, (("q", 0), ("q", 0)))]),
        ((1, 1), [(2., ())]),
        ((2, 2), [(1., ())]),
    ]
    polynomials = tuple(ladder_polynomial_from_qp(1, terms, coordinate_id="closed-test")
                        for _, terms in operators)
    matrices = contract_normal_operators(polynomials, tuple((n,) for n in range(9)))
    vertices = [(0, word, poly) for (word, _), poly in zip(operators, polynomials, strict=True)]
    bare = [
        dict(rotation_word=word, matrix_MHz=matrix, source="test")
        for (word, _), matrix in zip(operators, matrices, strict=True)
    ]
    for v in (0, 1):
        actual = centrifugal_coefficients_from_ladders(
            [10.], [v], vertices, taylor_order=0, angular_order=8,
        )
        oracle = downfold_ordered_operators(np.diag(np.arange(9)*10.), bare, (v,), maximum_order=8)
        expected = {}
        for (word, _), matrix in oracle.coefficients.items():
            if word:
                expected[word] = expected.get(word, 0.) + matrix[0, 0]
        error = max(abs(actual.get((0, word), 0.) - expected.get(word, 0.))
                    for word in set(expected).union(word for _, word in actual))
        assert error < 1e-11


@pytest.mark.parametrize("rectilinear", [False, True])
def test_closed_taylor_vertices_and_required_cubic_metric(rectilinear):
    from matrix_rovib import centrifugal_coefficients_from_ladders, centrifugal_taylor_vertices
    from matrix_trinity.occupation_operators import ladder_polynomial_from_qp

    w, b, g3 = 100., 2., .75
    source = field(w, b, 0., rectilinear)
    vertices = centrifugal_taylor_vertices(source)
    cubic_metric = ladder_polynomial_from_qp(
        1, [(g3, (("q", 0),)*3)], coordinate_id=source.coordinate_id,
    )
    with_cubic_metric = (*vertices, (3, (0, 0), cubic_metric))
    quartic = (0,)*4
    terms = (centrifugal_coefficients_from_ladders(
        [w], [n], with_cubic_metric, taylor_order=4, angular_order=4,
    ) for n in (0, 1))
    lower, upper = terms
    assert lower[(2, quartic)] == pytest.approx(-b*b/w)
    assert upper[(2, quartic)] == pytest.approx(lower[(2, quartic)])
    # R1 = sqrt(2) b q and R3 = g3 q^3. The mixed contribution to
    # Delta D is -3 sqrt(2) b g3 / w in the signed operator convention.
    assert upper[(4, quartic)] - lower[(4, quartic)] == pytest.approx(-3*np.sqrt(2)*b*g3/w)


def test_watson_series_preserves_independent_taylor_and_angular_orders():
    from matrix_rovib import reduce_watson_a, reduce_watson_a_series

    terms = {
        0: {2: {(0, 0): 9., (1, 1): 5., (2, 2): 2.}},
        1: {2: {(1, 1): .4, (2, 2): -.7}},
        2: {4: {(1,)*4: .3, (0, 1, 1, 1): .04, (1, 1, 1, 0): .04}},
        4: {6: {(2,)*6: .008}},
        6: {8: {(1,)*8: -.004}},
    }
    series = reduce_watson_a_series(terms, taylor_order=6)
    assert np.linalg.norm(series.orders[3].coefficients_by_grade[4]) > 0
    assert np.linalg.norm(series.orders[4].coefficients_by_grade[6]) > 0
    assert np.linalg.norm(series.orders[6].coefficients_by_grade[8]) > 0
    errors = []
    for scale in (.2, .1):
        graded = {g: {} for g in (2, 4, 6, 8)}
        for p, blocks in terms.items():
            for g, words in blocks.items():
                for word, value in words.items():
                    graded[g][word] = graded[g].get(word, 0.) + scale**p * value
        exact = reduce_watson_a(graded)
        difference = (np.asarray(series.evaluate(taylor_scale=scale).coefficients_by_grade)
                      - np.asarray(exact.coefficients_by_grade))
        errors.append(np.max(np.abs(difference)))
    assert errors[0] > 50 * errors[1]
    assert errors[1] < 5e-7


def test_published_watson_cylindrical_coefficient_identities():
    from matrix_rovib import normal_order_angular
    from matrix_rovib.native_rotor import _centrifugal_distortion_algebra
    from matrix_rovib.ordered_downfold import _RotationPolynomial

    axes = tuple(_RotationPolynomial({(i,): 1}) for i in range(3))
    quartic, sextic, octic = np.split(np.arange(1., 22.), (5, 12))
    basis = _centrifugal_distortion_algebra(axes, "A", "Ir", power=_RotationPolynomial.power, freeze=False)
    terms = sum((c * op for c, op in zip(np.r_[-quartic, sextic, octic], basis, strict=True)),
                _RotationPolynomial({}))
    pbw = normal_order_angular(terms.terms)

    def coefficient(z, plus, minus):
        return pbw.get((0,)*z + (1,)*plus + (2,)*minus, 0.)

    dj, djk, dk, small_dj, small_dk = quartic
    hj, hjk, hkj, hk, small_hj, small_hjk, small_hk = sextic
    lj, ljjk, ljk, lkkj, lk, small_lj, small_ljk, small_lkj, small_lk = octic
    expected_top = {
        (0, 4, 4): lj,
        (2, 3, 3): 4*lj + ljjk,
        (4, 2, 2): 6*lj + 3*ljjk + ljk,
        (6, 1, 1): 4*lj + 3*ljjk + 2*ljk + lkkj,
        (8, 0, 0): lj + ljjk + ljk + lkkj + lk,
        (0, 5, 3): small_lj,
        (2, 4, 2): 3*small_lj + small_ljk,
        (4, 3, 1): 3*small_lj + 2*small_ljk + small_lkj,
        (6, 2, 0): small_lj + small_ljk + small_lkj + small_lk,
    }
    for powers, expected in expected_top.items():
        assert coefficient(*powers) == pytest.approx(expected)

    # Selected lower-grade identities from Tables V and VI, with signs as
    # in Eq. (26). Check pure sextic/quartic before adding octic cross terms.
    lower_terms = sum((c * op for c, op in zip(np.r_[-quartic, sextic], basis[:12], strict=True)),
                      _RotationPolynomial({}))
    full = pbw
    pbw = normal_order_angular(lower_terms.terms)
    expected_lower = {
        (0, 3, 3): hj, (2, 2, 2): 3*hj+hjk, (4, 1, 1): 3*hj+2*hjk+hkj,
        (6, 0, 0): hj+hjk+hkj+hk,
        (0, 4, 2): small_hj, (2, 3, 1): 2*small_hj+small_hjk,
        (4, 2, 0): small_hj+small_hjk+small_hk,
        (0, 2, 2): -dj+8*hj, (2, 1, 1): -2*dj-djk+19*hj+2*hjk,
        (4, 0, 0): -dj-djk-dk+3*hj+hjk,
        (0, 1, 3): -small_dj+2*small_hj+2*small_hjk,
        (2, 0, 2): -small_dj-small_dk+small_hj+12*small_hk,
    }
    for powers, expected in expected_lower.items():
        assert coefficient(*powers) == pytest.approx(expected)
    pbw = full
    assert coefficient(0, 3, 3) == pytest.approx(hj + 20*lj)
    assert coefficient(0, 2, 2) == pytest.approx(-dj + 8*hj + 52*lj)


def test_sparse_contractions_reuse_physical_vertices_and_checkpoints(tmp_path):
    from matrix_rovib import centrifugal_taylor_vertices, centrifugal_coefficients_from_ladders
    vertices = centrifugal_taylor_vertices(field(100., 2., .3))
    expected = centrifugal_coefficients_from_ladders([100.], [0], vertices,
                 taylor_order=2, angular_order=4)
    settings = dict(taylor_order=2, angular_order=4, backend='sparse', checkpoint_root=tmp_path)
    actual = centrifugal_coefficients_from_ladders([100.], [0], vertices, **settings)
    for key in expected.keys() | actual.keys():
        assert actual.get(key,0.) == pytest.approx(expected.get(key,0.), abs=2e-11)
    # A differently graded request must not alter the first request's state.
    centrifugal_coefficients_from_ladders([100.], [0], vertices,
        taylor_order=2, angular_order=6, backend='sparse', checkpoint_root=tmp_path)
    resumed = centrifugal_coefficients_from_ladders([100.], [0], vertices, **settings)
    assert resumed == actual
    with pytest.raises(ValueError, match='Choose recursive or sparse'):
        centrifugal_coefficients_from_ladders([100.], [0], vertices,
            taylor_order=2, angular_order=4, backend='unknown')
