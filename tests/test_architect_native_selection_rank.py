"""Rank rejection must not stop native term selection prematurely."""

import numpy as np

from matrix_architect import fit_native_sparse_refinement


def test_rank_rejection_does_not_hide_an_independent_candidate():
    # The second column has the largest remaining correlation but cannot be
    # admitted under this condition limit. The third remains independent.
    design = np.array([[1., 1., 0.], [0., .2, 0.], [0., 0., 1.]])
    path = fit_native_sparse_refinement(
        design, np.array([10., .9, .15]), max_terms=3, condition_limit=2.,
    )
    assert path.support_order == (0, 2)
    np.testing.assert_allclose(path.coefficients(2, 3), [10., 0., .15])


def test_incremental_qr_matches_independent_least_squares_on_every_support():
    rng = np.random.default_rng(12)
    a = rng.normal(size=(80, 20))
    a[:, 8] = a[:, 0] + 1e-5 * a[:, 8]
    y = rng.normal(size=80)
    path = fit_native_sparse_refinement(a, y, max_terms=20, condition_limit=1e4)
    for count in path.coefficients_by_size:
        selected = list(path.support_order[:count])
        expected = np.linalg.lstsq(a[:, selected], y, rcond=None)[0]
        np.testing.assert_allclose(path.coefficients_by_size[count], expected, atol=1e-10)


def test_catalog_is_topology_only_and_keeps_central_two_jet():
    from matrix_chem.primitive_coordinates import Primitive
    from matrix_architect.native_refinement import native_refinement_catalog
    primitives = [Primitive("bond", (0, 1)), Primitive("bond", (1, 2)),
                  Primitive("bond", (2, 3)), Primitive("dihedral", (0, 1, 2, 3)),
                  Primitive("bond", (4, 5))]
    catalog = native_refinement_catalog(primitives, periodic_indices=[3])
    leading_order = {"native": 1, "inverse_distance": 1, "sin": 1,
                     "one_minus_cos": 2, "jet_sin": 3, "jet_cos": 4}
    for term in catalog:
        assert sum(leading_order[x.form]*x.power for x in term) >= 3
        assert not (any(x.primitive_index == 4 for x in term) and len(term) > 1)
    assert len(catalog) == len(set(catalog))
    assert any(
        any(x.primitive_index == 0 for x in term)
        and any(x.primitive_index == 3 and x.form == "jet_sin" and x.harmonic == 2
                for x in term)
        for term in catalog
    )
    assert any(
        any(x.primitive_index == 0 for x in term)
        and any(x.primitive_index == 3 and x.form == "jet_cos" and x.harmonic == 8
                for x in term)
        for term in catalog
    )
    protected = native_refinement_catalog(
        primitives,
        periodic_indices=[3],
        periodic_window_start=.05,
        periodic_window_end=.10,
    )
    for term in protected:
        if any(x.form in {"jet_sin", "jet_cos"} for x in term):
            windows = [x for x in term if x.form == "outer_window"]
            assert len(windows) == 1
            assert windows[0].primitive_index == 3


def test_periodic_catalog_keeps_redundant_dihedral_response_on_same_axis():
    from matrix_chem.primitive_coordinates import Primitive
    from matrix_architect.native_refinement import native_refinement_catalog

    # ORACLE supplies one periodic representative for the central bond.  The
    # other torsion around that bond is nevertheless an independent response
    # coordinate: dropping it would remove the force on one terminal atom.
    primitives = [
        Primitive("bond", (0, 1)),
        Primitive("bond", (1, 2)),
        Primitive("bond", (2, 3)),
        Primitive("bond", (1, 4)),
        Primitive("bond", (2, 5)),
        Primitive("dihedral", (0, 1, 2, 3)),
        Primitive("dihedral", (4, 1, 2, 5)),
    ]
    catalog = native_refinement_catalog(
        primitives,
        periodic_indices=[5],
        maximum_fourier_order=3,
        periodic_window_start=.05,
        periodic_window_end=.10,
    )

    coupled = [
        term for term in catalog
        if any(factor.primitive_index == 6 for factor in term)
        and any(
            factor.primitive_index == 5
            and factor.form in {"jet_sin", "jet_cos"}
            for factor in term
        )
    ]
    assert coupled
    assert all(
        sum(factor.form == "outer_window" for factor in term) == 1
        for term in coupled
    )


def test_point_fit_predicts_unfitted_energies_and_gradients():
    from matrix_architect import fit_native_point_observations
    x = np.array([-.4, -.3, -.2, .2, .3, .4, -.35, .25])
    e = np.column_stack((x**3, x**4))
    g = np.column_stack((3*x**2, 4*x**3))[:, None, :]
    coefficients = np.array([.7, -.2])
    result = fit_native_point_observations(
        e, g, e@coefficients, g@coefficients,
        training_indices=np.arange(6), validation_indices=[6, 7],
        energy_tolerance=1e-10, gradient_tolerance=1e-10, maximum_terms=2,
    )
    assert result.accepted
    assert result.selected_size == 2
    np.testing.assert_allclose(result.coefficients, coefficients, atol=1e-12)


def test_point_fit_does_not_certify_missing_dependence_or_equivalent_validation():
    import pytest
    from matrix_architect import fit_native_point_observations
    x = np.array([-.4, -.3, -.2, .2, .3, .4, -.35, .25])
    args = (x[:, None]**3, (3*x**2)[:, None, None],
            .7*x**3-.2*x**4, (.7*3*x**2-.2*4*x**3)[:, None])
    options = dict(training_indices=np.arange(6), validation_indices=[6, 7],
                   energy_tolerance=1e-10, gradient_tolerance=1e-10, maximum_terms=1)
    result = fit_native_point_observations(*args, **options)
    assert not result.accepted
    assert result.errors['normalized_maximum'] > 1
    with pytest.raises(ValueError, match='equivalent samples'):
        fit_native_point_observations(*args, **options,
                                     sample_groups=['same']*8)


def test_periodic_outer_window_is_c2_and_protects_the_inner_region():
    from matrix_architect.asymptotic_pic import periodic_outer_window

    start, end = .05, .10
    assert periodic_outer_window(.04, start, end) == (0., 0., 0.)
    assert periodic_outer_window(.11, start, end) == (1., 0., 0.)
    for x in (-.080, -.065, .065, .080):
        value, first, second = periodic_outer_window(x, start, end)
        h = 1e-5
        vm = periodic_outer_window(x-h, start, end)[0]
        vp = periodic_outer_window(x+h, start, end)[0]
        np.testing.assert_allclose(first, (vp-vm)/(2*h), rtol=2e-7)
        np.testing.assert_allclose(second, (vp-2*value+vm)/h**2, rtol=2e-5)
    for boundary in (start, end):
        value, first, second = periodic_outer_window(boundary, start, end)
        assert first == second == 0.0
        assert value == (0.0 if boundary == start else 1.0)
        for side in (-1.0, 1.0):
            _value, near_first, near_second = periodic_outer_window(
                boundary + side * 1e-9, start, end,
            )
            assert abs(near_first) < 1e-9
            assert abs(near_second) < 1e-3
