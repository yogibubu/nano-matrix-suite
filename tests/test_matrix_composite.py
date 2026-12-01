import numpy as np

from matrix_composite import CompositeOrchestrator, CompositeTerm, CompositeTermResult


def test_general_signed_assembly_supports_mixed_derivative_availability():
    terms = (
        CompositeTerm("high", 1.0, backend="program-a"),
        CompositeTerm("correction", -1.0, backend="program-b"),
    )
    result = CompositeOrchestrator.assemble(
        (
            CompositeTermResult(terms[0], 10.0, gradient=np.array([3.0, 4.0])),
            CompositeTermResult(terms[1], 2.0),
        )
    )
    assert result.energy == 8.0
    assert result.gradient is None
    assert result.missing_gradient_terms == ("correction",)


def test_general_signed_gradient_and_hessian_assembly():
    terms = (
        CompositeTerm("a", 1.0),
        CompositeTerm("b", -2.0),
    )
    result = CompositeOrchestrator.assemble(
        (
            CompositeTermResult(
                terms[0],
                4.0,
                gradient=np.array([1.0, 2.0]),
                hessian=np.eye(2),
            ),
            CompositeTermResult(
                terms[1],
                1.5,
                gradient=np.array([0.5, 1.0]),
                hessian=2.0 * np.eye(2),
            ),
        )
    )
    np.testing.assert_allclose(result.gradient, [0.0, 0.0])
    np.testing.assert_allclose(result.hessian, -3.0 * np.eye(2))


def test_hybrid_assembly_differentiates_only_missing_terms():
    terms = (
        CompositeTerm("analytic", 1.0),
        CompositeTerm("numeric", 1.0),
    )
    result = CompositeOrchestrator(terms).evaluate_hybrid(
        lambda term: CompositeTermResult(
            term,
            1.0,
            gradient=np.array([2.0]) if term.label == "analytic" else None,
        ),
        numerical_gradient=lambda term: np.array([5.0]),
    )
    np.testing.assert_allclose(result.gradient, [7.0])
    assert result.missing_gradient_terms == ()
