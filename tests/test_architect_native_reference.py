"""Check local jets, library dissociation and chemically assigned periods."""

import autograd.numpy as anp
from autograd import grad
import numpy as np
import pytest

from matrix_chem.native_reference import native_reference_from_derivatives
from matrix_chem.primitive_force_field import (
    evaluate_primitive_functional_parameter,
    evaluate_torsion_fourier_parameter,
)
from matrix_architect import compile_native_reference_parameter


@pytest.mark.parametrize("kind,reference", [("stretch", 1.1), ("angle", 1.8), ("torsion", 0.4)])
def test_orders_zero_through_four_and_production_parameters(kind, reference):
    derivatives = np.array([0.01, 0.003, 0.2, -0.45, 0.8])
    options = dict(dissociation_energy=0.17, library_alpha=1.9, periodicity=3)
    potential = native_reference_from_derivatives(kind, reference, derivatives, **options)
    parameter = compile_native_reference_parameter(
        "T", (0,), kind, reference, derivatives, **options
    )

    def independent(q):
        if kind == "torsion":
            # Differentiate the compiled absolute-angle Fourier representation.
            return parameter.constant + sum(
                t.cosine_coefficient * anp.cos(t.periodicity * q)
                + t.sine_coefficient * anp.sin(t.periodicity * q)
                for t in parameter.terms
            )
        u = (
            reference**2 * (1 / reference - 1 / q)
            if kind == "stretch"
            else anp.cos(q) - anp.cos(reference)
        )
        value = sum(c * u**i for i, c in enumerate(potential.coefficients))
        return (
            0.17 + anp.exp(-((1.9 * (q - reference)) ** 6)) * (value - 0.17)
            if kind == "stretch"
            else value
        )

    function = independent
    for expected in derivatives:
        assert function(reference) == pytest.approx(expected, abs=1e-9)
        function = grad(function)
    evaluator = (
        evaluate_torsion_fourier_parameter
        if kind == "torsion"
        else evaluate_primitive_functional_parameter
    )
    for q in [reference - 0.1, reference, reference + 0.3]:
        expected = (independent(q), grad(independent)(q), grad(grad(independent))(q))
        np.testing.assert_allclose(potential.value_gradient_hessian(q), expected, atol=1e-11)
        np.testing.assert_allclose(evaluator(parameter, q), expected, atol=1e-11)
    if kind == "stretch":
        np.testing.assert_allclose(
            potential.value_gradient_hessian(20.0), [0.17, 0.0, 0.0], atol=1e-15
        )
    elif kind == "torsion":
        np.testing.assert_allclose(
            potential.value_gradient_hessian(reference + 0.3 + 2 * np.pi / 3),
            potential.value_gradient_hessian(reference + 0.3),
            atol=1e-12,
        )
        assert parameter.requires_scan


def test_missing_chemical_information_is_not_invented():
    with pytest.raises(ValueError, match="library De"):
        native_reference_from_derivatives("stretch", 1.0, [0.0, 0.0, 1.0, -3.0, 7.0])
    with pytest.raises(ValueError, match="periodicity"):
        native_reference_from_derivatives("torsion", 0.0, [0.0, 0.0, 1.0, 0.0, -1.0])
    with pytest.raises(ValueError, match="linear-bend"):
        native_reference_from_derivatives("angle", np.pi, [0.0, 0.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="five finite"):
        native_reference_from_derivatives("angle", 1.0, [0.0, 0.0, 1.0])
