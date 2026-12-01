"""Independent differentiated potentials test the primitive reconstruction."""

from types import SimpleNamespace

import autograd.numpy as anp
from autograd import grad, hessian
import numpy as np
import pytest

from matrix_architect.asymptotic_pic import (
    AsymptoticPicFactor as Factor,
    asymptotic_pic_correction_design,
)
from matrix_architect.asymptotic_pic_hessian import asymptotic_pic_correction_hessian_design
from matrix_architect.esalci_reconstruction import (
    acquire_esalci_hessian_stencil,
    esalci_tangent_projection,
    reconstruct_native_from_esalci_hessians,
    reconstructed_zaff_evaluator,
)
from matrix_chem.primitive_coordinates import Primitive, eval_primitives
from matrix_smith import FrozenGIC, GICDefinition, GICPrimitive
from matrix_smith.eckart_chart import build_eckart_constrained_gic_chart


def field_for(primitives, xyz):
    reference = eval_primitives(primitives, xyz)
    params = tuple(
        SimpleNamespace(primitive_type_id=str(i), form="morse", parameters=(("ALPHA", 1.5),))
        for i, p in enumerate(primitives)
        if p.kind == "bond"
    )
    return SimpleNamespace(
        equilibrium_values=reference,
        coupling_reference_values=reference.copy(),
        primitive_type_ids=tuple(str(i) for i in range(len(primitives))),
        functional_parameters=params,
        torsion_fourier_parameters=(),
    )


def water_problem(quartic=-0.2):
    xyz = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.25, 0.93, 0.0]])
    primitives = (
        Primitive("bond", (0, 1)),
        Primitive("bond", (0, 2)),
        Primitive("angle", (1, 0, 2)),
        Primitive("bond", (0, 1)),
    )
    field = field_for(primitives, xyz)
    r0, r1, theta, _ = field.equilibrium_values

    def correction(flat):
        x = anp.reshape(flat, (3, 3))
        a, b = x[1] - x[0], x[2] - x[0]
        r, s = anp.linalg.norm(a), anp.linalg.norm(b)
        u = r0 * r0 * (1 / r0 - 1 / r)
        v = (anp.cos(theta) - anp.dot(a, b) / (r * s)) / anp.sin(theta)
        return 0.3 * u**3 * anp.exp(-((1.5 * (r - r0)) ** 4)) + quartic * v**4 * anp.exp(
            -((1.5 * (r - r0)) ** 4) - (1.5 * (s - r1)) ** 4
        )

    def baseline(flat):
        x = anp.reshape(flat, (3, 3))
        return 0.2 * (anp.linalg.norm(x[1] - x[0]) - r0) ** 2 + 0.001 / anp.linalg.norm(x[2] - x[1])

    raw = tuple(
        GICPrimitive("p" + str(i), "p" + str(i), family, kind, atoms)
        for i, (family, kind, atoms) in enumerate(
            [("STRETCH", "R", (1, 2)), ("STRETCH", "R", (1, 3)), ("BEND", "A", (2, 1, 3))]
        )
    )
    gics = (
        FrozenGIC("s", "s", "STRETCH", "A1", "p0", "", (("p0", 2**-0.5), ("p1", 2**-0.5))),
        FrozenGIC("a", "a", "STRETCH", "B2", "p0", "", (("p0", 2**-0.5), ("p1", -(2**-0.5)))),
        FrozenGIC("b", "b", "BEND", "A1", "p2", ""),
    )
    definition = GICDefinition(
        backend="matrix-smith-native.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=3,
        rank=3,
        candidate_count=3,
        reference_coordinates_angstrom=tuple(map(tuple, xyz)),
        primitives=raw,
        gics=gics,
    )
    coordinates = build_eckart_constrained_gic_chart(definition, xyz, np.array([16.0, 1.0, 1.0]))
    factors = (
        (Factor(0, "inverse_distance", 3),),
        (Factor(3, "inverse_distance", 3),),
        (Factor(2, "native", 4),),
    )
    stencil = acquire_esalci_hessian_stencil(
        coordinates,
        np.array([0.012, 0.014, 0.02]),
        qm_hessian_at_geometry=lambda x: hessian(lambda y: baseline(y) + correction(y))(x.ravel()),
        baseline_hessian_at_geometry=lambda x: hessian(baseline)(x.ravel()),
    )
    return field, primitives, factors, stencil, correction


def test_redundant_reconstruction_predicts_independent_potential_and_derivatives():
    field, primitives, factors, stencil, potential = water_problem()
    result = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        stencil,
        factors,
        odd_tolerance=1e-7,
        even_tolerance=1e-5,
        reference_hessian_tolerance=1e-10,
    )
    assert result.local_derivatives_pass
    assert result.resolved_rank == 2  # duplicate physical primitive, not a fourth coordinate
    np.testing.assert_allclose(result.coefficients, [0.15, 0.15, -0.2], atol=1e-9)
    x = stencil.coordinates_angstrom[0] + np.random.default_rng(2).normal(size=(3, 3)) * 0.03
    e, g = asymptotic_pic_correction_design(field, primitives, x, factors)
    h = asymptotic_pic_correction_hessian_design(field, primitives, x, factors)
    np.testing.assert_allclose(e @ result.coefficients, potential(x.ravel()), atol=1e-12)
    np.testing.assert_allclose(g @ result.coefficients, grad(potential)(x.ravel()), atol=1e-10)
    np.testing.assert_allclose(h @ result.coefficients, hessian(potential)(x.ravel()), atol=1e-9)
    # Exercise the production composition and TRINITY's atomic-unit boundary.
    from matrix_chem import BOHR_TO_ANGSTROM as bohr

    base = SimpleNamespace(
        energy_hartree=-10.0,
        gradient_hartree_per_bohr=np.ones(9) * 0.01,
        hessian_hartree_per_bohr2=np.eye(9) * 0.2,
    )
    evaluator = reconstructed_zaff_evaluator(field, primitives, result, lambda x: base)
    point = evaluator(x)
    assert point.energy_hartree == pytest.approx(-10.0 + potential(x.ravel()))
    np.testing.assert_allclose(
        point.gradient_hartree_per_bohr,
        base.gradient_hartree_per_bohr + grad(potential)(x.ravel()) * bohr,
    )
    np.testing.assert_allclose(
        point.hessian_hartree_per_bohr2,
        base.hessian_hartree_per_bohr2 + hessian(potential)(x.ravel()) * bohr**2,
    )


def test_reconstruction_accepts_only_esalci_paths_and_uses_their_tangents():
    from dataclasses import replace

    field, primitives, factors, stencil, _ = water_problem()
    tangent = esalci_tangent_projection(stencil)
    pairs = stencil.coordinates_angstrom[1:].reshape(len(stencil.half_steps), 2, -1)
    expected = ((pairs[:, 0] - pairs[:, 1]) / (2 * stencil.half_steps[:, None])).T
    np.testing.assert_allclose(tangent, expected)
    assert tangent.shape == (stencil.coordinates_angstrom[0].size, len(stencil.half_steps))
    wrong = replace(stencil, coordinate_system="ESALC-C")
    with pytest.raises(ValueError, match="requires ESALC-I paths"):
        esalci_tangent_projection(wrong)
    with pytest.raises(ValueError, match="requires ESALC-I paths"):
        reconstruct_native_from_esalci_hessians(
            field,
            primitives,
            wrong,
            factors,
            odd_tolerance=1e-7,
            even_tolerance=1e-5,
            reference_hessian_tolerance=1e-10,
        )
def test_cut_is_bounded_and_dissociation_survives():
    field, primitives, factors, stencil, _ = water_problem(quartic=1e-10)
    result = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        stencil,
        factors,
        odd_tolerance=1e-7,
        even_tolerance=1e-5,
        reference_hessian_tolerance=1e-10,
        truncation_budget=0.01,
    )
    assert 2 in result.removed_terms
    assert result.normalized_residual_after_cut <= result.normalized_residual_before_cut + 0.01
    xyz = stencil.coordinates_angstrom[0].copy()
    xyz[1, 0] = 9.0
    e, g = asymptotic_pic_correction_design(field, primitives, xyz, factors)
    h = asymptotic_pic_correction_hessian_design(field, primitives, xyz, factors)
    assert max(np.max(abs(e)), np.max(abs(g)), np.max(abs(h))) < 1e-50


def test_cut_can_be_restricted_to_a_physical_term_family():
    field, primitives, factors, stencil, _ = water_problem(quartic=1e-10)
    result = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        stencil,
        factors,
        odd_tolerance=1e-7,
        even_tolerance=1e-5,
        reference_hessian_tolerance=1e-10,
        truncation_budget=0.01,
        truncation_eligible=np.array([False, False, True]),
    )
    assert result.removed_terms == (2,)
    assert np.all(result.coefficients[:2] != 0)
    assert result.normalized_term_contributions.shape == (3,)

    capped = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        stencil,
        factors,
        odd_tolerance=1e-7,
        even_tolerance=1e-5,
        reference_hessian_tolerance=1e-10,
        truncation_eligible=np.array([False, False, True]),
        maximum_retained_eligible=0,
    )
    assert capped.coefficients[2] == 0.0
    assert np.count_nonzero(capped.coefficients) == capped.resolved_rank == 1


def test_rejects_changes_to_harmonic_field_and_unbounded_allocation():
    field, primitives, factors, stencil, _ = water_problem()
    kwargs = dict(odd_tolerance=1e-7, even_tolerance=1e-5, reference_hessian_tolerance=1e-10)
    with pytest.raises(ValueError, match="preserve reference"):
        reconstruct_native_from_esalci_hessians(
            field, primitives, stencil, [(Factor(0, "inverse_distance", 2),)], **kwargs
        )
    with pytest.raises(ValueError, match="memory budget"):
        reconstruct_native_from_esalci_hessians(
            field, primitives, stencil, factors, maximum_matrix_bytes=1, **kwargs
        )


def test_periodic_mixed_terms_have_analytic_hessians_across_branch():
    xyz = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, -1.0, 1e-5]])
    primitives = (
        Primitive("bond", (0, 1)),
        Primitive("bond", (1, 2)),
        Primitive("bond", (2, 3)),
        Primitive("dihedral", (0, 1, 2, 3)),
    )
    field = field_for(primitives, xyz)
    factors = (
        (Factor(3, "sin"), Factor(3, "one_minus_cos")),
        (Factor(3, "one_minus_cos", 2),),
        (Factor(0, "inverse_distance"), Factor(3, "one_minus_cos")),
    )
    moved = xyz.copy()
    moved[3, 2] = -1e-4
    h = asymptotic_pic_correction_hessian_design(field, primitives, moved, factors)
    for axis in (0, 11):
        delta = np.zeros_like(xyz)
        delta.ravel()[axis] = 1e-6
        gp = asymptotic_pic_correction_design(field, primitives, moved + delta, factors)[1]
        gm = asymptotic_pic_correction_design(field, primitives, moved - delta, factors)[1]
        np.testing.assert_allclose(h[:, axis, :], (gp - gm) / 2e-6, atol=1e-8)
    field.equilibrium_values[3] += 2 * np.pi
    field.coupling_reference_values[3] += 2 * np.pi
    shifted = asymptotic_pic_correction_hessian_design(field, primitives, moved, factors)
    np.testing.assert_allclose(shifted, h, atol=1e-12)


def test_joint_hessian_and_global_point_fit_uses_one_residual():
    from autograd import grad
    from matrix_architect.esalci_reconstruction import NativeResidualPointObservations

    field, primitives, factors, stencil, correction = water_problem()
    rng = np.random.default_rng(21)
    points = stencil.coordinates_angstrom[0] + rng.normal(size=(9, 3, 3)) * 0.03
    observations = NativeResidualPointObservations(
        points,
        np.array([correction(p.ravel()) for p in points]),
        np.array([grad(correction)(p.ravel()) for p in points]),
        1e-6,
        1e-5,
    )
    result = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        stencil,
        factors,
        odd_tolerance=1e-5,
        even_tolerance=1e-4,
        reference_hessian_tolerance=1e-8,
        point_observations=observations,
        least_squares_driver="gelsy",
    )
    assert result.local_derivatives_pass
    assert np.allclose(result.coefficients, [0.15, 0.15, -0.2], atol=1e-10)


def test_independent_pair_centres_do_not_modify_harmonic_reference():
    from dataclasses import replace

    field, primitives, factors, stencil, _ = water_problem()
    offset = np.eye(9) * 0.0002
    measured = stencil.qm_hessians.copy()
    measured[1:] += offset
    centers = np.repeat((measured[0] + offset)[None, :, :], len(stencil.half_steps), axis=0)
    corrected = replace(stencil, qm_hessians=measured, qm_pair_reference_hessians=centers)
    result = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        corrected,
        factors,
        odd_tolerance=1e-5,
        even_tolerance=1e-4,
        reference_hessian_tolerance=1e-8,
    )
    assert np.allclose(result.coefficients, [0.15, 0.15, -0.2], atol=1e-10)
    assert result.local_derivatives_pass
    np.testing.assert_array_equal(corrected.qm_hessians[0], stencil.qm_hessians[0])


def test_projected_hessian_fit_recovers_independently_differentiated_potential():
    from dataclasses import replace

    field, primitives, factors, stencil, _ = water_problem()
    offset = np.eye(9) * 0.0002
    measured = stencil.qm_hessians.copy()
    measured[1:] += offset
    centers = np.repeat((measured[0] + offset)[None], len(stencil.half_steps), axis=0)
    corrected = replace(stencil, qm_hessians=measured, qm_pair_reference_hessians=centers)
    projection = esalci_tangent_projection(corrected)
    result = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        corrected,
        factors,
        odd_tolerance=1e-5,
        even_tolerance=1e-4,
        reference_hessian_tolerance=1e-8,
        hessian_projection=projection,
        least_squares_driver="gelsy",
    )
    np.testing.assert_allclose(result.coefficients, [0.15, 0.15, -0.2], atol=1e-10)
    assert result.local_derivatives_pass
    rotation, _ = np.linalg.qr(np.random.default_rng(37).normal(size=(3, 3)))
    rotated = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        corrected,
        factors,
        odd_tolerance=1e-5,
        even_tolerance=1e-4,
        reference_hessian_tolerance=1e-8,
        hessian_projection=projection @ rotation,
        least_squares_driver="gelsy",
    )
    np.testing.assert_array_equal(rotated.coefficients, result.coefficients)
    assert rotated.resolved_rank == result.resolved_rank
    with pytest.raises(ValueError, match="only the actual ESALC-I path tangent"):
        reconstruct_native_from_esalci_hessians(
            field,
            primitives,
            stencil,
            factors,
            odd_tolerance=1e-5,
            even_tolerance=1e-4,
            reference_hessian_tolerance=1e-8,
            hessian_projection=np.zeros_like(projection),
        )


def test_independent_term_basis_removes_redundancy_without_changing_predictions():
    field, primitives, factors, stencil, potential = water_problem()
    result = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        stencil,
        factors,
        odd_tolerance=1e-7,
        even_tolerance=1e-5,
        reference_hessian_tolerance=1e-10,
        independent_terms_only=True,
    )
    assert len(result.corrections) == result.resolved_rank == 2
    assert np.count_nonzero(result.coefficients) == 2
    point = stencil.coordinates_angstrom[0] + np.random.default_rng(47).normal(size=(3, 3)) * 0.02
    energy, gradient = asymptotic_pic_correction_design(field, primitives, point, factors)
    hess = asymptotic_pic_correction_hessian_design(field, primitives, point, factors)
    np.testing.assert_allclose(energy @ result.coefficients, potential(point.ravel()), atol=1e-12)
    np.testing.assert_allclose(
        gradient @ result.coefficients, grad(potential)(point.ravel()), atol=1e-10
    )
    np.testing.assert_allclose(
        hess @ result.coefficients, hessian(potential)(point.ravel()), atol=1e-9
    )


def test_coefficient_prior_stabilizes_reduced_refit():
    field, primitives, factors, stencil, _ = water_problem()
    unconstrained = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        stencil,
        factors,
        odd_tolerance=1e-5,
        even_tolerance=1e-4,
        reference_hessian_tolerance=1e-8,
    )
    prior = np.full(len(factors), 0.25)
    constrained = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        stencil,
        factors,
        odd_tolerance=1e-5,
        even_tolerance=1e-4,
        reference_hessian_tolerance=1e-8,
        coefficient_prior=prior,
        coefficient_prior_strength=1.0e6,
    )
    assert np.linalg.norm(constrained.coefficients - prior) < np.linalg.norm(
        unconstrained.coefficients - prior
    )
