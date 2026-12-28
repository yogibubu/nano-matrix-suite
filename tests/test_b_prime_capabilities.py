import numpy as np

from matrix_smith import (
    B_PRIME_ANALYTIC,
    B_PRIME_ANALYTIC_ZERO,
    B_PRIME_NUMERICAL_AUDIT,
    FrozenGIC,
    GICDefinition,
    GICPrimitive,
    audit_b_prime_capabilities,
)
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative


def test_canonical_b_prime_registry_distinguishes_body_fixed_translation():
    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.2, 0.9, 0.3],
            [3.0, 0.1, 0.0], [3.9, 0.5, 0.2], [3.2, 1.0, -0.2],
        ]
    )
    primitives = (
        GICPrimitive("R", "R", "LOCAL", "R", (1, 2)),
        GICPrimitive(
            "S", "S", "OUT_OF_PLANE", "SOOP", (1,),
            refs=("OFFSET:0", "B:2:1"), chart="FROZEN_REFERENCE_CARTESIAN",
        ),
        GICPrimitive(
            "FT", "FT", "FRAGMENT", "FTRANS", (1, 2, 3), mode=0,
            ref_atoms=(4, 5, 6), ref_frame_atoms=(5, 6),
        ),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=3,
        rank=3,
        candidate_count=3,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=tuple(
            FrozenGIC(f"G{index}", item.name, item.family, "A", item.identifier, item.gaussian_expression())
            for index, item in enumerate(primitives, start=1)
        ),
    )
    capabilities = audit_b_prime_capabilities(definition)
    assert tuple(item.mode for item in capabilities) == (
        B_PRIME_ANALYTIC,
        B_PRIME_ANALYTIC_ZERO,
        B_PRIME_ANALYTIC,
    )
    derivative = build_sparse_gic_b_matrix_derivative(definition, parallel_workers=0)
    assert derivative.analytic_primitive_count == 3
    assert derivative.numerical_fallback_primitives == ()
    from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative_numerical
    numerical = build_sparse_gic_b_matrix_derivative_numerical(definition, parallel_workers=0)
    np.testing.assert_allclose(derivative.to_dense(), numerical.to_dense(), atol=1e-7, rtol=1e-7)
