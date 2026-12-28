"""Ag3 regression: rounded D3h geometry supplied with the rc7 bug report."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    analyze_molecular_symmetry,
    preprocess_to_enriched_xyz,
    read_geometry,
    write_validation_section,
)
from matrix_smith import (
    FrozenGIC,
    GICPointGroupOperation,
    GICPrimitive,
    build_gic_b_matrix,
    symmetrization,
    write_gicforge_build_sections,
)
from matrix_smith.symmetrization import _project_gic_block, _projected_coefficient_basis


AG3_GEOMETRY = Path(__file__).parent / "data/sonic/ag3_d3h_centered.xyz"


def test_ag3_d3h_sonic_rank_and_irrep_decomposition(tmp_path):
    xyzin = tmp_path / "ag3.xyzin"
    preprocess_to_enriched_xyz(AG3_GEOMETRY, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)

    assert definition.point_group == "D3h"
    assert definition.rank == definition.target_rank == len(definition.gics) == 3
    assert Counter(gic.irrep for gic in definition.gics) == {"A1'": 1, "E'": 2}
    assert all(gic.family == "STRETCH" for gic in definition.gics)
    rows = np.asarray(build_gic_b_matrix(definition).rows)
    assert np.linalg.matrix_rank(rows) == 3


@pytest.mark.parametrize("scale", [1.0e-12, 1.0, 1.0e12])
@pytest.mark.parametrize("roundoff", [0.0, np.finfo(float).eps])
def test_ag3_projector_does_not_amplify_cancellation_residuals(scale, roundoff, monkeypatch):
    geometry = read_geometry(AG3_GEOMETRY)
    symmetry = analyze_molecular_symmetry(
        geometry,
        distance_tolerance=1.0e-3,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
    )
    assert symmetry.point_group == "D3h"
    operations = tuple(
        GICPointGroupOperation(op.label, op.rotation, op.permutation)
        for op in symmetry.operations
    )
    # BLAS implementations differ in whether identical projector rows give
    # bit-identical dot products. Exercise a one-ulp operation perturbation
    # explicitly so the cancellation regression is portable across platforms.
    transform = symmetrization._operation_primitive_transform

    def rounded_transform(*args, **kwargs):
        matrix = transform(*args, **kwargs)
        assert matrix is not None
        matrix[0, 0] += roundoff
        return matrix

    monkeypatch.setattr(symmetrization, "_operation_primitive_transform", rounded_transform)
    primitives = tuple(
        GICPrimitive(f"P{i:03d}", f"Str{i:03d}", "STRETCH", "R", atoms)
        for i, atoms in enumerate(((1, 2), (1, 3), (2, 3)), start=1)
    )
    a1 = np.ones(3) / np.sqrt(3.0)
    # Near-E source rows have the small A1 leakage reported for rc7. Their
    # normalized projections must not introduce another A1 direction.
    source = scale * np.asarray(
        [
            a1,
            np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0) + 1.0e-9 * a1,
            np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0) + 1.0e-9 * a1,
        ]
    )
    gics = tuple(
        FrozenGIC(
            f"GIC{i:03d}",
            f"Str{i:03d}",
            "STRETCH",
            "UNASSIGNED",
            primitives[0].identifier,
            "LINEAR_COMBINATION",
            coefficients=tuple((p.identifier, float(c)) for p, c in zip(primitives, row)),
        )
        for i, row in enumerate(source, start=1)
    )
    result = _project_gic_block(
        ("STRETCH", "STRETCH"),
        gics,
        primitive_by_id={p.identifier: p for p in primitives},
        operations=operations,
        point_group="D3h",
        first_index=1,
        name_counters={},
    )
    assert result is not None
    projected, _, _ = result
    assert Counter(gic.irrep for gic in projected) == {"A1'": 1, "E'": 2}
    coefficients = np.asarray(
        [
            [dict(gic.coefficients).get(p.identifier, 0.0) for p in primitives]
            for gic in projected
        ]
    )
    assert np.linalg.matrix_rank(coefficients) == 3
    np.testing.assert_allclose(coefficients @ coefficients.T, np.eye(3), atol=1.0e-12)
    a1_rows = coefficients[[gic.irrep == "A1'" for gic in projected]]
    e_rows = coefficients[[gic.irrep == "E'" for gic in projected]]
    np.testing.assert_allclose(a1_rows.T @ a1_rows, np.outer(a1, a1), atol=1.0e-12)
    np.testing.assert_allclose(e_rows.T @ e_rows, np.eye(3) - np.outer(a1, a1), atol=1.0e-12)


def test_projected_span_preserves_weak_physical_directions():
    # A genuine 1e-9 singular direction survives even though the roundoff
    # direction does not. No absolute 1e-8 cutoff is appropriate here.
    projected = np.diag([1.0, 1.0e-9, np.finfo(float).eps])
    basis = np.asarray(_projected_coefficient_basis(projected, reference_scale=1.0))
    assert basis.shape == (2, 3)
    np.testing.assert_allclose(basis.T @ basis, np.diag([1.0, 1.0, 0.0]), atol=1.0e-12)


def test_projected_span_preserves_collectively_significant_rank():
    # Each entry is below the block tolerance, but their singular value is
    # above it. The selected basis must retain the rank certified by the SVD.
    tolerance = 4 * np.finfo(float).eps
    projected = np.full((4, 1), 0.75 * tolerance)
    basis = np.asarray(_projected_coefficient_basis(projected, reference_scale=1.0))
    assert basis.shape == (1, 1)
    np.testing.assert_allclose(basis @ basis.T, np.eye(1), atol=1.0e-12)
