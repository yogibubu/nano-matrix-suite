from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re

import numpy as np
import pytest

from matrix_core import replace_section, section_content
from matrix_chem import (
    MolecularGeometry,
    Primitive,
    SymmetryThresholds,
    analyze_molecular_symmetry,
    grad_primitive,
    preprocess_to_enriched_xyz,
    read_enriched_xyz,
    read_geometry,
    write_validation_section,
)
from matrix_fragments import (
    HapticInteractionRequest,
    write_fragment_build_section,
    write_interaction_center_section,
)
from matrix_gaussian import (
    GaussianWriteError,
    ensure_gaussian_output_pickett,
)
from matrix_gaussian.writers import _gaussian_g16_compatible_active_dihedral_lines
from matrix_link import hybrid_internal_coordinate_step
from matrix_oracle import write_oracle_sonic_contract_from_xyzin
from matrix_architect import (
    build_sparse_gic_b_matrix_derivative,
    build_sparse_gic_b_matrix_derivative_numerical,
    build_sparse_pic_b_matrix_derivative,
)
from matrix_zaff.primitive_second_derivative import analytic_primitive_second_derivative
from matrix_smith import (
    STAGE_COORDINATE_GENERATION,
    SONIC_CONSTRUCTION_POLICY,
    FrozenGIC,
    FragmentRotationAtlas,
    GICForgeContractError,
    GICDefinition,
    GICPointGroupOperation,
    GICPrimitive,
    SparseBMatrix,
    build_gic_b_matrix,
    classify_sonic_chart,
    build_sonic_ring_path,
    cyclic_ring_automorphisms,
    labelled_graph_automorphisms,
    build_gic_b_matrix_from_xyzin,
    build_gic_definition_from_xyzin,
    build_sycart_definition_from_xyzin,
    coordinate_generator_by_family,
    cremer_pople_cartesian_components,
    cremer_pople_cartesian_jacobian,
    default_coordinate_generator_registry,
    detach_ring_substituents,
    evaluate_gic_value,
    evaluate_gic_values,
    evaluate_gic_values_subset,
    freeze_sonic_definition_from_xyzin,
    generate_stretch_coordinates,
    gaussian_gic_lines_from_xyzin,
    gic_report_from_xyzin,
    gic_b_matrix_lines,
    gic_definition_section_lines,
    primitive_reduction_class,
    primitive_symmetry_block,
    procrustes_align_salc_matrix,
    parse_semantic_coordinate_lines,
    recenter_sonic_definition_from_xyzin,
    retained_sonic_definition,
    read_gic_definition_from_xyzin,
    reconstruct_ring_from_cp,
    reposition_ring_substituents,
    salc_path_diagnostics,
    semantic_observable_function_definitions,
    semantic_preview_lines,
    sonic_definition_identity_sha256,
    special_symmetry_source_blocks,
    symmetrize_gic_definition,
    irrep_characters_for_operations,
    irrep_sequence,
    total_symmetric_gic_names,
    load_sonic_diagnostics_manifest,
    sonic_diagnostics_schema_path,
    validate_sonic_diagnostics_payload,
    validate_molecular_vibrational_irrep_counts,
    validate_coordinate_generator_registry,
    write_gicforge_build_sections,
    write_gic_definition_from_oracle_contract,
    write_gicforge_gaussian_input,
    write_gicforge_plan_sections,
    write_gsnic_build_sections_from_cartesian,
    write_smith_build_sections_from_input,
    write_sonic_diagnostics,
    audit_gic_b_matrix_derivatives,
    available_topology_workers,
    build_sonic_pseudorotation_cycle,
    recommended_topology_workers,
    shortest_periodic_delta,
    substituent_rigidity_error,
    select_minimum_cost_path_variants,
    SonicRingPathLandmark,
)


def test_sparse_b_matrix_actions_match_dense_products():
    dense = np.asarray(
        [
            [1.0, 0.0, -2.0, 0.0],
            [0.0, 3.0, 0.0, 4.0],
        ]
    )
    sparse = SparseBMatrix.from_dense(dense)
    cartesian = np.asarray([0.5, -1.0, 2.0, 0.25])
    internal = np.asarray([2.0, -0.5])

    np.testing.assert_allclose(sparse.matvec(cartesian), dense @ cartesian)
    np.testing.assert_allclose(
        sparse.transpose_matvec(internal), dense.T @ internal
    )


def test_fullerene_cage_atlas_has_exact_edge_plus_face_diagonal_dimension():
    from matrix_smith.primitive_generation import (
        _adjacency,
        _balanced_face_diagonals,
        _is_fullerene_cage_topology,
    )

    bonds = (
        (1, 2), (1, 20), (1, 11), (2, 3), (2, 9), (3, 4), (3, 7),
        (4, 5), (4, 20), (5, 6), (5, 18), (6, 7), (6, 16), (7, 8),
        (8, 9), (8, 15), (9, 10), (10, 11), (10, 14), (11, 12),
        (12, 13), (12, 19), (13, 14), (13, 17), (14, 15), (15, 16),
        (16, 17), (17, 18), (18, 19), (19, 20),
    )
    faces = tuple(
        enumerate(
            (
                (1, 20, 4, 3, 2), (20, 1, 11, 12, 19),
                (11, 1, 2, 9, 10), (2, 3, 7, 8, 9),
                (3, 4, 5, 6, 7), (5, 4, 20, 19, 18),
                (6, 5, 18, 17, 16), (7, 6, 16, 15, 8),
                (9, 8, 15, 14, 10), (11, 10, 14, 13, 12),
                (12, 13, 17, 18, 19), (13, 14, 15, 16, 17),
            ),
            1,
        )
    )
    assert _is_fullerene_cage_topology(
        bonds,
        rings=faces,
        adjacency=_adjacency(bonds, natoms=20),
        atom_symbols=("C",) * 20,
        natoms=20,
    )
    assert len(bonds) + sum(len(face) - 3 for _index, face in faces) == 54
    diagonals = tuple(
        diagonal for _index, face in faces for diagonal in _balanced_face_diagonals(face)
    )
    assert len(diagonals) == 24


def test_parallel_collinear_angle_uses_two_linear_bends():
    from matrix_smith.primitive_generation import _primitive_candidates

    coordinates = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    candidates = _primitive_candidates(
        ((1, 2), (2, 3)),
        coords=coordinates,
        natoms=4,
        atom_symbols=("H", "C", "Cl", "H"),
    )
    collinear = tuple(
        primitive for primitive in candidates if primitive.atoms == (1, 2, 3)
    )

    assert len(collinear) == 2
    assert {primitive.function for primitive in collinear} == {"L"}
    assert {primitive.mode for primitive in collinear} == {-1, -2}


def test_chart_atlas_marks_parallel_ordinary_bend_singular():
    state = classify_sonic_chart("Bend0001", "BEND", 0.01)

    assert state.status == "NEAR_SINGULAR"
    assert state.recommended_chart == "LINEAR_BEND"
    assert state.reason == "ANGLE_NEAR_COLLINEAR_LIMIT"
from matrix_smith.policy import (
    ORDINARY_REDUCTION_CLASS,
    SPECIAL_PRIMITIVE_FAMILIES,
    SPECIAL_REDUCTION_CLASS,
)
from matrix_smith.definition import _subsection
from matrix_smith.primitive_generation import (
    _encode_ring_pucker_term,
    _out_of_plane_atom_orders,
    _primitive_candidates,
    _ring_pucker_component_terms,
)
from matrix_smith.numerics import (
    _analytic_b_row,
    _finite_difference_b_row,
    _primitive_value,
)
from matrix_smith.symmetrization import (
    _canonical_basis_for_span,
    _cartesian_irrep_character_projectors,
    _cartesian_operation_matrix,
    _operation_primitive_transform,
    _primitive_projector_key_index,
    _select_ranked_primitives,
    _select_ranked_primitives_with_diagnostics,
    _symmetry_operation_margins,
    _validate_cartesian_irrep_b_covariance,
)
from matrix_smith.definition import _symmetry_operations
from matrix_smith.topology_io import _topology_bonds
from matrix_smith.runtime.gicforge_python import (
    MAX_NORMALIZED_SONIC_CONDITION,
    GICForgePythonCoordinate,
    LocalSALCSettings,
    _IncrementalRowBasis,
    _LOCAL_COORDINATION_TEMPLATES,
    _bond_length_coordinates,
    _bond_primitives_by_equivalence,
    _canonical_local_salc_coefficients,
    _cyclic_coordinates,
    _cyclic_out_of_plane_coordinates,
    _cyclic_reference_coefficients,
    _cyclic_charm_coordinates,
    _coordinate_b_matrix,
    _coordinate_b_rank,
    _conditioned_coordinate_basis,
    _ring_bend_block,
    _RingCoordinateDomain,
    _normalized_coordinate_b_condition,
    _balanced_ring_anchors,
    _flap_quaternion,
    _charm_height_source_primitives,
    _triangular_flap_stencil,
    _wxy3_coordinates,
    _branches_are_equivalent,
    _xy3_collective_torsion_coordinate,
    _xy3_angle_domain,
    _xy2_angle_domain,
    _xy2_collective_torsion_coordinate,
    _high_coord_angle_coordinates,
    _high_coord_angle_primitives_by_ligand_equivalence,
    _high_coord_angle_primitives_by_template_or_equivalence,
    _local_ligand_equivalence_classes,
    _local_coordination_match,
    _local_salc_torsion_coordinate,
    _onedih_torsion_coordinate,
    _primitive_coordinate,
    _recognize_local_coordination_template,
    _ring_local_pseudogroup,
    _template_angle_salc_coordinates,
    _template_ligand_assignment,
    _without_polyhedral_axis_coordinates,
    build_gicforge_python_model,
)
from matrix_smith.coordinate_kernel.primitives import eval_primitive
from matrix_smith.symmetry_labels import irrep_dimension, _octahedral_proper_matrix_class


def test_matrix_smith_public_facade_is_complete_and_unique() -> None:
    import matrix_smith

    assert len(matrix_smith.__all__) == len(set(matrix_smith.__all__))
    assert all(hasattr(matrix_smith, name) for name in matrix_smith.__all__)
    assert {
        "SALCPathDiagnostics",
        "SALCPathStepDiagnostic",
        "procrustes_align_salc_matrix",
        "salc_path_diagnostics",
    } <= set(matrix_smith.__all__)


def test_primitive_generation_rejects_closed_three_atom_torsions():
    candidates = _primitive_candidates(
        ((1, 2), (2, 3), (1, 3)),
        coords=np.asarray(
            (
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.2, 1.1, 0.0),
            ),
            dtype=float,
        ),
        natoms=3,
        atom_symbols=("C", "C", "C"),
    )

    assert all(
        len(set(primitive.atoms)) == 4 for primitive in candidates if primitive.function == "D"
    )


PUBLICATION_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "publication"


def test_sonic_ring_path_reproduces_landmarks_without_duplicates():
    landmarks = (
        SonicRingPathLandmark("chair", (0.0, 0.0, 0.50), stationary_order=0),
        SonicRingPathLandmark("half-chair", (0.25, 0.40, 0.20), stationary_order=1),
        SonicRingPathLandmark("twist-boat", (0.50, 0.55, 0.00), stationary_order=0),
        SonicRingPathLandmark("boat", (0.70, 0.00, -0.10), stationary_order=1),
    )
    images = build_sonic_ring_path(landmarks, images_per_segment=(3, 4, 5))

    assert len(images) == 3 + 4 + 5 - 2
    assert images[0].landmark_label == "chair"
    assert [image.landmark_label for image in images if image.landmark_label] == [
        "chair",
        "half-chair",
        "twist-boat",
        "boat",
    ]
    np.testing.assert_allclose(images[-1].values, landmarks[-1].values)
    assert images[0].arc_fraction == pytest.approx(0.0)
    assert images[-1].arc_fraction == pytest.approx(1.0)
    assert all(
        left.arc_fraction < right.arc_fraction
        for left, right in zip(images[:-1], images[1:], strict=True)
    )


def test_sonic_ring_path_uses_shortest_periodic_flap_displacement():
    source = np.deg2rad(170.0)
    target = np.deg2rad(-170.0)
    assert np.rad2deg(shortest_periodic_delta(target, source)) == pytest.approx(20.0)

    images = build_sonic_ring_path(
        (
            SonicRingPathLandmark("left", (source, 0.0, 0.0)),
            SonicRingPathLandmark("right", (target, 1.0, 0.0)),
        ),
        images_per_segment=3,
        periodic_indices=(0,),
    )
    assert np.rad2deg(images[1].values[0]) == pytest.approx(-180.0)
    assert images[-1].values[1] == pytest.approx(1.0)


def test_sonic_ring_path_supports_a_coordinate_metric():
    landmarks = (
        SonicRingPathLandmark("A", (0.0, 0.0)),
        SonicRingPathLandmark("B", (1.0, 0.0)),
        SonicRingPathLandmark("C", (1.0, 1.0)),
    )
    images = build_sonic_ring_path(
        landmarks,
        images_per_segment=2,
        metric=np.diag((4.0, 1.0)),
    )
    assert images[1].arc_fraction == pytest.approx(2.0 / 3.0)
    assert images[2].arc_fraction == pytest.approx(1.0)


def test_five_ring_pseudorotation_cycle_is_closed_and_metric_invariant():
    metric = np.asarray(((4.0, 0.5), (0.5, 2.0)))
    reference = np.asarray((0.20, 0.50))
    images = build_sonic_pseudorotation_cycle(reference, images=9, metric=metric)

    assert len(images) == 9
    np.testing.assert_allclose(images[0].values, reference, atol=1.0e-14)
    np.testing.assert_allclose(images[-1].values, reference, atol=1.0e-14)
    amplitude2 = float(reference @ metric @ reference)
    for image in images:
        values = np.asarray(image.values)
        assert float(values @ metric @ values) == pytest.approx(amplitude2)


@pytest.mark.parametrize("ring_size", range(3, 17))
def test_cyclic_ring_automorphisms_are_complete_and_unique(ring_size):
    automorphisms = cyclic_ring_automorphisms(ring_size)
    assert len(automorphisms) == 2 * ring_size
    assert len(set(automorphisms)) == 2 * ring_size
    assert all(sorted(permutation) == list(range(ring_size)) for permutation in automorphisms)


def test_path_variant_selection_is_global_and_accepts_fixed_endpoints():
    groups = (
        (0.0,),
        (8.0, 2.0),
        (9.0, 3.0),
        (4.0,),
    )
    selection = select_minimum_cost_path_variants(
        groups, lambda left, right: (float(right) - float(left)) ** 2
    )
    assert selection.variant_indices == (0, 1, 1, 0)
    assert selection.total_cost == pytest.approx(6.0)


def test_path_variant_selection_rejects_invalid_distance():
    with pytest.raises(ValueError, match="finite and non-negative"):
        select_minimum_cost_path_variants(((0,), (1,)), lambda _left, _right: -1.0)


def test_labelled_graph_automorphisms_recover_cycle_group_and_filter_substitution():
    size = 6
    adjacency = np.zeros((size, size), dtype=bool)
    for index in range(size):
        adjacency[index, (index + 1) % size] = True
        adjacency[(index + 1) % size, index] = True

    assert set(labelled_graph_automorphisms(adjacency)) == set(cyclic_ring_automorphisms(size))
    substituted = labelled_graph_automorphisms(
        adjacency,
        vertex_labels=("X", "C", "C", "C", "C", "C"),
    )
    assert len(substituted) == 2
    assert all(permutation[0] == 0 for permutation in substituted)


@pytest.mark.parametrize(
    "edges,labels",
    (
        (
            ((0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)),
            ("S", "C", "C", "S", "N"),
        ),
        (
            ((0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (4, 5), (5, 3)),
            ("C",) * 6,
        ),
    ),
    ids=("spiro", "fused"),
)
def test_labelled_graph_automorphisms_preserve_general_polycycle(edges, labels):
    size = len(labels)
    adjacency = np.zeros((size, size), dtype=bool)
    for left, right in edges:
        adjacency[left, right] = adjacency[right, left] = True
    automorphisms = labelled_graph_automorphisms(adjacency, vertex_labels=labels)
    assert automorphisms
    for permutation in automorphisms:
        np.testing.assert_array_equal(
            adjacency,
            adjacency[np.ix_(permutation, permutation)],
        )
        assert tuple(labels[index] for index in permutation) == labels


@pytest.mark.parametrize("ring_size", range(4, 17))
def test_cyclic_reference_basis_is_general_orthonormal_and_excludes_rigid_modes(ring_size):
    coefficients = _cyclic_reference_coefficients(ring_size, valence_angle=False)
    assert coefficients.shape == (ring_size, ring_size - 3)
    np.testing.assert_allclose(
        coefficients.T @ coefficients,
        np.eye(ring_size - 3),
        atol=2.0e-14,
    )

    atom_indices = np.arange(ring_size, dtype=float)
    excluded = np.column_stack(
        (
            np.ones(ring_size) / np.sqrt(float(ring_size)),
            np.sqrt(2.0 / float(ring_size)) * np.cos(2.0 * np.pi * atom_indices / float(ring_size)),
            np.sqrt(2.0 / float(ring_size)) * np.sin(2.0 * np.pi * atom_indices / float(ring_size)),
        )
    )
    np.testing.assert_allclose(excluded.T @ coefficients, 0.0, atol=2.0e-14)


def test_cyclic_reference_basis_is_identical_for_bend_and_puckering_alignment():
    np.testing.assert_allclose(
        _cyclic_reference_coefficients(11, valence_angle=True),
        _cyclic_reference_coefficients(11, valence_angle=False),
        atol=0.0,
    )


@pytest.mark.parametrize("ring_size", range(4, 17))
def test_cyclic_bend_fourier_rows_are_nonzero_and_independent(ring_size):
    rows = _cyclic_coordinates(
        tuple(range(ring_size)),
        valence_angle=True,
        prefix="RDef",
        start=1,
    )
    coefficients = np.asarray(
        [[coefficient for coefficient, _primitive in row.terms] for row in rows]
    )

    assert coefficients.shape == (ring_size - 3, ring_size)
    assert np.all(np.linalg.norm(coefficients, axis=1) > 0.99)
    assert np.linalg.matrix_rank(coefficients, tol=1.0e-12) == ring_size - 3


def test_condensed_ring_bends_assign_shared_internal_angles_once():
    domains = (
        _RingCoordinateDomain(1, (0, 1, 2, 3, 4, 5), "C1", "MEDIUM", 1, False, ""),
        _RingCoordinateDomain(2, (0, 1, 2, 3, 6, 7, 8), "C1", "MEDIUM", 1, False, ""),
    )
    rows = _ring_bend_block(domains, coords=np.zeros((9, 3)), svd_local=False)

    assert len(rows) == 7
    first_sources = {
        tuple(sorted((primitive.atoms[0], primitive.atoms[2]))) + (primitive.atoms[1],)
        for coordinate in rows[:3]
        for _coefficient, primitive in coordinate.terms
    }
    second_sources = {
        tuple(sorted((primitive.atoms[0], primitive.atoms[2]))) + (primitive.atoms[1],)
        for coordinate in rows[3:]
        for _coefficient, primitive in coordinate.terms
    }
    assert first_sources.isdisjoint(second_sources)
    assert all("BASIS=CONDENSED_RING_COMPLEMENT" in row.diagnostic for row in rows[3:])
    assert all("SHARED_ANGLE_SOURCES=2" in row.diagnostic for row in rows[3:])
    assert all("EXCLUDED_SHARED_SOURCES=2" in row.diagnostic for row in rows[3:])

    primitive_basis = tuple(
        dict.fromkeys(
            primitive
            for coordinate in rows
            for _coefficient, primitive in coordinate.terms
        )
    )
    primitive_index = {primitive: index for index, primitive in enumerate(primitive_basis)}
    coefficient_rows = np.zeros((len(rows), len(primitive_basis)))
    for row_index, coordinate in enumerate(rows):
        for coefficient, primitive in coordinate.terms:
            coefficient_rows[row_index, primitive_index[primitive]] += coefficient
    assert np.linalg.matrix_rank(coefficient_rows, tol=1.0e-12) == 7
    np.testing.assert_allclose(
        coefficient_rows @ coefficient_rows.T,
        np.eye(7),
        atol=2.0e-14,
    )


@pytest.mark.parametrize("ring_size", range(4, 17))
def test_balanced_triangular_flap_tree_has_exact_minimal_dimension(ring_size):
    ring = tuple(range(ring_size))
    anchors = _balanced_ring_anchors(ring_size)
    stencils = _triangular_flap_stencil(ring)

    assert len(stencils) == ring_size - 3
    assert len(set(stencils)) == ring_size - 3
    gaps = (
        anchors[1] - anchors[0],
        anchors[2] - anchors[1],
        ring_size - anchors[2] + anchors[0],
    )
    assert max(gaps) - min(gaps) <= 1
    assert all(len(set(atoms)) == 4 for atoms in stencils)


def test_six_ring_triangular_flaps_recover_hill_reilly_reference_triangle():
    assert _balanced_ring_anchors(6) == (0, 2, 4)
    assert _triangular_flap_stencil(tuple(range(6))) == (
        (4, 0, 2, 1),
        (0, 2, 4, 3),
        (2, 4, 0, 5),
    )


def test_minimum_ring_policy_keeps_nonaromatic_charm_independent_of_legacy_request():
    phases = 2.0 * np.pi * np.arange(6, dtype=float) / 6.0
    coordinates = np.column_stack(
        (1.4 * np.cos(phases), 1.4 * np.sin(phases), np.zeros(6))
    )
    atoms = ("C",) * 6

    default = build_gicforge_python_model(atoms, coordinates, primitive_fallback=False)
    compatibility = build_gicforge_python_model(
        atoms,
        coordinates,
        primitive_fallback=False,
        ring_puckering_model="local_out_of_plane",
    )
    with pytest.warns(DeprecationWarning, match="legacy/deprecated"):
        legacy = build_gicforge_python_model(
            atoms,
            coordinates,
            primitive_fallback=False,
            ring_puckering_model="endocyclic_dihedral",
        )

    default_ring = [item for item in default.primitive_candidates if item.block == "RPck"]
    compatibility_ring = [
        item for item in compatibility.primitive_candidates if item.block == "RPck"
    ]
    legacy_ring = [item for item in legacy.primitive_candidates if item.block == "RPck"]
    assert len(default_ring) == len(compatibility_ring) == len(legacy_ring) == 3
    assert all(item.dominant_kind == "out_of_plane_height" for item in default_ring)
    assert all(item.dominant_kind == "out_of_plane_height" for item in compatibility_ring)
    assert all(item.dominant_kind == "out_of_plane_height" for item in legacy_ring)
    assert all("MODEL=CHARM" in item.diagnostic for item in default_ring)


def test_sonic_construction_policy_keeps_explicit_models_and_localizes_aromatic_default():
    policy = SONIC_CONSTRUCTION_POLICY

    assert policy.effective_ring_model("triangular_flap", aromatic=False) == "triangular_flap"
    assert policy.effective_ring_model("triangular_flap", aromatic=True) == "local_out_of_plane"
    assert policy.effective_ring_model("charm", aromatic=True) == "charm"
    assert policy.effective_ring_model("local_out_of_plane", aromatic=True) == (
        "local_out_of_plane"
    )
    assert policy.is_analytic_salc(
        block="RPck",
        diagnostic="LOCAL_SALC KIND=RING_OUT_OF_PLANE",
    )


@pytest.mark.parametrize("ring_size", range(11, 17))
def test_minimum_ring_policy_replaces_deprecated_dihedrals_with_charm(ring_size):
    phases = 2.0 * np.pi * np.arange(ring_size, dtype=float) / float(ring_size)
    radius = 1.4 / (2.0 * np.sin(np.pi / float(ring_size)))
    coordinates = np.column_stack(
        (
            radius * np.cos(phases),
            radius * np.sin(phases),
            0.2 * np.cos(2.0 * phases + 0.1),
        )
    )

    with pytest.warns(DeprecationWarning, match="legacy/deprecated"):
        model = build_gicforge_python_model(
            ("C",) * ring_size,
            coordinates,
            primitive_fallback=False,
            ring_puckering_model="endocyclic_dihedral",
        )

    ring_coordinates = [item for item in model.primitive_candidates if item.block == "RPck"]
    assert len(ring_coordinates) == ring_size - 3
    assert all("MODEL=CHARM" in item.diagnostic for item in ring_coordinates)
    assert all(item.dominant_kind == "out_of_plane_height" for item in ring_coordinates)
    assert not any("FALLBACK=" in item.diagnostic for item in ring_coordinates)


def test_flap_quaternion_is_unit_norm_and_recovers_signed_exponential_angle():
    coordinates = np.asarray([[0.0, 1.0, 0.2], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, -0.3]])
    scalar, vector, recovered = _flap_quaternion((0, 1, 2, 3), coordinates)
    expected = eval_primitive(Primitive("dihedral", (0, 1, 2, 3)), coordinates)

    np.testing.assert_allclose(scalar * scalar + np.dot(vector, vector), 1.0, atol=2.0e-15)
    np.testing.assert_allclose(recovered, expected, atol=2.0e-15)
    assert scalar >= 0.0


def test_primitive_fallback_completes_cluster_rank_without_coordinate_overflow():
    edge = 2.022325394194
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (edge, 0.0, 0.0),
            (0.0, edge, 0.0),
            (0.0, 0.0, edge),
            (edge, edge, 0.0),
            (edge, 0.0, edge),
            (0.0, edge, edge),
            (edge, edge, edge),
            (edge / 2.0, edge / 2.0, edge / 2.0),
            (edge / 2.0, edge / 2.0, -edge / 2.0),
            (edge / 2.0, -edge / 2.0, edge / 2.0),
            (-edge / 2.0, edge / 2.0, edge / 2.0),
            (-edge / 2.0, -edge / 2.0, -edge / 2.0),
        ),
        dtype=float,
    )
    model = build_gicforge_python_model(
        ("Al",) * len(coordinates),
        coordinates,
        primitive_fallback=True,
        impdih=True,
    )
    target_rank = 3 * len(coordinates) - 6
    assert model.target_rank == target_rank
    assert len(model.coordinates) == target_rank
    assert model.diagnostics["final_rank"] == target_rank


def test_charm_six_ring_sources_reproduce_the_published_four_plane_averages():
    sources = _charm_height_source_primitives(tuple(range(6)))
    expected_c1 = {
        frozenset((1, 5, 4)),
        frozenset((1, 5, 2)),
        frozenset((1, 4, 2)),
        frozenset((5, 4, 2)),
    }
    expected_c4 = {
        frozenset((1, 5, 4)),
        frozenset((1, 5, 2)),
        frozenset((1, 4, 2)),
        frozenset((5, 4, 2)),
    }

    assert len(sources) == 6
    assert {frozenset(primitive.atoms[:3]) for primitive in sources[0]} == expected_c1
    assert {frozenset(primitive.atoms[:3]) for primitive in sources[3]} == expected_c4
    assert all(primitive.atoms[-1] == 0 for primitive in sources[0])
    assert all(primitive.atoms[-1] == 3 for primitive in sources[3])
    assert all(primitive.kind == "out_of_plane_height" for group in sources for primitive in group)
    coordinates = np.asarray(
        [
            [-1.26100593, -0.72804212, 0.23154200],
            [-1.26100593, 0.72804212, -0.23154200],
            [0.00000000, 1.45608423, 0.23154200],
            [1.26100593, 0.72804212, -0.23154200],
            [1.26100593, -0.72804212, 0.23154200],
            [0.00000000, -1.45608423, -0.23154200],
        ]
    )
    published_plane_orders = (
        (1, 5, 4),
        (1, 5, 2),
        (1, 4, 2),
        (5, 4, 2),
    )
    for target in (0, 3):
        generated = np.mean(
            [eval_primitive(primitive, coordinates) for primitive in sources[target]]
        )
        published = np.mean(
            [
                eval_primitive(
                    Primitive("out_of_plane_height", plane + (target,)),
                    coordinates,
                )
                for plane in published_plane_orders
            ]
        )
        assert generated == pytest.approx(published, abs=2.0e-15)


@pytest.mark.parametrize("ring_size", range(4, 17))
def test_charm_chart_is_generic_minimal_and_full_rank(ring_size):
    phases = 2.0 * np.pi * np.arange(ring_size, dtype=float) / float(ring_size)
    coordinates = np.column_stack(
        (
            1.25 * np.cos(phases),
            1.15 * np.sin(phases),
            0.13 * np.cos(2.0 * phases + 0.17) + 0.04 * np.sin(3.0 * phases),
        )
    )
    ring = tuple(range(ring_size))
    sources = _charm_height_source_primitives(ring)
    chart = _cyclic_charm_coordinates(
        ring,
        coords=coordinates,
        prefix="RPck",
        start=1,
    )

    assert len(sources) == ring_size
    assert len(chart) == ring_size - 3
    assert all(coordinate.dominant_kind == "out_of_plane_height" for coordinate in chart)
    assert all("MODEL=CHARM" in coordinate.diagnostic for coordinate in chart)
    assert all(len(group) <= max(4, ring_size - 1) for group in sources)


@pytest.mark.parametrize("ring_size", range(5, 13))
def test_aromatic_local_u_chart_is_minimal_and_independent_of_cycle_orientation(ring_size):
    phases = 2.0 * np.pi * np.arange(ring_size, dtype=float) / float(ring_size)
    coordinates = np.column_stack(
        (1.4 * np.cos(phases), 1.4 * np.sin(phases), np.zeros(ring_size))
    )
    ring = tuple(range(ring_size))
    forward = tuple(
        _cyclic_out_of_plane_coordinates(
            ring,
            coords=coordinates,
            prefix="RPck",
            start=1,
        )
    )
    reverse = tuple(
        _cyclic_out_of_plane_coordinates(
            tuple(reversed(ring)),
            coords=coordinates,
            prefix="RPck",
            start=1,
        )
    )
    forward_b = _coordinate_b_matrix(forward, coordinates)
    reverse_b = _coordinate_b_matrix(reverse, coordinates)

    assert len(forward) == len(reverse) == ring_size - 3
    assert np.linalg.matrix_rank(forward_b, tol=1.0e-8) == ring_size - 3
    assert np.linalg.matrix_rank(reverse_b, tol=1.0e-8) == ring_size - 3
    assert np.linalg.matrix_rank(np.vstack((forward_b, reverse_b)), tol=1.0e-8) == ring_size - 3
    assert all(
        coordinate.dominant_kind == "out_of_plane" for coordinate in (*forward, *reverse)
    )


def test_charm_chart_has_fully_analytic_b_prime():
    ring_size = 5
    phases = 2.0 * np.pi * np.arange(ring_size, dtype=float) / ring_size
    coordinates = np.column_stack(
        (1.2 * np.cos(phases), 1.1 * np.sin(phases), 0.16 * np.cos(2.0 * phases + 0.2))
    )
    chart = _cyclic_charm_coordinates(
        tuple(range(ring_size)),
        coords=coordinates,
        prefix="RPck",
        start=1,
    )
    unique = tuple(
        dict.fromkeys(primitive for item in chart for _coefficient, primitive in item.terms)
    )
    identifier = {primitive: f"P{index:03d}" for index, primitive in enumerate(unique, start=1)}
    primitives = tuple(
        GICPrimitive(
            identifier[item],
            identifier[item],
            "RING_PUCKER_COMPONENT",
            "H",
            tuple(atom + 1 for atom in item.atoms),
        )
        for item in unique
    )
    gics = tuple(
        FrozenGIC(
            f"GIC{index:03d}",
            item.name,
            "RING_PUCKER_COMPONENT",
            "A",
            identifier[item.terms[0][1]],
            "NONE",
            tuple((identifier[primitive], coefficient) for coefficient, primitive in item.terms),
        )
        for index, item in enumerate(chart, start=1)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=ring_size - 3,
        rank=ring_size - 3,
        candidate_count=len(primitives),
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=gics,
    )
    analytic = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        zero_tolerance_per_angstrom2=1.0e-13,
    )
    numerical = build_sparse_gic_b_matrix_derivative_numerical(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=2.0e-5,
        zero_tolerance_per_angstrom2=1.0e-13,
    )

    assert analytic.analytic_primitive_count == len(primitives)
    assert analytic.numerical_fallback_primitives == ()
    np.testing.assert_allclose(analytic.to_dense(), numerical.to_dense(), atol=3.0e-9)


@pytest.mark.parametrize(
    ("molecule", "minimum_ring_rows", "expected_function"),
    (
        ("azulene.inp", 6, "SOOP"),
        ("spiro.inp", 6, "SOOP"),
        ("norbornane.inp", 3, "SOOP"),
        ("cubane.inp", 0, None),
    ),
)
def test_charm_domains_cover_fused_spiro_bridged_and_cage_systems(
    tmp_path,
    molecule,
    minimum_ring_rows,
    expected_function,
):
    source = _test_molecule_path(molecule)
    xyzin = tmp_path / f"{Path(molecule).stem}.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=False,
        ring_puckering_model="charm",
    )
    ring_rows = [gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"]

    assert definition.rank == definition.target_rank
    assert len(ring_rows) >= minimum_ring_rows
    if expected_function is not None:
        assert any(
            primitive.function == expected_function
            for primitive in definition.primitives
            if primitive.family == "RING_PUCKER_COMPONENT"
        )


def test_charm_fourier_components_supply_pole_safe_ring_phases(tmp_path):
    source = _test_molecule_path("oxane.smi")
    xyzin = tmp_path / "oxane.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=False,
        ring_puckering_model="charm",
    )

    phases = tuple(
        record
        for record in definition.periodic_coordinate_estimates
        if record.target == "RING_PUCKERING_PHASE"
    )
    assert len(phases) == 2
    assert {record.coordinate_domain for record in phases} == {
        "PERIODIC_2PI",
        "BOUNDED_0_PI",
    }
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}
    gic_by_name = {gic.name: gic for gic in definition.gics}
    for phase in phases:
        for name in phase.source_coordinates:
            gic = gic_by_name[name]
            components = gic.coefficients or ((gic.primitive_id, 1.0),)
            assert all(primitive_by_id[identifier].function == "SOOP" for identifier, _ in components)


def test_public_charm_builder_consumes_an_oracle_ordered_cycle_directly() -> None:
    from matrix_smith import build_charm_ring_coordinates

    angles = 2.0 * np.pi * np.arange(6, dtype=float) / 6.0
    coordinates = np.column_stack(
        (
            1.4 * np.cos(angles),
            1.4 * np.sin(angles),
            np.asarray((0.45, -0.45, 0.45, -0.45, 0.45, -0.45)),
        )
    )
    rows = build_charm_ring_coordinates(tuple(range(6)), coordinates)

    assert len(rows) == 3
    assert all(row.name.startswith("RPck") for row in rows)
    assert all(
        primitive.kind == "out_of_plane_height"
        for row in rows
        for _coefficient, primitive in row.terms
    )


@pytest.mark.parametrize("ring_size", (5, 6, 7, 8))
def test_triangular_flap_b_prime_is_analytic_and_matches_gradient_differences(ring_size):
    phases = 2.0 * np.pi * np.arange(ring_size, dtype=float) / float(ring_size)
    coordinates = np.column_stack(
        (
            1.3 * np.cos(phases),
            1.3 * np.sin(phases),
            0.17 * np.cos(2.0 * phases + 0.23) + 0.04 * np.sin(3.0 * phases),
        )
    )
    step = 2.0e-5
    for index, atoms in enumerate(_triangular_flap_stencil(tuple(range(ring_size)))):
        primitive = Primitive("dihedral", atoms)
        contract = GICPrimitive(
            identifier=f"P{index + 1:03d}",
            name=f"Flap{index + 1}",
            family="RING_PUCKER_COMPONENT",
            function="D",
            atoms=tuple(atom + 1 for atom in atoms),
        )
        sparse = analytic_primitive_second_derivative(contract, coordinates)
        analytic = np.zeros((coordinates.size, coordinates.size), dtype=float)
        for row, column, value in sparse.entries:
            analytic[row, column] = value
        numerical = np.zeros_like(analytic)
        for column in range(coordinates.size):
            plus = coordinates.copy().reshape(-1)
            minus = coordinates.copy().reshape(-1)
            plus[column] += step
            minus[column] -= step
            plus_gradient = grad_primitive(primitive, plus.reshape(coordinates.shape)).reshape(-1)
            minus_gradient = grad_primitive(primitive, minus.reshape(coordinates.shape)).reshape(-1)
            numerical[:, column] = (plus_gradient - minus_gradient) / (2.0 * step)

        assert sparse.analytic
        np.testing.assert_allclose(analytic, analytic.T, atol=2.0e-11)
        np.testing.assert_allclose(analytic, numerical, atol=3.0e-6, rtol=3.0e-6)


@pytest.mark.parametrize("ring_size", (5, 6, 7, 8))
def test_curvilinear_ring_fourier_b_prime_is_analytic_and_matches_o4_audit(ring_size):
    phases = 2.0 * np.pi * np.arange(ring_size, dtype=float) / float(ring_size)
    coordinates = np.column_stack(
        (
            1.2 * np.cos(phases),
            1.2 * np.sin(phases),
            0.16 * np.cos(2.0 * phases + 0.3) + 0.05 * np.sin(3.0 * phases - 0.2),
        )
    )
    primitive_atoms = tuple(
        (
            index + 1,
            (index - 1) % ring_size + 1,
            (index + 2) % ring_size + 1,
            (index + 1) % ring_size + 1,
        )
        for index in range(ring_size)
    )
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{index + 1:03d}",
            name=f"U{index + 1}",
            family="RING_PUCKER_SOURCE",
            function="U",
            atoms=atoms,
        )
        for index, atoms in enumerate(primitive_atoms)
    )
    coefficients = _cyclic_reference_coefficients(ring_size, valence_angle=False)
    gics = tuple(
        FrozenGIC(
            identifier=f"GIC{mode + 1:03d}",
            name=f"RPck{mode + 1:04d}",
            family="RING_PUCKER_COMPONENT",
            irrep="A",
            primitive_id=primitives[0].identifier,
            gaussian_expression="NONE",
            coefficients=tuple(
                (primitive.identifier, float(coefficient))
                for primitive, coefficient in zip(primitives, coefficients[:, mode])
                if abs(float(coefficient)) > 1.0e-14
            ),
        )
        for mode in range(ring_size - 3)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=ring_size - 3,
        rank=ring_size - 3,
        candidate_count=ring_size,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=gics,
    )

    analytic_b = np.asarray(
        build_gic_b_matrix(definition, coordinates_angstrom=coordinates).rows,
        dtype=float,
    )
    numerical_b = np.zeros_like(analytic_b)
    primitive_by_id = {primitive.identifier: primitive for primitive in primitives}
    b_step = 1.0e-6
    for column in range(3 * ring_size):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[column] += b_step
        minus[column] -= b_step
        plus = plus.reshape(coordinates.shape)
        minus = minus.reshape(coordinates.shape)
        for mode, gic in enumerate(gics):
            plus_value = sum(
                coefficient * _primitive_value(primitive_by_id[primitive_id], plus)
                for primitive_id, coefficient in gic.coefficients
            )
            minus_value = sum(
                coefficient * _primitive_value(primitive_by_id[primitive_id], minus)
                for primitive_id, coefficient in gic.coefficients
            )
            numerical_b[mode, column] = (plus_value - minus_value) / (2.0 * b_step)
    np.testing.assert_allclose(analytic_b, numerical_b, atol=3.0e-10)

    analytic = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        zero_tolerance_per_angstrom2=1.0e-13,
    )
    numerical = build_sparse_gic_b_matrix_derivative_numerical(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=2.0e-5,
        zero_tolerance_per_angstrom2=1.0e-13,
    )

    assert analytic.shape == (ring_size - 3, 3 * ring_size, 3 * ring_size)
    assert analytic.analytic_primitive_count == ring_size
    assert analytic.numerical_fallback_primitives == ()
    np.testing.assert_allclose(analytic.to_dense(), numerical.to_dense(), atol=2.0e-9)
    np.testing.assert_allclose(
        analytic.to_dense(), analytic.to_dense().transpose(0, 2, 1), atol=2.0e-12
    )


def test_sparse_parallel_first_b_derivative_contracts_the_nonstationary_curvature():
    coordinates = np.asarray(
        [[-0.45, 0.20, -0.10], [0.80, -0.35, 0.55], [4.0, 3.0, -2.0]],
        dtype=float,
    )
    primitive = GICPrimitive(
        identifier="P001",
        name="Str0001",
        family="STRETCH",
        function="R",
        atoms=(1, 2),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=(primitive,),
        gics=(
            FrozenGIC(
                identifier="GIC001",
                name="Str0001",
                family="STRETCH",
                irrep="A",
                primitive_id="P001",
                gaussian_expression="R(1,2)",
                coefficients=(("P001", 1.0),),
            ),
        ),
    )

    derivative = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=8.0e-5,
        parallel_workers=2,
    )
    serial = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=8.0e-5,
        parallel_workers=1,
    )
    numerical_audit = build_sparse_gic_b_matrix_derivative_numerical(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=8.0e-5,
        parallel_workers=2,
    )
    pic = build_sparse_pic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=8.0e-5,
        parallel_workers=2,
    )
    assert derivative.shape == (1, 9, 9)
    assert derivative.density < 0.5
    assert all(item.nnz == 0 for item in derivative.slices[6:])
    np.testing.assert_allclose(derivative.to_dense(), serial.to_dense(), atol=0.0)
    np.testing.assert_allclose(derivative.to_dense(), pic.to_dense(), atol=0.0)
    np.testing.assert_allclose(derivative.to_dense(), numerical_audit.to_dense(), atol=2.0e-10)
    assert derivative.stencil == "ANALYTIC_SECOND_ORDER_FORWARD_AD"
    assert derivative.analytic_primitive_count == 1
    assert derivative.numerical_fallback_primitives == ()
    assert numerical_audit.stencil == "FIVE_POINT_CENTERED_O4"
    assert derivative.to_dict()["tensor_convention"] == "D[i,a,b]=dB[i,a]/dx[b]"

    internal_gradient = np.array([2.3])
    expected = np.zeros((9, 9), dtype=float)
    audit_step = 1.0e-5
    for column in range(9):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[column] += audit_step
        minus[column] -= audit_step
        b_plus = np.asarray(
            build_gic_b_matrix(
                definition, coordinates_angstrom=plus.reshape(coordinates.shape)
            ).rows
        )
        b_minus = np.asarray(
            build_gic_b_matrix(
                definition, coordinates_angstrom=minus.reshape(coordinates.shape)
            ).rows
        )
        expected[:, column] = (b_plus.T @ internal_gradient - b_minus.T @ internal_gradient) / (
            2.0 * audit_step
        )

    np.testing.assert_allclose(
        derivative.contract_internal_gradient(internal_gradient, symmetrize=False),
        expected,
        atol=2.0e-9,
    )
    np.testing.assert_allclose(expected, expected.T, atol=2.0e-9)


@pytest.mark.parametrize(
    ("function", "atoms", "mode"),
    (
        ("R", (1, 2), 0),
        ("A", (1, 2, 3), 0),
        ("D", (1, 2, 3, 4), 0),
        ("U", (1, 2, 3, 4), 0),
        ("L", (1, 2, 3), -1),
        ("L", (1, 2, 3), 1),
    ),
)
def test_analytic_primitive_b_derivatives_match_independent_o4_audit(function, atoms, mode):
    coordinates = np.array(
        [
            [0.10, 0.20, -0.10],
            [1.25, 0.05, 0.20],
            [1.80, 1.10, -0.15],
            [2.60, 1.25, 0.90],
        ]
    )
    primitive = GICPrimitive(
        identifier="P001",
        name=function,
        family="TEST",
        function=function,
        atoms=atoms,
        mode=mode,
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=(primitive,),
        gics=(
            FrozenGIC(
                identifier="GIC001",
                name=function,
                family="TEST",
                irrep="A",
                primitive_id="P001",
                gaussian_expression="NONE",
                coefficients=(("P001", 1.0),),
            ),
        ),
    )

    analytic = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=2,
    )
    numerical = build_sparse_gic_b_matrix_derivative_numerical(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=2.0e-5,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=2,
    )

    np.testing.assert_allclose(analytic.to_dense(), numerical.to_dense(), atol=5.0e-10)
    np.testing.assert_allclose(
        analytic.to_dense(), analytic.to_dense().transpose(0, 2, 1), atol=1.0e-12
    )
    assert analytic.numerical_fallback_primitives == ()


def test_analytic_b_derivative_combines_primitive_hessians_into_sonic():
    coordinates = np.array([[0.0, 0.0, 0.0], [1.1, 0.1, 0.0], [1.7, 1.0, 0.2]], dtype=float)
    primitives = (
        GICPrimitive("P001", "R12", "STRETCH", "R", (1, 2)),
        GICPrimitive("P002", "A123", "BEND", "A", (1, 2, 3)),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=2,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=(
            FrozenGIC(
                "GIC001",
                "mixed SONIC",
                "MIXED",
                "A",
                "P001",
                "NONE",
                (("P001", 0.6), ("P002", -0.8)),
            ),
        ),
    )

    analytic = build_sparse_gic_b_matrix_derivative(
        definition, coordinates_angstrom=coordinates, parallel_workers=2
    )
    numerical = build_sparse_gic_b_matrix_derivative_numerical(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=2.0e-5,
        parallel_workers=2,
    )

    np.testing.assert_allclose(analytic.to_dense(), numerical.to_dense(), atol=5.0e-10)
    assert analytic.analytic_primitive_count == 2


def test_analytic_b_derivative_covers_ring_and_fragment_primitive_families():
    coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.1, 0.2],
            [1.8, 1.0, -0.1],
            [2.5, 1.2, 0.9],
            [4.0, 0.2, 0.1],
            [5.0, 0.4, 0.3],
        ]
    )
    primitives = (
        GICPrimitive("P001", "FC", "FRAGMENT", "FC_DIST", (1, 2), ref_atoms=(5, 6)),
        GICPrimitive("P002", "FCA", "FRAGMENT", "FCA_DIST", (1, 2), ref_atoms=(5,)),
        GICPrimitive("P003", "FT", "FRAGMENT", "FTRANS", (1, 2), mode=2, ref_atoms=(5, 6)),
        GICPrimitive("P004", "IMPD", "OOP", "IMPD", (1, 2, 3, 4)),
        GICPrimitive(
            "P005",
            "RPCB",
            "RING",
            "RPCB",
            (1, 2, 3, 4),
            refs=("0.7:1-2-3", "-0.4:2-3-4"),
        ),
        GICPrimitive(
            "P006",
            "RPCK",
            "RING",
            "RPCK",
            (1, 2, 3, 4),
            refs=("0.7:1-2-3-4", "-0.4:2-3-4-5"),
        ),
        GICPrimitive(
            "P007",
            "FROT",
            "FRAGMENT",
            "FROT",
            (1, 2, 3),
            mode=1,
            ref_atoms=(4, 5, 6),
            frame_atoms=(2, 3),
            ref_frame_atoms=(5, 6),
        ),
    )
    gics = tuple(
        FrozenGIC(
            f"GIC{index:03d}",
            primitive.name,
            primitive.family,
            "A",
            primitive.identifier,
            "NONE",
            ((primitive.identifier, 1.0),),
        )
        for index, primitive in enumerate(primitives, start=1)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=len(gics),
        rank=len(gics),
        candidate_count=len(primitives),
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=gics,
    )

    analytic = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=4,
    )
    numerical = build_sparse_gic_b_matrix_derivative_numerical(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=2.0e-5,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=4,
    )

    np.testing.assert_allclose(analytic.to_dense(), numerical.to_dense(), atol=7.0e-10)
    assert analytic.analytic_primitive_count == len(primitives)
    assert analytic.numerical_fallback_primitives == ()


def test_analytic_out_of_plane_derivative_obeys_oracle_primitive_convention():
    coordinates = np.array([[0.1, 0.2, 0.4], [1.2, 0.0, 0.0], [0.0, 1.1, 0.1], [-0.2, -0.1, 1.2]])
    primitive = GICPrimitive("P001", "OuPl", "OUT_OF_PLANE", "U", (1, 2, 3, 4))
    definition = GICDefinition(
        backend="matrix-smith-gicforge.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=(primitive,),
        gics=(FrozenGIC("GIC001", "OuPl", "OUT_OF_PLANE", "A", "P001", "U(1,2,3,4)"),),
    )

    analytic = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=2,
    )
    numerical = build_sparse_gic_b_matrix_derivative_numerical(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=2.0e-5,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=2,
    )
    pic = build_sparse_pic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=2,
    )

    np.testing.assert_allclose(analytic.to_dense(), numerical.to_dense(), atol=7.0e-10)
    np.testing.assert_allclose(analytic.to_dense(), pic.to_dense(), atol=1.0e-12)
    assert analytic.numerical_fallback_primitives == ()


def test_gicforge_value_subset_batches_shared_primitive_evaluation(monkeypatch):
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [1.5, 0.9, 0.0]],
        dtype=float,
    )
    primitives = (
        GICPrimitive("P001", "R1", "STRETCH", "R", (1, 2)),
        GICPrimitive("P002", "R2", "STRETCH", "R", (2, 3)),
        GICPrimitive("P003", "A1", "BEND", "A", (1, 2, 3)),
    )
    definition = GICDefinition(
        backend="matrix-smith-gicforge.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=2,
        rank=2,
        candidate_count=3,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=(
            FrozenGIC(
                "GIC001",
                "sumR",
                "STRETCH",
                "A",
                "P001",
                "NONE",
                (("P001", 1.0), ("P002", 1.0)),
            ),
            FrozenGIC(
                "GIC002",
                "bendR",
                "BEND",
                "A",
                "P003",
                "NONE",
                (("P002", -0.5), ("P003", 1.0)),
            ),
        ),
    )
    displaced = coordinates.copy()
    displaced[2] += np.asarray([0.15, -0.05, 0.2])
    expected = np.asarray(
        [
            evaluate_gic_value(definition, index, coordinates_angstrom=displaced)
            for index in range(2)
        ]
    )

    import matrix_smith.evaluation as evaluation
    import matrix_smith.coordinate_kernel.primitives as primitive_api
    import matrix_chem

    evaluation._gicforge_reference_primitive_values.cache_clear()
    evaluation._gicforge_value_plan.cache_clear()
    original = primitive_api.eval_primitives
    calls = []
    native_calls = []

    def counted(primitives_to_evaluate, point):
        calls.append(len(tuple(primitives_to_evaluate)))
        return original(primitives_to_evaluate, point)

    original_native = matrix_chem.evaluate_compiled_local_primitive_plan

    def counted_native(plan, point):
        native_calls.append(len(plan.kinds))
        return original_native(plan, point)

    monkeypatch.setattr(primitive_api, "eval_primitives", counted)
    monkeypatch.setattr(matrix_chem, "evaluate_compiled_local_primitive_plan", counted_native)
    actual = evaluate_gic_values_subset(
        definition,
        (0, 1),
        coordinates_angstrom=displaced,
    )

    np.testing.assert_allclose(actual, expected, atol=1.0e-14)
    assert calls == [3]
    assert native_calls == [3]


def test_native_gic_local_b_rows_use_compiled_oracle_batch():
    from matrix_smith.evaluation import _compiled_local_gic_primitive_rows
    from matrix_smith.numerics import _sparse_analytic_b_row

    coordinates = np.asarray(
        [[0.1, 0.2, 0.3], [1.2, -0.1, 0.4], [-0.3, 1.1, -0.2], [0.6, 0.7, 1.4]],
        dtype=float,
    )
    primitives = (
        GICPrimitive("P001", "R", "STRETCH", "R", (1, 2)),
        GICPrimitive("P002", "A", "BEND", "A", (1, 2, 3)),
        GICPrimitive("P003", "D", "TORSION", "D", (1, 2, 3, 4)),
        GICPrimitive("P004", "U", "OUT_OF_PLANE", "U", (1, 2, 3, 4)),
        GICPrimitive("P005", "H", "RING_PUCKER_COMPONENT", "H", (1, 2, 3, 4)),
    )
    compiled = _compiled_local_gic_primitive_rows(primitives, coordinates)
    if compiled is None:
        pytest.skip("matrix_chem native primitive kernel is unavailable")
    reference = tuple(
        _sparse_analytic_b_row(primitive, coordinates).to_dense()
        for primitive in primitives
    )
    np.testing.assert_allclose(
        np.vstack([row.to_dense() for row in compiled]),
        np.vstack(reference),
        rtol=0.0,
        atol=2.0e-13,
    )


def test_compiled_smith_csr_covers_complete_primitive_atlas():
    from matrix_smith.evaluation import compiled_gic_primitive_csr
    from matrix_smith.numerics import _primitive_value, _sparse_analytic_b_row

    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0], [1.1, 0.1, 0.2], [1.8, 1.0, -0.1],
            [2.5, 1.2, 0.9], [4.0, 0.2, 0.1], [5.0, 0.4, 0.3],
            [4.4, 1.3, 1.1],
        ],
        dtype=float,
    )
    primitives = (
        GICPrimitive("R", "R", "LOCAL", "R", (1, 2)),
        # The inverse-distance chart used by fullerene and diffuse-contact
        # SONICs is part of the compiled SMITH atlas, not a Python fallback.
        GICPrimitive("IR", "IR", "LOCAL", "IR", (1, 2)),
        GICPrimitive("IR3", "IR3", "LOCAL", "IR3", (2, 3)),
        GICPrimitive("ER", "ER", "LOCAL", "ER", (3, 4)),
        GICPrimitive("A", "A", "LOCAL", "A", (1, 2, 3)),
        GICPrimitive("L1", "L1", "LOCAL", "L", (1, 2, 3), mode=-1),
        GICPrimitive("L2", "L2", "LOCAL", "L", (1, 2, 3), mode=-2, ref_atoms=(4,)),
        GICPrimitive("D", "D", "LOCAL", "D", (1, 2, 3, 4)),
        GICPrimitive("I", "I", "LOCAL", "IMPD", (1, 2, 3, 4)),
        GICPrimitive("U", "U", "LOCAL", "U", (1, 2, 3, 4)),
        GICPrimitive("H", "H", "LOCAL", "H", (1, 2, 3, 4)),
        GICPrimitive("FC", "FC", "FRAGMENT", "FC_DIST", (1, 2, 3), ref_atoms=(5, 6, 7)),
        GICPrimitive("FCA", "FCA", "FRAGMENT", "FCA_DIST", (1, 2, 3), ref_atoms=(5,)),
        GICPrimitive("CAD", "CAD", "FRAGMENT", "CENTER_ATOM_DIST", (1, 2), ref_atoms=(7,)),
        GICPrimitive("FT", "FT", "FRAGMENT", "FTRANS", (1, 2, 3), mode=2, ref_atoms=(5, 6, 7)),
        GICPrimitive("FTF", "FTF", "FRAGMENT", "FTRANS", (1, 2, 3), mode=1, ref_atoms=(5, 6, 7), ref_frame_atoms=(6, 7)),
        GICPrimitive("FLT", "FLT", "FRAGMENT", "FLIN_TRANS", (1, 2), mode=1, ref_atoms=(5, 6), ref_frame_atoms=(6,)),
        GICPrimitive("FAX", "FAX", "FRAGMENT", "FAXIS", (1, 2), mode=0, ref_atoms=(5, 6), frame_atoms=(2,), ref_frame_atoms=(6,)),
        GICPrimitive("FR", "FR", "FRAGMENT", "FROT", (1, 2, 3), mode=1, ref_atoms=(5, 6, 7), frame_atoms=(2, 3), ref_frame_atoms=(6, 7)),
        GICPrimitive("FRL0", "FRL0", "FRAGMENT", "FROT", (1, 2), mode=0, ref_atoms=(5, 6, 7), frame_atoms=(2,), ref_frame_atoms=(6, 7)),
        GICPrimitive("FRL1", "FRL1", "FRAGMENT", "FROT", (1, 2), mode=1, ref_atoms=(5, 6, 7), frame_atoms=(2,), ref_frame_atoms=(6, 7)),
        GICPrimitive("FRL2", "FRL2", "FRAGMENT", "FROT", (1, 2), mode=2, ref_atoms=(5, 6, 7), frame_atoms=(2,), ref_frame_atoms=(6, 7)),
        GICPrimitive("RB", "RB", "RING", "RPCB", (1, 2, 3, 4), refs=("0.7:1-2-3", "-0.4:2-3-4")),
        GICPrimitive("RK", "RK", "RING", "RPCK", (1, 2, 3, 4), refs=("0.7:1-2-3-4", "-0.4:2-3-4-5")),
        GICPrimitive("RU", "RU", "RING", "RPU", (1, 2, 3, 4), refs=("0.7:1-2-3-4", "-0.4:2-3-4-5")),
    )
    displaced = coordinates.copy()
    displaced[:, 0] += np.linspace(-0.015, 0.012, len(displaced))
    displaced[:, 1] += np.linspace(0.008, -0.011, len(displaced))
    native = compiled_gic_primitive_csr(
        primitives, displaced, reference_coords=coordinates
    )
    if native is None:
        pytest.skip("complete compiled SMITH primitive kernel is unavailable")
    values, data, indices, indptr = native
    rows = np.zeros((len(primitives), displaced.size), dtype=float)
    for row in range(len(primitives)):
        rows[row, indices[indptr[row] : indptr[row + 1]]] = data[
            indptr[row] : indptr[row + 1]
        ]
    expected_values = np.asarray(
        [_primitive_value(item, displaced, reference_coords=coordinates) for item in primitives]
    )
    expected_rows = np.vstack(
        [_sparse_analytic_b_row(item, displaced, reference_coords=coordinates).to_dense() for item in primitives]
    )
    np.testing.assert_allclose(values, expected_values, rtol=0.0, atol=2.0e-13)
    np.testing.assert_allclose(rows, expected_rows, rtol=0.0, atol=2.0e-13)


def test_compiled_smith_csr_parallel_rows_are_deterministic(monkeypatch):
    from matrix_smith.evaluation import compiled_gic_primitive_csr

    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.1, 0.1, 0.2], [1.8, 1.0, -0.1], [2.5, 1.2, 0.9]],
        dtype=float,
    )
    primitives = tuple(
        GICPrimitive(
            f"P{index:04d}",
            f"D{index:04d}",
            "LOCAL",
            "D",
            (1, 2, 3, 4),
        )
        for index in range(600)
    )
    monkeypatch.setenv("MATRIX_COORDINATE_THREADS", "1")
    serial = compiled_gic_primitive_csr(primitives, coordinates)
    monkeypatch.setenv("MATRIX_COORDINATE_THREADS", "8")
    parallel = compiled_gic_primitive_csr(primitives, coordinates)
    if serial is None or parallel is None:
        pytest.skip("complete compiled SMITH primitive kernel is unavailable")
    for serial_array, parallel_array in zip(serial, parallel, strict=True):
        np.testing.assert_array_equal(serial_array, parallel_array)


def test_compiled_csr_products_parallel_match_serial(monkeypatch):
    from matrix_chem import compiled_csr_matvec

    rows, columns, width = 1000, 300, 9
    indptr = np.arange(0, rows * width + 1, width, dtype=np.intp)
    indices = np.asarray(
        [(17 * row + 31 * item) % columns for row in range(rows) for item in range(width)],
        dtype=np.intp,
    )
    data = np.sin(np.arange(rows * width, dtype=float) * 0.013)
    right = np.cos(np.arange(columns, dtype=float) * 0.021)
    left = np.sin(np.arange(rows, dtype=float) * 0.017)
    monkeypatch.setenv("MATRIX_COORDINATE_THREADS", "1")
    serial = compiled_csr_matvec(data, indices, indptr, right, column_count=columns)
    serial_t = compiled_csr_matvec(
        data, indices, indptr, left, column_count=columns, transpose=True
    )
    monkeypatch.setenv("MATRIX_COORDINATE_THREADS", "8")
    parallel = compiled_csr_matvec(data, indices, indptr, right, column_count=columns)
    parallel_t = compiled_csr_matvec(
        data, indices, indptr, left, column_count=columns, transpose=True
    )
    np.testing.assert_array_equal(parallel, serial)
    np.testing.assert_allclose(parallel_t, serial_t, rtol=1.0e-14, atol=1.0e-14)


def test_gaussian_h_is_native_and_has_analytic_b_prime():
    coordinates = np.asarray(
        [[0.1, 0.2, 0.4], [1.2, 0.0, 0.0], [0.0, 1.1, 0.1], [-0.2, -0.1, 1.2]],
        dtype=float,
    )
    primitive = GICPrimitive("P001", "OuPlH", "OUT_OF_PLANE", "H", (1, 2, 3, 4))
    assert primitive.gaussian_expression() == "H(1,2,3,4)"
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=(primitive,),
        gics=(FrozenGIC("GIC001", "OuPlH", "OUT_OF_PLANE", "A", "P001", "H(1,2,3,4)"),),
    )
    analytic = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=2,
    )
    numerical = build_sparse_gic_b_matrix_derivative_numerical(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=2.0e-5,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=2,
    )
    np.testing.assert_allclose(analytic.to_dense(), numerical.to_dense(), atol=8.0e-10)
    assert analytic.analytic_primitive_count == 1
    assert analytic.numerical_fallback_primitives == ()


def test_analytic_linear_bend_derivatives_obey_oracle_frame_convention():
    coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.001, 0.002]], dtype=float)
    primitives = (
        GICPrimitive("P001", "Lin1", "LINEAR_BEND", "L", (1, 2, 3), mode=-1),
        GICPrimitive("P002", "Lin2", "LINEAR_BEND", "L", (1, 2, 3), mode=-2),
    )
    definition = GICDefinition(
        backend="matrix-smith-gicforge.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=2,
        rank=2,
        candidate_count=2,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=(
            FrozenGIC("GIC001", "Lin1", "LINEAR_BEND", "A", "P001", "L(1,2,3,0,-1)"),
            FrozenGIC("GIC002", "Lin2", "LINEAR_BEND", "A", "P002", "L(1,2,3,0,-2)"),
        ),
    )

    analytic = build_sparse_gic_b_matrix_derivative(
        definition,
        coordinates_angstrom=coordinates,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=2,
    )
    numerical = build_sparse_gic_b_matrix_derivative_numerical(
        definition,
        coordinates_angstrom=coordinates,
        step_angstrom=2.0e-5,
        zero_tolerance_per_angstrom2=1.0e-13,
        parallel_workers=2,
    )

    np.testing.assert_allclose(analytic.to_dense(), numerical.to_dense(), atol=7.0e-10)
    assert analytic.numerical_fallback_primitives == ()


def test_linear_bend_rows_match_matrix_chem_oracle_for_both_modes():
    coordinates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.001, 0.002]],
        dtype=float,
    )
    primitives = tuple(
        GICPrimitive(f"P{index:03d}", f"Lin{index}", "LINEAR_BEND", "L", (1, 2, 3), mode=mode)
        for index, mode in enumerate((-1, -2), start=1)
    )
    definition = GICDefinition(
        backend="matrix-smith-gicforge.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=2,
        rank=2,
        candidate_count=2,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                f"GIC{index:03d}",
                f"Lin{index}",
                "LINEAR_BEND",
                "A",
                f"P{index:03d}",
                f"L(1,2,3,0,{mode})",
            )
            for index, mode in enumerate((-1, -2), start=1)
        ),
    )
    smith = build_gic_b_matrix(
        definition,
        coordinates_angstrom=coordinates,
        parallel_workers=1,
    ).rows
    smith = np.asarray(smith, dtype=float)
    oracle = np.vstack(
        [
            grad_primitive(Primitive("linear_bend", (0, 1, 2), mode=mode), coordinates).reshape(-1)
            for mode in (-1, -2)
        ]
    )
    np.testing.assert_allclose(smith, oracle, atol=1.0e-10)


def test_canonical_salc_basis_is_invariant_to_degenerate_source_basis():
    source = [
        np.array([1.0, 1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0, -1.0]),
    ]
    mixed = [
        3.0 * source[0] + 4.0 * source[1],
        -2.0 * source[0] + 5.0 * source[1],
    ]

    canonical = np.vstack(_canonical_basis_for_span(source))
    remixed = np.vstack(_canonical_basis_for_span(mixed))

    assert np.allclose(canonical, remixed, atol=1.0e-12)
    assert all(row[np.flatnonzero(np.abs(row) > 1.0e-12)[0]] > 0.0 for row in canonical)


def test_octahedral_c2_classes_are_invariant_to_orientation():
    angle = 0.37
    rotation = np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ]
    )
    c4_axis = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    c2_edge = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    rotated_c4 = rotation @ c4_axis @ rotation.T
    rotated_axis_c2 = rotated_c4 @ rotated_c4
    rotated_edge_c2 = rotation @ c2_edge @ rotation.T
    c4_squares = (rotated_axis_c2,)

    assert (
        _octahedral_proper_matrix_class("C2", rotated_axis_c2, c4_squares=c4_squares) == "C2_axis"
    )
    assert (
        _octahedral_proper_matrix_class("C2", rotated_edge_c2, c4_squares=c4_squares) == "C2_edge"
    )


def _tetrahedral_methane_coordinates() -> np.ndarray:
    return np.array(
        [
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
        ],
        dtype=float,
    )


def _c1_methyl_probe_coordinates() -> np.ndarray:
    """Return a globally C1 probe with one locally C3v methyl center."""
    return np.array(
        [
            (0.0, 0.0, 0.0),
            (-0.629312, 0.629312, 0.629312),
            (-0.629312, -0.629312, 0.629312),
            (-0.629312, 0.0, -0.889982),
            (1.54, 0.0, 0.0),
            (2.14, 1.05, 0.11),
            (2.31, -0.87, 0.34),
            (2.95, -0.78, 0.95),
        ],
        dtype=float,
    )


def _test_molecule_path(name: str) -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "test_molecules"
        / "molecules"
        / name
    )


def _local_coordination_geometry(coordination: int) -> np.ndarray:
    coords = [(0.0, 0.0, 0.0)]
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for index in range(coordination):
        z_coord = 1.0 - 2.0 * (index + 0.5) / coordination
        radius = np.sqrt(max(0.0, 1.0 - z_coord * z_coord))
        theta = index * golden_angle + 0.17
        coords.append((radius * np.cos(theta), radius * np.sin(theta), z_coord))
    return np.array(coords, dtype=float)


def _symmetry_operation_records(
    symmetry_section: list[str],
) -> tuple[tuple[str, tuple[int, ...], np.ndarray], ...]:
    records = []
    for line in symmetry_section:
        if " LABEL=" not in line or " PERMUTATION=" not in line or " MATRIX=" not in line:
            continue
        label = line.split(" LABEL=", 1)[1].split()[0]
        permutation_text = line.split(" PERMUTATION=", 1)[1].split()[0]
        matrix_text = line.split(" MATRIX=", 1)[1].split()[0]
        permutation = tuple(int(item) for item in permutation_text.split(","))
        matrix_values = [float(item) for item in matrix_text.split(",")]
        records.append((label, permutation, np.asarray(matrix_values, dtype=float).reshape(3, 3)))
    return tuple(records)


def _assert_symmetry_operations_closed(symmetry_section: list[str]) -> None:
    operations = _symmetry_operation_records(symmetry_section)
    keys = {
        (
            permutation,
            tuple(round(float(value), 8) for value in matrix.reshape(-1)),
        )
        for _label, permutation, matrix in operations
    }
    for _left_label, left_permutation, left_matrix in operations:
        for _right_label, right_permutation, right_matrix in operations:
            product_permutation = tuple(right_permutation[atom - 1] for atom in left_permutation)
            product_matrix = left_matrix @ right_matrix
            key = (
                product_permutation,
                tuple(round(float(value), 8) for value in product_matrix.reshape(-1)),
            )
            assert key in keys


def _test_dihedral_value(coords: np.ndarray, atoms: tuple[int, int, int, int]) -> float:
    i, j, k, ell = (atom - 1 for atom in atoms)
    p0, p1, p2, p3 = coords[i], coords[j], coords[k], coords[ell]
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    # Match the canonical ORACLE/matrix-chem dihedral phase convention.
    return float(np.arctan2(-np.dot(np.cross(b1, v), w), -np.dot(v, w)))


def _manual_rpck_value(primitive: GICPrimitive, coords: np.ndarray) -> float:
    total = 0.0
    for ref in primitive.refs:
        coefficient_text, atoms_text = ref.split(":", 1)
        atoms = tuple(int(atom) for atom in atoms_text.split("-"))
        assert len(atoms) == 4
        total += float(coefficient_text) * _test_dihedral_value(coords, atoms)
    return float(total)


def _rpck_test_primitive(
    identifier: str,
    name: str,
    ring: tuple[int, ...],
    component_index: int,
) -> GICPrimitive:
    terms = _ring_pucker_component_terms(ring)[component_index]
    return GICPrimitive(
        identifier,
        name,
        "RING_PUCKER_COMPONENT",
        "RPCK",
        ring,
        refs=tuple(_encode_ring_pucker_term(coefficient, atoms) for coefficient, atoms in terms),
    )


def _tetrahedral_operations() -> tuple[GICPointGroupOperation, ...]:
    from itertools import permutations, product

    vertices = _tetrahedral_methane_coordinates()[1:]
    operations: list[GICPointGroupOperation] = []
    counters: Counter[str] = Counter()
    for permutation in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            if signs[0] * signs[1] * signs[2] != 1.0:
                continue
            matrix = np.zeros((3, 3), dtype=float)
            for row, column in enumerate(permutation):
                matrix[row, column] = signs[row]
            operation_class = _tetrahedral_operation_class(matrix)
            counters[operation_class] += 1
            label = (
                "E" if operation_class == "E" else f"{operation_class}_{counters[operation_class]}"
            )
            operations.append(
                GICPointGroupOperation(
                    label,
                    tuple(tuple(float(value) for value in row) for row in matrix),
                    _tetrahedral_permutation(matrix, vertices),
                )
            )
    return tuple(sorted(operations, key=lambda operation: operation.label != "E"))


def _octahedral_operation_matrices() -> tuple[tuple[tuple[float, ...], ...], ...]:
    from itertools import permutations, product

    matrices: list[tuple[tuple[float, ...], ...]] = []
    for permutation in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            matrix = np.zeros((3, 3), dtype=float)
            for row, column in enumerate(permutation):
                matrix[row, column] = signs[row]
            matrices.append(tuple(tuple(float(value) for value in row) for row in matrix))
    return tuple(matrices)


def _dnd_operations(n: int) -> tuple[GICPointGroupOperation, ...]:
    sd = np.array(((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    operations = [
        GICPointGroupOperation(
            "E",
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (),
        )
    ]
    for power in range(1, n):
        matrix = _rotation_matrix((0.0, 0.0, 1.0), 2.0 * np.pi * power / n)
        operations.append(_operation_without_permutation(f"C{n}z^{power}", matrix))
    for k in range(n):
        matrix = _rotation_matrix((np.cos(np.pi * k / n), np.sin(np.pi * k / n), 0.0), np.pi)
        operations.append(_operation_without_permutation(f"C2_xy_{n}_{k}", matrix))
    for power in range(n):
        matrix = sd @ _rotation_matrix((0.0, 0.0, 1.0), 2.0 * np.pi * power / n)
        operations.append(
            _operation_without_permutation(
                f"Dnd_C2_xy_{2 * n}_{(2 * power + 1) % (2 * n)}",
                matrix,
            )
        )
    for k in range(n):
        c2 = _rotation_matrix((np.cos(np.pi * k / n), np.sin(np.pi * k / n), 0.0), np.pi)
        operations.append(
            _operation_without_permutation(
                f"Dnd_C{2 * n}z^{(2 * k + 1) % (2 * n)}",
                sd @ c2,
            )
        )
    return tuple(operations)


def _operation_without_permutation(label: str, matrix: np.ndarray) -> GICPointGroupOperation:
    return GICPointGroupOperation(
        label,
        tuple(tuple(float(value) for value in row) for row in matrix),
        (),
    )


def _rotation_matrix(axis: tuple[float, float, float], theta: float) -> np.ndarray:
    axis_array = np.array(axis, dtype=float)
    axis_array /= np.linalg.norm(axis_array)
    x, y, z = axis_array
    c = np.cos(theta)
    s = np.sin(theta)
    one_c = 1.0 - c
    return np.array(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ],
        dtype=float,
    )


def _d2d_stretch_operations() -> tuple[GICPointGroupOperation, ...]:
    ligand_coords = _tetrahedral_methane_coordinates()[1:]
    operations = []
    for operation in _dnd_operations(2):
        matrix = np.asarray(operation.rotation, dtype=float)
        transformed = ligand_coords @ matrix.T
        permutation = [1]
        for position in transformed:
            matches = np.where(np.all(np.isclose(ligand_coords, position, atol=1.0e-8), axis=1))[0]
            assert len(matches) == 1
            permutation.append(int(matches[0]) + 2)
        operations.append(
            GICPointGroupOperation(operation.label, operation.rotation, tuple(permutation))
        )
    return tuple(operations)


def _icosahedral_vertices() -> np.ndarray:
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    vertices = []
    for y in (-1.0, 1.0):
        for z in (-phi, phi):
            vertices.append((0.0, y, z))
    for x in (-1.0, 1.0):
        for y in (-phi, phi):
            vertices.append((x, y, 0.0))
    for x in (-phi, phi):
        for z in (-1.0, 1.0):
            vertices.append((x, 0.0, z))
    return np.array(vertices, dtype=float)


def _tetrahedral_operation_class(matrix: np.ndarray) -> str:
    if np.allclose(matrix, np.eye(3)):
        return "E"
    det = float(np.linalg.det(matrix))
    trace = float(np.trace(matrix))
    if det > 0.0 and abs(trace) <= 1.0e-8:
        return "C3"
    if det > 0.0 and abs(trace + 1.0) <= 1.0e-8:
        return "C2"
    if det < 0.0 and abs(trace + 1.0) <= 1.0e-8:
        return "S4"
    if det < 0.0 and abs(trace - 1.0) <= 1.0e-8:
        return "sigma_d"
    raise AssertionError(f"unexpected Td operation:\n{matrix}")


def _tetrahedral_permutation(matrix: np.ndarray, vertices: np.ndarray) -> tuple[int, ...]:
    transformed = vertices @ matrix.T
    permutation = [1]
    for position in transformed:
        matches = np.where(np.all(np.isclose(vertices, position, atol=1.0e-8), axis=1))[0]
        assert len(matches) == 1
        permutation.append(int(matches[0]) + 2)
    return tuple(permutation)


def _assert_character_rows_orthonormal(
    irreps: dict[str, tuple[float, ...]],
    *,
    group_order: int,
) -> None:
    names = tuple(irreps)
    for left in names:
        for right in names:
            overlap = sum(float(a) * float(b) for a, b in zip(irreps[left], irreps[right])) / float(
                group_order
            )
            assert overlap == pytest.approx(1.0 if left == right else 0.0, abs=1.0e-8)


def _assert_smith_character_rows(
    point_group: str,
    labels: tuple[str, ...],
    expected: tuple[tuple[str, tuple[float, ...]], ...],
) -> None:
    rows = irrep_characters_for_operations(labels, point_group)
    assert tuple(name for name, _chars in rows) == tuple(name for name, _chars in expected)
    for (name, chars), (expected_name, expected_chars) in zip(rows, expected):
        assert name == expected_name
        assert chars == pytest.approx(expected_chars, abs=1.0e-8)


def test_coordinate_generator_registry_is_deterministic_and_stage_separated():
    registry = default_coordinate_generator_registry()
    by_family = coordinate_generator_by_family()

    assert validate_coordinate_generator_registry() == ()
    assert all(entry.stage == STAGE_COORDINATE_GENERATION for entry in registry)
    assert len({entry.name for entry in registry}) == len(registry)
    assert len({entry.coordinate_family for entry in registry}) == len(registry)
    assert {
        "STRETCH",
        "LOCAL_XH_STRETCH",
        "BEND",
        "LOCAL_ANGLE_SALC",
        "TORSION",
        "RING_PUCKER_COMPONENT",
        "BUTTERFLY",
        "SPECIAL_COORDINATE",
    } <= set(by_family)
    assert by_family["LOCAL_XH_STRETCH"].implemented_by == (
        "matrix_smith.generators.generate_stretch_coordinates"
    )
    assert "5-9" in by_family["LOCAL_ANGLE_SALC"].notes
    assert "ligand-equivalence" in by_family["LOCAL_ANGLE_SALC"].notes
    assert by_family["METAL_COORDINATION"].status == "LEGACY_PORTED"
    assert "no coordination ceiling" in by_family["METAL_COORDINATION"].notes
    assert "interaction_center" in by_family["METAL_COORDINATION"].implemented_by


def test_gic_closure_families_have_explicit_reduction_and_symmetry_policy():
    ordinary_protected_by_family = {
        "LOCAL_XH_STRETCH": "LOCAL_XH_STRETCH",
        "CYCLIC_BEND": "CYCLIC_BEND",
        "SPIRO_BEND": "SPIRO_BEND",
        "LINEAR_BEND": "LINEAR_BEND",
        "RING_PUCKER_COMPONENT": "RING_PUCKER_COMPONENT",
        "BUTTERFLY": "BUTTERFLY",
        "OUT_OF_PLANE": "OUT_OF_PLANE",
        "IMPROPER_DIHEDRAL": "OUT_OF_PLANE",
    }
    special_by_family = {
        "FRAG_DISTANCE": "SPECIAL_FRAGMENT_DISTANCE",
        "FRAG_CENTER_ATOM_DISTANCE": "SPECIAL_FRAGMENT_CENTER_ATOM",
        "FRAG_TRANSLATION": "SPECIAL_FRAGMENT_TRANSLATION",
        "FRAG_ORIENTATION": "SPECIAL_FRAGMENT_ORIENTATION",
        "CENTER_ATOM_DISTANCE": "SPECIAL_CENTER_ATOM",
        "HBOND_DISTANCE": "SPECIAL_HBOND_DISTANCE",
    }

    for family, block in ordinary_protected_by_family.items():
        assert primitive_reduction_class(family) == ORDINARY_REDUCTION_CLASS
        assert primitive_symmetry_block(family) == block

    for family, block in special_by_family.items():
        assert primitive_reduction_class(family) == SPECIAL_REDUCTION_CLASS
        assert primitive_symmetry_block(family) == block

    assert special_by_family.keys() <= SPECIAL_PRIMITIVE_FAMILIES


def test_local_ligand_equivalence_uses_atom_type_and_radial_shell():
    coords = np.array(
        [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.2),
            (0.0, 0.0, -1.2),
        ],
        dtype=float,
    )
    classes = _local_ligand_equivalence_classes(
        0,
        [1, 2, 3, 4, 5, 6],
        effective_atomic_numbers=(26.0, 6.0, 6.0, 6.0, 6.0, 8.0, 8.0),
        coords=coords,
    )

    assert classes == ((1, 2, 3, 4), (5, 6))


def test_bond_length_equivalence_uses_endpoint_classes_and_length():
    coords = np.array(
        [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.2, 0.0),
            (0.0, -1.2, 0.0),
        ],
        dtype=float,
    )
    bond_coordinates = [
        _primitive_coordinate("Stre", index, Primitive("bond", atoms))
        for index, atoms in enumerate(((0, 1), (0, 2), (0, 3), (0, 4)), start=1)
    ]
    groups = _bond_primitives_by_equivalence(
        bond_coordinates,
        effective_atomic_numbers=(6.0, 1.0, 1.0, 1.0, 1.0),
        coords=coords,
    )

    assert tuple(len(group) for group in groups) == (2, 2)


def test_bond_length_salc_generation_keeps_equivalent_stretches_together():
    coords = _tetrahedral_methane_coordinates()
    bond_coordinates = [
        _primitive_coordinate("Stre", index, Primitive("bond", atoms))
        for index, atoms in enumerate(((0, 1), (0, 2), (0, 3), (0, 4)), start=1)
    ]
    coordinates = _bond_length_coordinates(
        bond_coordinates,
        effective_atomic_numbers=(6.0, 1.0, 1.0, 1.0, 1.0),
        coords=coords,
    )

    assert len(coordinates) == 4
    assert all(coordinate.block == "Stre" for coordinate in coordinates)
    assert all(coordinate.dominant_kind == "bond" for coordinate in coordinates)
    assert len({coordinate.name for coordinate in coordinates}) == len(coordinates)
    assert any(len(coordinate.terms) > 1 for coordinate in coordinates)


def test_canonical_local_salc_basis_places_a1_first_and_is_orthonormal():
    coefficients = _canonical_local_salc_coefficients(4)

    assert np.allclose(coefficients[0], np.full(4, 0.5))
    assert np.allclose(coefficients @ coefficients.T, np.eye(4), atol=1.0e-14)
    assert all(abs(float(np.sum(row))) < 1.0e-14 for row in coefficients[1:])


def test_ring_local_pseudogroup_is_color_preserving_and_orientation_independent():
    angles = np.arange(6, dtype=float) * (2.0 * np.pi / 6.0)
    coords = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(6)))

    group, confidence, operations = _ring_local_pseudogroup(
        tuple(range(6)),
        effective_atomic_numbers=(6.0,) * 6,
        coords=coords,
    )
    rotated = coords @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float).T
    rotated_result = _ring_local_pseudogroup(
        tuple(range(6)),
        effective_atomic_numbers=(6.0,) * 6,
        coords=rotated,
    )

    assert (group, confidence, operations) == ("D6", "HIGH", 12)
    assert rotated_result == (group, confidence, operations)


def test_high_coord_angle_primitives_do_not_mix_ligand_equivalence_classes():
    coords = np.array(
        [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.2),
            (0.0, 0.0, -1.2),
        ],
        dtype=float,
    )
    grouped = _high_coord_angle_primitives_by_ligand_equivalence(
        0,
        [1, 2, 3, 4, 5, 6],
        effective_atomic_numbers=(26.0, 6.0, 6.0, 6.0, 6.0, 8.0, 8.0),
        coords=coords,
        linear_threshold=np.deg2rad(181.0),
    )

    assert tuple(len(group) for group in grouped) == (6, 8, 1)


def test_coordination_template_catalog_is_complete_from_cn4_through_cn14():
    expected = {
        4: ("TETRAHEDRAL", "SQUARE_PLANAR"),
        5: ("TRIGONAL_BIPYRAMIDAL", "SQUARE_PYRAMIDAL"),
        6: ("OCTAHEDRAL", "TRIGONAL_PRISMATIC"),
        7: ("PENTAGONAL_BIPYRAMIDAL", "CAPPED_OCTAHEDRAL"),
        8: ("SQUARE_ANTIPRISMATIC", "DODECAHEDRAL_LIKE"),
        9: ("TRICAPPED_TRIGONAL_PRISMATIC", "CAPPED_SQUARE_ANTIPRISMATIC"),
        10: ("BICAPPED_SQUARE_ANTIPRISMATIC", "BICAPPED_DODECAHEDRAL"),
        11: ("CAPPED_ICOSAHEDRAL", "OCTADECAHEDRAL"),
        12: (
            "ICOSAHEDRAL",
            "CUBOCTAHEDRAL",
            "HEXAGONAL_BIPYRAMIDAL",
            "ANTICUBOCTAHEDRAL",
        ),
        13: ("CAPPED_CUBOCTAHEDRAL",),
        14: ("BICAPPED_HEXAGONAL_ANTIPRISMATIC",),
    }

    assert {
        coordination: tuple(template.name for template in templates)
        for coordination, templates in _LOCAL_COORDINATION_TEMPLATES.items()
    } == expected


@pytest.mark.parametrize("coordination", range(4, 15))
def test_high_coordination_templates_are_recognized_for_ideal_polyhedra(coordination):
    for template in _LOCAL_COORDINATION_TEMPLATES[coordination]:
        coords = np.array([(0.0, 0.0, 0.0), *template.directions], dtype=float)
        recognized, score = _recognize_local_coordination_template(
            0,
            list(range(1, coordination + 1)),
            coords=coords,
        )

        assert recognized == template
        assert score < 1.0e-12


@pytest.mark.parametrize(
    ("coordination", "template"),
    tuple(
        (coordination, template)
        for coordination, templates in _LOCAL_COORDINATION_TEMPLATES.items()
        for template in templates
    ),
    ids=lambda value: value.name if hasattr(value, "name") else f"CN{value}",
)
def test_template_catalog_closes_every_polyhedral_angular_space(
    coordination,
    template,
):
    directions = np.asarray(template.directions, dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    coords = np.vstack((np.zeros((1, 3), dtype=float), 1.8 * directions))
    neighbors = list(range(1, coordination + 1))
    match = _local_coordination_match(0, neighbors, coords=coords)
    coordinates = _template_angle_salc_coordinates(
        0,
        neighbors,
        template=template,
        match=match,
        coords=coords,
        start=1,
    )
    primitives = tuple(
        primitive for coordinate in coordinates for _coefficient, primitive in coordinate.terms
    )

    assert len(coordinates) == 2 * coordination - 3
    assert _coordinate_b_rank(tuple(coordinates), coords) == 2 * coordination - 3
    assert all("CANONICAL_CATALOG=YES" in coordinate.diagnostic for coordinate in coordinates)
    assert not any(primitive.kind == "linear_bend" for primitive in primitives)


def test_octahedral_catalog_is_used_for_a_cyclic_chelate_center():
    template = next(item for item in _LOCAL_COORDINATION_TEMPLATES[6] if item.name == "OCTAHEDRAL")
    directions = np.asarray(template.directions, dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    coords = np.vstack((np.zeros((1, 3), dtype=float), 2.0 * directions))
    # The ligand--ligand edges deliberately put the metal into graph cycles,
    # as happens for a chelated porphyrin.  Coordination geometry, not cycle
    # membership, decides whether the fixed polyhedral catalog applies.
    topology_bonds = (
        *((0, ligand) for ligand in range(1, 7)),
        (1, 3),
        (2, 3),
    )

    model = build_gicforge_python_model(
        ("Mg", "N", "N", "N", "N", "N", "N"),
        coords,
        topology_bonds=topology_bonds,
    )
    center_angles = tuple(
        coordinate
        for coordinate in model.primitive_candidates
        if "DOMAIN=CENTER:1" in coordinate.diagnostic
        and "TEMPLATE=OCTAHEDRAL" in coordinate.diagnostic
    )

    assert len(center_angles) == 9
    assert all(coordinate.block == "HCAn" for coordinate in center_angles)
    assert _coordinate_b_rank(center_angles, coords) == 9
    assert model.diagnostics["condition_accepted"] is True
    assert (
        model.diagnostics["normalized_b_condition_number"]
        <= model.diagnostics["max_normalized_b_condition_number"]
    )
    assert not any(
        primitive.kind == "linear_bend" and primitive.atoms[1] == 0
        for coordinate in model.primitive_candidates
        for _coefficient, primitive in coordinate.terms
    )
    displaced = coords + np.random.default_rng(1206).normal(scale=1.0e-4, size=coords.shape)
    assert _coordinate_b_rank(model.coordinates, displaced) == model.target_rank
    assert np.isfinite(_normalized_coordinate_b_condition(model.coordinates, displaced))


def test_polyhedral_catalog_excludes_collapsed_trans_axis_torsions():
    catalog = GICForgePythonCoordinate(
        name="HCAn0001",
        block="HCAn",
        terms=((1.0, Primitive("angle", (1, 0, 2))),),
        diagnostic="DOMAIN=CENTER:1 CANONICAL_CATALOG=YES",
    )
    collapsed = GICForgePythonCoordinate(
        name="Dihe0001",
        block="Dihe",
        terms=((1.0, Primitive("dihedral", (3, 1, 2, 4))),),
        diagnostic=(
            "SPECIAL_LINEAR_CASE=YES COLLAPSED_CENTER=1 "
            "ENDPOINTS=2-3 SELECTION=GLOBAL_RANK_REVEALING"
        ),
    )
    ordinary = _primitive_coordinate("Stre", 1, Primitive("bond", (0, 1)))

    filtered = _without_polyhedral_axis_coordinates((catalog, collapsed, ordinary))

    assert filtered == (catalog, ordinary)


def test_conditioned_basis_preserves_catalog_and_replaces_near_dependent_complement():
    coords = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=float,
    )
    x_bond = Primitive("bond", (0, 1))
    y_bond = Primitive("bond", (0, 2))
    z_bond = Primitive("bond", (0, 3))
    catalog = GICForgePythonCoordinate(
        name="HCAn0001",
        block="HCAn",
        terms=((1.0, x_bond),),
        diagnostic="DOMAIN=CENTER:1 CANONICAL_CATALOG=YES",
    )
    y_coordinate = GICForgePythonCoordinate(
        name="TestY",
        block="Test",
        terms=((1.0, y_bond),),
    )
    near_dependent = GICForgePythonCoordinate(
        name="TestNear",
        block="Test",
        terms=((1.0, y_bond), (1.0e-4, z_bond)),
    )
    z_coordinate = GICForgePythonCoordinate(
        name="TestZ",
        block="Test",
        terms=((1.0, z_bond),),
    )
    candidates = (catalog, y_coordinate, near_dependent, z_coordinate)
    initial = (catalog, y_coordinate, near_dependent)

    assert _normalized_coordinate_b_condition(initial, coords) > MAX_NORMALIZED_SONIC_CONDITION
    selected = _conditioned_coordinate_basis(
        candidates,
        initial,
        coords,
        target_rank=3,
        preserve_special=False,
    )

    assert catalog in selected
    assert near_dependent not in selected
    assert z_coordinate in selected
    assert _normalized_coordinate_b_condition(selected, coords) < 10.0


def test_incremental_qr_reorthogonalizes_and_rejects_dependent_rows():
    basis = _IncrementalRowBasis(max_rows=3)

    assert basis.try_add(np.asarray((1.0, 0.0, 0.0)))
    assert not basis.try_add(np.asarray((1.0, 1.0e-12, 0.0)))
    assert basis.try_add(np.asarray((1.0, 1.0, 0.0)))
    assert basis.try_add(np.asarray((1.0, 1.0, 1.0)))
    assert len(basis) == 3


@pytest.mark.parametrize(
    ("coordination", "template"),
    tuple(
        (coordination, template)
        for coordination, templates in _LOCAL_COORDINATION_TEMPLATES.items()
        for template in templates
    ),
    ids=lambda value: value.name if hasattr(value, "name") else f"CN{value}",
)
def test_template_slot_assignment_survives_permutation_and_distortion(
    coordination,
    template,
):
    directions = np.asarray(template.directions, dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    permutation = np.random.default_rng(1000 + coordination).permutation(coordination)
    distorted = directions[permutation].copy()
    distorted[0] += np.asarray((0.025, -0.015, 0.010), dtype=float)
    distorted[0] /= np.linalg.norm(distorted[0])
    coords = np.vstack((np.zeros((1, 3), dtype=float), 1.8 * distorted))

    assignment = _template_ligand_assignment(
        0,
        list(range(1, coordination + 1)),
        template=template,
        coords=coords,
    )

    assert assignment is not None
    assert sorted(assignment) == list(range(1, coordination + 1))


def test_square_planar_catalog_uses_center_distance_from_four_ligand_mean_plane():
    template = next(
        item for item in _LOCAL_COORDINATION_TEMPLATES[4] if item.name == "SQUARE_PLANAR"
    )
    coords = np.vstack((np.zeros((1, 3)), np.asarray(template.directions, dtype=float)))
    neighbors = [1, 2, 3, 4]
    match = _local_coordination_match(0, neighbors, coords=coords)
    coordinates = _template_angle_salc_coordinates(
        0,
        neighbors,
        template=template,
        match=match,
        coords=coords,
        start=1,
    )
    symmetric_height = next(
        coordinate for coordinate in coordinates if "LOCAL_IRREP=A2U" in coordinate.diagnostic
    )
    row = _coordinate_b_matrix((symmetric_height,), coords)[0].reshape(-1, 3)

    np.testing.assert_allclose(row[:, :2], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(row[:, 2], (-4.0, 1.0, 1.0, 1.0, 1.0), atol=1.0e-12)


def test_high_coordination_template_grouping_falls_back_when_unrecognized():
    coords = _local_coordination_geometry(6)
    grouped_by_fallback = _high_coord_angle_primitives_by_ligand_equivalence(
        0,
        [1, 2, 3, 4, 5, 6],
        effective_atomic_numbers=(26.0, 6.0, 6.0, 6.0, 6.0, 8.0, 8.0),
        coords=coords,
        linear_threshold=np.deg2rad(179.0),
    )
    grouped_by_hybrid = _high_coord_angle_primitives_by_template_or_equivalence(
        0,
        [1, 2, 3, 4, 5, 6],
        effective_atomic_numbers=(26.0, 6.0, 6.0, 6.0, 6.0, 8.0, 8.0),
        coords=coords,
        linear_threshold=np.deg2rad(179.0),
    )

    assert (
        _recognize_local_coordination_template(
            0,
            [1, 2, 3, 4, 5, 6],
            coords=coords,
        )[0]
        is None
    )
    assert grouped_by_hybrid == grouped_by_fallback


def test_high_coordination_template_grouping_keeps_angle_classes_separate():
    template = _LOCAL_COORDINATION_TEMPLATES[6][0]
    coords = np.array([(0.0, 0.0, 0.0), *template.directions], dtype=float)
    grouped = _high_coord_angle_primitives_by_template_or_equivalence(
        0,
        [1, 2, 3, 4, 5, 6],
        effective_atomic_numbers=tuple([26.0] + [6.0] * 6),
        coords=coords,
        linear_threshold=np.deg2rad(181.0),
    )

    assert tuple(len(group) for group in grouped) == (3, 12)


@pytest.mark.parametrize("coordination", range(5, 10))
def test_high_coord_angle_salc_generation_covers_coordination_five_to_nine(coordination):
    coords = _local_coordination_geometry(coordination)
    bends, linears = _high_coord_angle_coordinates(
        0,
        list(range(1, coordination + 1)),
        effective_atomic_numbers=tuple([26.0] + [6.0] * coordination),
        coords=coords,
        linear_threshold=np.deg2rad(179.0),
        angle_start=1,
        linear_start=1,
    )

    assert linears == []
    assert bends
    assert all(coordinate.block == "HCAn" for coordinate in bends)
    assert all(coordinate.dominant_kind == "angle" for coordinate in bends)
    assert len({coordinate.name for coordinate in bends}) == len(bends)
    assert max(int(coordinate.name.removeprefix("HCAn")) for coordinate in bends) == len(bends)


@pytest.mark.parametrize(
    ("coordination", "template_index", "expected_group"),
    (
        (4, 0, "Td"),
        (4, 1, "D4h"),
        (5, 0, "D3h"),
        (5, 1, "C4v"),
        (6, 0, "Oh"),
        (6, 1, "D3h"),
        (7, 0, "D5h"),
        (7, 1, "C3v"),
        (8, 0, "D4d"),
        (8, 1, "D2d"),
        (9, 0, "D3h"),
        (9, 1, "C4v"),
        (10, 0, "D4d"),
        (10, 1, "D2d"),
        (11, 0, "C5v"),
        (11, 1, "C2v"),
        (12, 0, "Ih"),
        (12, 1, "Oh"),
        (12, 2, "D6h"),
        (12, 3, "D3h"),
        (13, 0, "C3v"),
        (14, 0, "D6d"),
    ),
)
@pytest.mark.parametrize("distorted", (False, True))
def test_local_salc_integrated_high_coordination_templates_close_rank(
    coordination,
    template_index,
    expected_group,
    distorted,
):
    template = _LOCAL_COORDINATION_TEMPLATES[coordination][template_index]
    directions = np.asarray(template.directions, dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    if distorted:
        distortion = 0.002 if coordination == 11 else 0.025
        directions[0] += distortion * np.array((1.0, -0.6, 0.4), dtype=float)
        directions[0] /= np.linalg.norm(directions[0])
    coords = np.vstack((np.zeros((1, 3), dtype=float), 1.6 * directions))
    model = build_gicforge_python_model(
        ("Fe",) + ("H",) * coordination,
        coords,
        local_salc=True,
    )
    angle_diagnostics = "\n".join(
        coordinate.diagnostic
        for coordinate in model.coordinates
        if "KIND=ANGLE" in coordinate.diagnostic
    )

    assert model.target_rank == 3 * coordination - 3
    assert len(model.coordinates) == model.target_rank
    assert f"GROUP={expected_group}" in angle_diagnostics
    assert "DOMAIN=CENTER:1" in angle_diagnostics
    assert "ZEFF_TOL=5.0e-04" in angle_diagnostics
    assert "DIST_TOL=1.0e-03" in angle_diagnostics
    assert "CANONICAL_CATALOG=YES" in angle_diagnostics
    assert "CATALOG_SOURCE=IDEAL_TEMPLATE_GRAM" in angle_diagnostics
    assert model.diagnostics["condition_accepted"] is True
    assert not any(
        primitive.kind == "linear_bend" and primitive.atoms[1] == 0
        for coordinate in model.primitive_candidates
        for _coefficient, primitive in coordinate.terms
    )
    assert not any(
        "SPECIAL_LINEAR_CASE=YES" in coordinate.diagnostic
        and "COLLAPSED_CENTER=1" in coordinate.diagnostic
        for coordinate in model.primitive_candidates
    )


def test_reh9_gaussian_export_keeps_the_complete_cn9_sonic_chart(tmp_path):
    template = next(
        item
        for item in _LOCAL_COORDINATION_TEMPLATES[9]
        if item.name == "TRICAPPED_TRIGONAL_PRISMATIC"
    )
    directions = np.asarray(template.directions, dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    coordinates = np.vstack((np.zeros((1, 3), dtype=float), 1.70 * directions))
    source = tmp_path / "reh9.xyz"
    source.write_text(
        "\n".join(
            (
                "10",
                "[ReH9]2- tricapped trigonal prism",
                "Re 0.0 0.0 0.0",
                *(f"H {x:.12f} {y:.12f} {z:.12f}" for x, y, z in coordinates[1:]),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "reh9.xyzin"
    gaussian = tmp_path / "reh9.gjf"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    write_gicforge_gaussian_input(
        xyzin,
        gaussian,
        route="#p pbe1pbe/def2svp opt=readallgic",
        charge=-2,
        multiplicity=1,
    )
    text = gaussian.read_text(encoding="utf-8")
    emitted = {
        line.split("=", 1)[0].split("(", 1)[0].strip() for line in text.splitlines() if "=" in line
    }
    final_names = {gic.name for gic in definition.gics}

    assert definition.target_rank == definition.rank == 24
    assert len(definition.gics) == 24
    assert len(total_symmetric_gic_names(definition)) == 3
    assert final_names <= emitted
    assert (
        sum(
            line.split("=", 1)[0].split("(", 1)[0].strip() in final_names and "(Frozen)" in line
            for line in text.splitlines()
        )
        == 21
    )


@pytest.mark.parametrize("coordination", (10, 12))
def test_local_salc_generic_fallback_has_no_template_coordination_ceiling(coordination):
    coords = 1.9 * _local_coordination_geometry(coordination)
    coords[0] = 0.0
    model = build_gicforge_python_model(
        ("Fe",) + ("F",) * coordination,
        coords,
        local_salc=True,
    )
    diagnostics = "\n".join(
        coordinate.diagnostic
        for coordinate in model.coordinates
        if "DOMAIN=CENTER:1" in coordinate.diagnostic
    )

    assert model.target_rank == 3 * coordination - 3
    assert len(model.coordinates) == model.target_rank
    assert "TEMPLATE=GENERIC" in diagnostics
    assert "TEMPLATE_STATUS=GENERIC" in diagnostics
    assert "ASSIGNMENT=FROZEN" in diagnostics


def test_high_coordination_template_decision_is_rotation_and_permutation_invariant():
    template = _LOCAL_COORDINATION_TEMPLATES[8][0]
    directions = np.asarray(template.directions, dtype=float)
    rotation = np.asarray(
        ((0.36, -0.48, 0.80), (0.80, 0.60, 0.00), (-0.48, 0.64, 0.60)),
        dtype=float,
    )
    permutation = np.asarray((5, 2, 7, 0, 3, 6, 1, 4), dtype=int)
    original = np.vstack((np.zeros((1, 3)), directions))
    transformed = np.vstack((np.zeros((1, 3)), directions[permutation] @ rotation.T))

    first = _local_coordination_match(0, list(range(1, 9)), coords=original)
    second = _local_coordination_match(0, list(range(1, 9)), coords=transformed)

    assert first.template == template
    assert second.template == template
    assert second.score == pytest.approx(first.score, abs=1.0e-14)
    assert second.margin == pytest.approx(first.margin, abs=1.0e-14)


def test_nearly_tied_high_coordination_templates_use_ambiguous_generic_fallback():
    first, second = _LOCAL_COORDINATION_TEMPLATES[6]
    left = np.asarray(first.directions, dtype=float)
    right = np.asarray(second.directions, dtype=float)
    candidates = []
    for fraction in np.linspace(0.0, 1.0, 201):
        directions = (1.0 - fraction) * left + fraction * right
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        coords = np.vstack((np.zeros((1, 3)), directions))
        match = _local_coordination_match(
            0,
            list(range(1, 7)),
            coords=coords,
            max_rms_cosine_error=1.0,
            min_score_margin=0.0,
        )
        candidates.append((match.margin, coords))
    best_margin, ambiguous_coords = min(candidates, key=lambda item: item[0])
    match = _local_coordination_match(
        0,
        list(range(1, 7)),
        coords=ambiguous_coords,
        max_rms_cosine_error=1.0,
        min_score_margin=best_margin + 1.0e-6,
    )

    assert match.template is None
    assert match.best_template is not None
    assert match.status == "AMBIGUOUS"


def test_local_salc_thresholds_control_ligand_equivalence_and_are_recorded():
    template = np.asarray(_LOCAL_COORDINATION_TEMPLATES[6][0].directions, dtype=float)
    distances = np.asarray((1.90, 1.90, 1.90, 1.90, 1.90, 1.905))
    coords = np.vstack((np.zeros((1, 3)), template * distances[:, None]))
    tight = _local_ligand_equivalence_classes(
        0,
        list(range(1, 7)),
        effective_atomic_numbers=(26.0,) + (9.0,) * 6,
        coords=coords,
        distance_tolerance=1.0e-3,
    )
    loose_settings = LocalSALCSettings(distance_tolerance_angstrom=1.0e-2)
    loose = _local_ligand_equivalence_classes(
        0,
        list(range(1, 7)),
        effective_atomic_numbers=(26.0,) + (9.0,) * 6,
        coords=coords,
        distance_tolerance=loose_settings.distance_tolerance_angstrom,
    )
    model = build_gicforge_python_model(
        ("Fe",) + ("F",) * 6,
        coords,
        local_salc=True,
        local_salc_settings=loose_settings,
    )

    assert tuple(map(len, tight)) == (5, 1)
    assert tuple(map(len, loose)) == (6,)
    assert model.diagnostics["local_salc_thresholds"]["distance_tolerance_angstrom"] == 1.0e-2
    assert any("DIST_TOL=1.0e-02" in item for item in model.diagnostics["local_equivalence"])


def test_local_template_diagnostic_warns_before_threshold_decision_changes():
    directions = np.asarray(_LOCAL_COORDINATION_TEMPLATES[6][0].directions, dtype=float)
    directions[0] += np.asarray((0.0, 0.08, 0.03))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    coords = np.vstack((np.zeros((1, 3)), 1.9 * directions))
    probe = _local_coordination_match(
        0,
        list(range(1, 7)),
        coords=coords,
        max_rms_cosine_error=1.0,
        min_score_margin=0.0,
    )
    threshold = probe.score / 0.95
    settings = LocalSALCSettings(template_rms_threshold=threshold)
    match = _local_coordination_match(
        0,
        list(range(1, 7)),
        coords=coords,
        max_rms_cosine_error=settings.template_rms_threshold,
        min_score_margin=settings.template_min_margin,
    )
    model = build_gicforge_python_model(
        ("S",) + ("F",) * 6,
        coords,
        topology_bonds=tuple((0, ligand) for ligand in range(1, 7)),
        local_salc=True,
        local_salc_settings=settings,
    )

    assert match.status == "FROZEN"
    assert match.sensitivity == "NEAR_RMS"
    assert match.rms_headroom > 0.0
    assert model.diagnostics["threshold_sensitive_local_domains"]
    assert any(
        "THRESHOLD_SENSITIVITY=NEAR_RMS" in item for item in model.diagnostics["local_equivalence"]
    )


def test_local_exocyclic_torsion_selects_stable_complete_orbit():
    bond = 1.54
    ch_projection = 0.77
    radial = float(np.sqrt(1.09**2 - ch_projection**2))
    coordinates = [[0.0, 0.0, 0.0], [bond, 0.0, 0.0]]
    for phase, x_value in ((0.0, -ch_projection), (np.pi / 3.0, bond + ch_projection)):
        for index in range(3):
            azimuth = phase + 2.0 * np.pi * index / 3.0
            coordinates.append([x_value, radial * np.cos(azimuth), radial * np.sin(azimuth)])
    coords = np.asarray(coordinates, dtype=float)
    neighbors = [[1, 2, 3, 4], [0, 5, 6, 7], [0], [0], [0], [1], [1], [1]]
    coordinate = _local_salc_torsion_coordinate(
        0,
        1,
        neighbors=neighbors,
        atomic_numbers=(6, 6, 1, 1, 1, 1, 1, 1),
        effective_atomic_numbers=(6.0, 6.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        atom_ring=[0] * 8,
        ring_counts=[0] * 8,
        coords=coords,
        linear_threshold=np.deg2rad(165.0),
        index=1,
    )

    assert coordinate is not None
    assert len(coordinate.terms) == 9
    assert "SELECTION=FULL_ORBIT" in coordinate.diagnostic
    assert "RANK_TEST=PASSED" in coordinate.diagnostic
    assert "CONTINUITY=LOCAL_ANALYTIC" in coordinate.diagnostic


def test_onedih_selects_exactly_one_deterministic_dihedral_for_xy3_rotor():
    bond = 1.54
    ch_projection = 0.77
    radial = float(np.sqrt(1.09**2 - ch_projection**2))
    coordinates = [[0.0, 0.0, 0.0], [bond, 0.0, 0.0]]
    for phase, x_value in ((0.0, -ch_projection), (np.pi / 3.0, bond + ch_projection)):
        for index in range(3):
            azimuth = phase + 2.0 * np.pi * index / 3.0
            coordinates.append([x_value, radial * np.cos(azimuth), radial * np.sin(azimuth)])
    kwargs = {
        "neighbors": [[1, 2, 3, 4], [0, 5, 6, 7], [0], [0], [0], [1], [1], [1]],
        "atomic_numbers": (6, 6, 1, 1, 1, 1, 1, 1),
        "effective_atomic_numbers": (6.0, 6.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        "atom_ring": [0] * 8,
        "ring_counts": [0] * 8,
        "coords": np.asarray(coordinates, dtype=float),
        "linear_threshold": np.deg2rad(165.0),
        "index": 1,
    }

    first = _onedih_torsion_coordinate(0, 1, **kwargs)
    second = _onedih_torsion_coordinate(0, 1, **kwargs)

    assert first is not None
    assert first == second
    assert len(first.terms) == 1
    assert first.terms[0][0] == pytest.approx(1.0)
    assert "POLICY=DETERMINISTIC_SINGLE_DIHEDRAL" in first.diagnostic


def test_xy3_bending_block_is_orthonormal_a1_plus_two_e_copies():
    coordinates = _wxy3_coordinates(
        0,
        1,
        2,
        3,
        4,
        frozen={1: False, 2: False, 3: False, 4: False},
        start=1,
    )
    primitive_order = (
        (1, 0, 2),
        (1, 0, 3),
        (1, 0, 4),
        (2, 0, 3),
        (2, 0, 4),
        (3, 0, 4),
    )
    rows = np.asarray(
        [
            [
                next(
                    (
                        coefficient
                        for coefficient, primitive in coordinate.terms
                        if primitive.atoms == atoms
                    ),
                    0.0,
                )
                for atoms in primitive_order
            ]
            for coordinate in coordinates
        ],
        dtype=float,
    )

    assert len(coordinates) == 5
    np.testing.assert_allclose(rows @ rows.T, np.eye(5), atol=1.0e-14)
    assert sum("IRREP=A1" in coordinate.diagnostic for coordinate in coordinates) == 1
    assert sum("IRREP=E" in coordinate.diagnostic for coordinate in coordinates) == 4


def test_xy3_bending_block_uses_regular_a1_chart_at_planarity():
    from matrix_smith.runtime.gicforge_python import _coordinate_b_matrix

    radial = 1.09
    xyz = np.asarray(
        [
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.54),
            (radial, 0.0, 0.0),
            (-0.5 * radial, np.sqrt(3.0) * 0.5 * radial, 0.0),
            (-0.5 * radial, -np.sqrt(3.0) * 0.5 * radial, 0.0),
        ],
        dtype=float,
    )
    coordinates = _wxy3_coordinates(
        0,
        1,
        2,
        3,
        4,
        frozen={1: False, 2: False, 3: False, 4: False},
        start=1,
    )

    symmetric = next(
        coordinate for coordinate in coordinates if "IRREP=A1" in coordinate.diagnostic
    )
    rows = _coordinate_b_matrix(tuple(coordinates), xyz)
    singular = np.linalg.svd(rows, compute_uv=False)

    assert "SOURCE=ZXY" in symmetric.diagnostic
    assert "ROLE=UMBRELLA" in symmetric.diagnostic
    assert "CHART=GLOBAL_REGULAR" in symmetric.diagnostic
    assert np.linalg.matrix_rank(rows, tol=1.0e-10) == 5
    assert singular[-1] > 0.1


def test_xy3_bending_block_uses_regular_a1_chart_away_from_singularity():
    scale = 1.09 / np.sqrt(3.0)
    _xyz = scale * np.asarray(
        [
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
        ],
        dtype=float,
    )
    coordinates = _wxy3_coordinates(
        0,
        1,
        2,
        3,
        4,
        frozen={1: False, 2: False, 3: False, 4: False},
        start=1,
    )

    symmetric = next(
        coordinate for coordinate in coordinates if "IRREP=A1" in coordinate.diagnostic
    )

    assert "SOURCE=ZXY" in symmetric.diagnostic
    assert "ROLE=UMBRELLA" in symmetric.diagnostic
    assert "CHART=GLOBAL_REGULAR" in symmetric.diagnostic


def test_xy3_collective_torsion_averages_all_anchors_and_branches():
    bond = 1.54
    ch_projection = 0.77
    radial = float(np.sqrt(1.09**2 - ch_projection**2))
    coordinates = [[0.0, 0.0, 0.0], [bond, 0.0, 0.0]]
    for phase, x_value in ((0.0, -ch_projection), (np.pi / 3.0, bond + ch_projection)):
        for index in range(3):
            azimuth = phase + 2.0 * np.pi * index / 3.0
            coordinates.append([x_value, radial * np.cos(azimuth), radial * np.sin(azimuth)])
    coordinate = _xy3_collective_torsion_coordinate(
        0,
        1,
        neighbors=[[1, 2, 3, 4], [0, 5, 6, 7], [0], [0], [0], [1], [1], [1]],
        atomic_numbers=(6, 6, 1, 1, 1, 1, 1, 1),
        effective_atomic_numbers=(6.0, 6.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        atom_ring=[0] * 8,
        ring_counts=[0] * 8,
        coords=np.asarray(coordinates, dtype=float),
        linear_threshold=np.deg2rad(165.0),
        index=1,
    )

    assert coordinate is not None
    assert len(coordinate.terms) == 9
    np.testing.assert_allclose(
        [coefficient for coefficient, _primitive in coordinate.terms],
        np.full(9, 1.0 / 3.0),
    )
    assert "PERIODICITY=3" in coordinate.diagnostic
    assert "DIFFERENTIAL_BRANCH_MODES=ANGLE_BLOCK" in coordinate.diagnostic


def test_xy2_domain_is_acyclic_and_collective_torsion_is_twofold():
    neighbors = [[1, 3, 4, 5], [0, 2, 6], [1], [0], [0], [0], [1]]
    atoms = (6, 7, 1, 1, 1, 1, 1)
    zeff = (6.0, 7.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    coords = np.asarray(
        [
            (0.0, 0.0, 0.0),
            (1.47, 0.0, 0.0),
            (1.90, 0.82, 0.42),
            (-0.55, 0.88, 0.0),
            (-0.55, -0.44, 0.76),
            (-0.55, -0.44, -0.76),
            (1.90, -0.82, 0.42),
        ],
        dtype=float,
    )
    domain = _xy2_angle_domain(
        1,
        neighbors[1],
        atomic_numbers=atoms,
        effective_atomic_numbers=zeff,
        neighbors=neighbors,
        atom_ring=[0] * 7,
    )
    coordinate = _xy2_collective_torsion_coordinate(
        0,
        1,
        neighbors=neighbors,
        atomic_numbers=atoms,
        effective_atomic_numbers=zeff,
        atom_ring=[0] * 7,
        ring_counts=[0] * 7,
        coords=coords,
        linear_threshold=np.deg2rad(165.0),
        index=1,
    )

    assert domain == (0, (2, 6))
    assert coordinate is not None
    assert len(coordinate.terms) == 6
    assert "PERIODICITY=2" in coordinate.diagnostic
    assert (
        _xy2_angle_domain(
            1,
            neighbors[1],
            atomic_numbers=atoms,
            effective_atomic_numbers=zeff,
            neighbors=neighbors,
            atom_ring=[0, 1, 0, 0, 0, 0, 0],
        )
        is None
    )


def test_xy2_domain_owns_bends_out_of_plane_and_rotor_before_standard_chart():
    atoms = ("C", "N", "H", "H", "H", "H", "H")
    coords = np.asarray(
        [
            (0.0, 0.0, 0.0),
            (1.47, 0.0, 0.0),
            (1.90, 0.82, 0.42),
            (-0.55, 0.88, 0.0),
            (-0.55, -0.44, 0.76),
            (-0.55, -0.44, -0.76),
            (1.90, -0.82, 0.42),
        ],
        dtype=float,
    )
    model = build_gicforge_python_model(
        atoms,
        coords,
        xy2_torsions=True,
        primitive_fallback=False,
    )
    diagnostics = [coordinate.diagnostic for coordinate in model.primitive_candidates]

    angle_positions = [
        index for index, value in enumerate(diagnostics) if "KIND=XY2_ANGLE" in value
    ]
    oop_positions = [
        index for index, value in enumerate(diagnostics) if "KIND=XY2_OUT_OF_PLANE" in value
    ]
    rotor_positions = [
        index for index, value in enumerate(diagnostics) if "XY2 KIND=COLLECTIVE_TORSION" in value
    ]
    ordinary_positions = [
        index
        for index, (coordinate, value) in enumerate(zip(model.primitive_candidates, diagnostics))
        if coordinate.block != "Stre"
        and "KIND=XY2_" not in value
        and "XY2 KIND=" not in value
        and "KIND=XY3_ANGLE" not in value
    ]

    assert len(angle_positions) == 2
    assert len(oop_positions) == 1
    assert len(rotor_positions) == 1
    assert not ordinary_positions or (
        max(angle_positions + oop_positions + rotor_positions) < min(ordinary_positions)
    )
    assert sum(coordinate.block == "OuPl" for coordinate in model.primitive_candidates) == 0
    assert len(model.coordinates) == model.target_rank


def test_special_branch_equivalence_rejects_same_element_different_environment():
    # Roots 1 and 2 are both carbon atoms of degree two, but terminate in O
    # and N, respectively.  A degree-only classifier would create a false XY2
    # domain and a spurious twofold rotor.
    neighbors = [[1, 2, 5], [0, 3], [0, 4], [1], [2], [0]]
    assert not _branches_are_equivalent(
        (1, 2),
        excluded_center=0,
        atomic_numbers=(6, 6, 6, 8, 7, 1),
        effective_atomic_numbers=(6.0, 6.0, 6.0, 8.0, 7.0, 1.0),
        neighbors=neighbors,
        atom_ring=[0] * 6,
    )


def test_xy_domains_do_not_choose_arbitrary_z_in_fully_symmetric_center():
    assert (
        _xy3_angle_domain(
            0,
            [1, 2, 3, 4],
            atomic_numbers=(6, 1, 1, 1, 1),
            effective_atomic_numbers=(6.0, 1.0, 1.0, 1.0, 1.0),
            neighbors=[[1, 2, 3, 4], [0], [0], [0], [0]],
            atom_ring=[0] * 5,
        )
        is None
    )
    assert (
        _xy2_angle_domain(
            0,
            [1, 2, 3],
            atomic_numbers=(7, 1, 1, 1),
            effective_atomic_numbers=(7.0, 1.0, 1.0, 1.0),
            neighbors=[[1, 2, 3], [0], [0], [0]],
            atom_ring=[0] * 4,
        )
        is None
    )


def test_pes_exploration_forces_one_dihedral_exocyclic_coordinates():
    from matrix_smith.runtime.gicforge_python import build_gicforge_python_model

    bond = 1.54
    ch_projection = 0.77
    radial = float(np.sqrt(1.09**2 - ch_projection**2))
    coordinates = [[0.0, 0.0, 0.0], [bond, 0.0, 0.0]]
    for phase, x_value in ((0.0, -ch_projection), (np.pi / 3.0, bond + ch_projection)):
        for index in range(3):
            azimuth = phase + 2.0 * np.pi * index / 3.0
            coordinates.append([x_value, radial * np.cos(azimuth), radial * np.sin(azimuth)])
    atoms = ("C", "C", "H", "H", "H", "H", "H", "H")
    combined = build_gicforge_python_model(
        atoms,
        np.asarray(coordinates),
        local_salc=True,
    )
    exploration = build_gicforge_python_model(
        atoms,
        np.asarray(coordinates),
        local_salc=True,
        separate_exocyclic_torsions=True,
    )
    combined_torsions = tuple(
        coordinate for coordinate in combined.primitive_candidates if coordinate.block == "Tors"
    )
    exploration_torsions = tuple(
        coordinate for coordinate in exploration.primitive_candidates if coordinate.block == "Tors"
    )

    assert combined_torsions and len(combined_torsions[0].terms) > 1
    assert exploration_torsions
    assert all(len(coordinate.terms) == 1 for coordinate in exploration_torsions)
    assert exploration.diagnostics["separate_exocyclic_torsions"] is True


def test_retained_group_never_recombines_scan_torsions(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_oracle import write_exploration_coordinate_atlas_contract
    from matrix_smith import (
        build_pes_exploration_gic_definition_from_xyzin,
        write_gicforge_build_sections,
    )

    bond = 1.54
    ch_projection = 0.77
    radial = float(np.sqrt(1.09**2 - ch_projection**2))
    coordinates = [[0.0, 0.0, 0.0], [bond, 0.0, 0.0]]
    for phase, x_value in ((0.0, -ch_projection), (np.pi / 3.0, bond + ch_projection)):
        for index in range(3):
            azimuth = phase + 2.0 * np.pi * index / 3.0
            coordinates.append([x_value, radial * np.cos(azimuth), radial * np.sin(azimuth)])
    atoms = ("C", "C", "H", "H", "H", "H", "H", "H")
    xyz = tmp_path / "ethane.xyz"
    xyzin = tmp_path / "ethane.xyzin"
    xyz.write_text(
        "\n".join(
            [str(len(atoms)), "staggered ethane"]
            + [
                f"{atom} {row[0]:.12f} {row[1]:.12f} {row[2]:.12f}"
                for atom, row in zip(atoms, coordinates)
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    frozen = write_gicforge_build_sections(xyzin, symmetrize=True, local_salc=True)
    stored = read_gic_definition_from_xyzin(xyzin)
    write_exploration_coordinate_atlas_contract(xyzin)
    exploration = build_pes_exploration_gic_definition_from_xyzin(
        xyzin,
        retained_group=frozen.point_group,
    )
    torsions = tuple(gic for gic in exploration.gics if gic.family == "TORSION")

    assert exploration.symmetrize is True
    assert exploration.point_group == frozen.point_group
    assert torsions
    assert all(len(gic.coefficients) == 1 for gic in torsions)
    assert all(gic.irrep == "UNASSIGNED" for gic in torsions)
    assert exploration.symmetry_diagnostics.status.endswith("EXOCYCLIC_TORSIONS_SEPARATE")
    assert frozen.periodic_coordinate_estimates == stored.periodic_coordinate_estimates
    assert len(frozen.periodic_coordinate_estimates) == len(
        [gic for gic in frozen.gics if gic.family == "TORSION"]
    )
    torsion_seed = frozen.periodic_coordinate_estimates[0]
    assert torsion_seed.periodicity == 3
    assert torsion_seed.barrier_kcal_mol == pytest.approx(3.0)
    assert torsion_seed.central_bonds == ((1, 2),)
    assert torsion_seed.reference_value_radian is not None
    assert torsion_seed.status == "SEED_REQUIRES_HESSIAN_OR_SCAN_VALIDATION"
    gic_section = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")
    periodic_rows = _subsection(gic_section, "PERIODIC_COORDINATE_ESTIMATES")
    assert len(periodic_rows) == 1
    assert "PERIODICITY=3" in periodic_rows[0]
    assert "BARRIER_KCAL_MOL=3" in periodic_rows[0]
    assert "REFERENCE_VALUE_RADIAN=" in periodic_rows[0]


def test_methyl_rotor_identity_limits_periodicity_to_three():
    from matrix_smith.periodic_estimates import _SynthonAtom, _torsion_periodicity

    graph = {
        1: {2, 3, 4, 5},
        2: {1, 6, 7},
        3: {1},
        4: {1},
        5: {1},
        6: {2},
        7: {2},
    }
    synthons = {
        1: _SynthonAtom(6, 6.0, "methyl-carbon"),
        2: _SynthonAtom(7, 7.0, "ring-nitrogen"),
        3: _SynthonAtom(1, 1.0, "methyl-hydrogen"),
        4: _SynthonAtom(1, 1.0, "methyl-hydrogen"),
        5: _SynthonAtom(1, 1.0, "methyl-hydrogen"),
        6: _SynthonAtom(6, 6.0, "locally-equivalent-ring-carbon"),
        7: _SynthonAtom(6, 6.0, "locally-equivalent-ring-carbon"),
    }

    assert _torsion_periodicity((1, 2), graph=graph, synthons=synthons) == 3


@pytest.mark.parametrize(
    ("filename", "settings", "template_name", "local_group"),
    (
        (
            "examples/local_pseudosymmetry/sf6_distorted.xyz",
            LocalSALCSettings(
                zeff_tolerance=1.0e-1,
                distance_tolerance_angstrom=5.0e-2,
            ),
            "OCTAHEDRAL",
            "Oh",
        ),
        (
            "examples/local_pseudosymmetry/zrf8_square_antiprismatic.xyz",
            LocalSALCSettings(),
            "SQUARE_ANTIPRISMATIC",
            "D4d",
        ),
    ),
)
def test_chemical_high_coordination_examples_close_rank_and_report_template(
    tmp_path, filename, settings, template_name, local_group
):
    source = Path(__file__).resolve().parents[1] / filename
    xyzin = tmp_path / f"{Path(filename).stem}.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    geometry = read_enriched_xyz(xyzin)
    model = build_gicforge_python_model(
        geometry.atoms,
        np.asarray(geometry.coordinates_angstrom, dtype=float),
        local_salc=True,
        local_salc_settings=settings,
    )
    diagnostics = "\n".join(model.diagnostics["local_equivalence"])

    assert len(model.coordinates) == model.target_rank
    assert f"TEMPLATE={template_name}" in diagnostics
    assert f"GROUP={local_group}" in diagnostics
    assert "ASSIGNMENT=FROZEN" in diagnostics
    definition = write_gicforge_build_sections(
        xyzin,
        local_salc=True,
        local_salc_settings=settings,
    )
    cartesian_rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    assert np.linalg.matrix_rank(cartesian_rows, tol=1.0e-8) == definition.target_rank


def _stretch_generator_signature(records):
    return tuple((item.family, item.function, item.atoms) for item in records)


def _stretch_candidate_signature(candidates):
    return tuple(
        (item.family, item.function, item.atoms)
        for item in candidates
        if item.function == "R" and item.family in {"STRETCH", "LOCAL_XH_STRETCH"}
    )


def _assert_stretch_generator_matches_primitive_candidates(
    bonds,
    coords,
    atom_symbols,
    *,
    xh_stretch_policy="SYMMETRIZE",
    local_xh_classes=(),
):
    generated = generate_stretch_coordinates(
        tuple(bonds),
        atom_symbols=tuple(atom_symbols),
        xh_stretch_policy=xh_stretch_policy,
        local_xh_classes=tuple(local_xh_classes),
    )
    candidates = _primitive_candidates(
        tuple(bonds),
        coords=np.asarray(coords, dtype=float),
        natoms=len(atom_symbols),
        atom_symbols=tuple(atom_symbols),
        xh_stretch_policy=xh_stretch_policy,
        local_xh_classes=tuple(local_xh_classes),
    )

    assert _stretch_generator_signature(generated) == _stretch_candidate_signature(candidates)


def test_stretch_generator_matches_primitive_candidates_for_small_xh_cases():
    _assert_stretch_generator_matches_primitive_candidates(
        ((1, 2), (1, 3)),
        np.asarray([(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)]),
        ("O", "H", "H"),
        xh_stretch_policy="LOCAL_SELECTED",
        local_xh_classes=("XH2",),
    )
    _assert_stretch_generator_matches_primitive_candidates(
        ((1, 2), (1, 3), (1, 4)),
        np.asarray(
            [
                (0.0, 0.0, 0.0),
                (0.94, 0.0, 0.0),
                (-0.313, 0.885, 0.0),
                (-0.313, -0.442, 0.766),
            ]
        ),
        ("N", "H", "H", "H"),
        xh_stretch_policy="LOCAL_SELECTED",
        local_xh_classes=("XH3",),
    )
    _assert_stretch_generator_matches_primitive_candidates(
        ((1, 2), (1, 3), (1, 4), (1, 5)),
        _tetrahedral_methane_coordinates(),
        ("C", "H", "H", "H", "H"),
        xh_stretch_policy="SYMMETRIZE",
    )


def test_stretch_generator_matches_primitive_candidates_for_ring_fixtures(tmp_path):
    for filename in ("benzene.inp", "pyrrole.inp"):
        source = _test_molecule_path(filename)
        xyzin = tmp_path / f"{filename}.xyzin"
        preprocess_to_enriched_xyz(source, xyzin)
        write_validation_section(xyzin)
        lines = xyzin.read_text(encoding="utf-8").splitlines()
        geometry = read_enriched_xyz(xyzin)
        bonds = _topology_bonds(lines, natoms=geometry.natoms)

        _assert_stretch_generator_matches_primitive_candidates(
            bonds,
            geometry.coordinates_angstrom,
            geometry.atoms,
            xh_stretch_policy="SYMMETRIZE",
        )


def test_gicforge_plan_requires_validation_pass(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0 0 0",
                "",
                "#VALIDATION",
                "SCHEMA oracle.xyz.validation.v1",
                "STATUS FAIL",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(GICForgeContractError, match="status must be PASS"):
        write_gicforge_plan_sections(path)


def test_gicforge_plan_writes_gic_and_sycart_sections(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0 0 0",
                "",
                "#VALIDATION",
                "SCHEMA oracle.xyz.validation.v1",
                "STATUS PASS",
                "",
                "#TOPOLOGY",
                "SCHEMA oracle.xyz.topology.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    write_gicforge_plan_sections(path, symmetrize=True, sycart=True)
    lines = path.read_text(encoding="utf-8").splitlines()

    gic = section_content(lines, "GIC")
    sycart = section_content(lines, "SYCART")
    assert gic[0] == "SCHEMA oracle.xyz.gic.v1"
    assert "STATUS PLANNED" in gic
    assert "SYMMETRIZE TRUE" in gic
    assert "OUT_OF_PLANE_MODE SOOP" in gic
    assert "FRAGMENT_MODE SPECIAL_COORDINATES" in gic
    assert "PENDING GICFORGE_IMPLEMENTATION" in gic
    assert sycart[0] == "SCHEMA oracle.xyz.sycart.v1"


def test_gicforge_plan_keeps_soop_if_legacy_improper_is_requested(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0 0 0",
                "",
                "#VALIDATION",
                "SCHEMA oracle.xyz.validation.v1",
                "STATUS PASS",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    write_gicforge_plan_sections(path, improper_dihedrals=True)
    gic = section_content(path.read_text(encoding="utf-8").splitlines(), "GIC")

    assert "OUT_OF_PLANE_MODE SOOP" in gic


def test_gsnic_standalone_cartesian_import_builds_matrix_state(tmp_path):
    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"

    definition = write_gsnic_build_sections_from_cartesian(
        source,
        xyzin,
        source_kind="auto",
        symmetrize=True,
        sycart=True,
    )
    lines = xyzin.read_text(encoding="utf-8").splitlines()

    assert definition.point_group == "C2v"
    assert definition.rank == definition.target_rank
    assert section_content(lines, "TOPOLOGY")
    assert section_content(lines, "SYNTHONS")
    assert section_content(lines, "SYMMETRY")
    assert section_content(lines, "VALIDATION")
    assert section_content(lines, "GIC")[0] == "SCHEMA oracle.xyz.gic.v1"
    assert section_content(lines, "SYCART")[0] == "SCHEMA oracle.xyz.sycart.v1"


def test_smith_single_input_builds_sonic_contract_and_reduced_group(tmp_path):
    source = tmp_path / "water.smith.xyz"
    xyzin = tmp_path / "water.xyzin"
    source.write_text(
        "\n".join(
            [
                "3",
                "water from SMITH",
                "O 0.000000 0.000000 0.000000",
                "H 0.000000 0.000000 0.960000",
                "H 0.900000 0.000000 -0.240000",
                "",
                "#SMITH",
                "schema = matrix.smith.input.v1",
                "source_kind = gaussian_cartesian_input",
                "symmetrize = true",
                "sycart = true",
                "symmetry_group = C1",
                "g16 = true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    definition = write_smith_build_sections_from_input(source, xyzin)
    lines = xyzin.read_text(encoding="utf-8").splitlines()

    assert definition.point_group == "C1"
    assert definition.rank == definition.target_rank
    assert section_content(lines, "SYMMETRY")
    assert "POINT_GROUP C1" in section_content(lines, "GIC")
    assert section_content(lines, "SYCART")


def test_smith_standalone_g16_directive_preserves_soop_default(tmp_path):
    source = tmp_path / "ammonia.smith.xyz"
    xyzin = tmp_path / "ammonia.xyzin"
    native_gjf = tmp_path / "ammonia_native.gjf"
    g16_gjf = tmp_path / "ammonia_g16.gjf"
    source.write_text(
        "\n".join(
            [
                "4",
                "ammonia from SMITH",
                "N 0.00000000 0.00000000 0.00000000",
                "H 0.94000000 0.00000000 0.00000000",
                "H -0.31300000 0.88500000 0.00000000",
                "H -0.31300000 -0.44200000 0.76600000",
                "",
                "#SMITH",
                "schema = matrix.smith.input.v1",
                "g16 = true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    write_smith_build_sections_from_input(source, xyzin)
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")

    assert "OUT_OF_PLANE_MODE SOOP" in gic
    assert any("FUNCTION=SOOP" in line for line in gic)
    write_gicforge_gaussian_input(xyzin, native_gjf, g16_compatibility=False)
    write_gicforge_gaussian_input(xyzin, g16_gjf, g16_compatibility=True)
    native_text = native_gjf.read_text(encoding="utf-8")
    g16_text = g16_gjf.read_text(encoding="utf-8")
    assert "U(" not in native_text
    assert "U(" not in g16_text
    assert "X(" in native_text and "X(" in g16_text


def test_g16_active_collective_torsion_uses_exactly_one_periodic_proxy():
    lines = _gaussian_g16_compatible_active_dihedral_lines(
        [
            "Tors0001 = 0.57735026919*(D(1,2,3,4))"
            "+0.57735026919*(D(1,2,3,5))"
            "+0.57735026919*(D(1,2,3,6))",
            "Tors0002(Frozen) = 0.707106781187*(D(7,8,9,10))-0.707106781187*(D(7,8,9,11))",
        ]
    )

    active = [line for line in lines if line.startswith("Tors0001")]
    frozen = [line for line in lines if "(Frozen)" in line]
    assert active == ["Tors0001 = D(1,2,3,4)"]
    assert frozen == ["Tors0002(Frozen) = 0.707106781187*(V0001)-0.707106781187*(V0002)"]
    assert sum("D(" in line for line in lines) == 3


def test_smith_standalone_defaults_to_soop(tmp_path):
    source = tmp_path / "ammonia.smith.xyz"
    xyzin = tmp_path / "ammonia.xyzin"
    gaussian_input = tmp_path / "ammonia.gjf"
    source.write_text(
        "\n".join(
            [
                "4",
                "ammonia from SMITH",
                "N 0.00000000 0.00000000 0.00000000",
                "H 0.94000000 0.00000000 0.00000000",
                "H -0.31300000 0.88500000 0.00000000",
                "H -0.31300000 -0.44200000 0.76600000",
                "",
                "#SMITH",
                "schema = matrix.smith.input.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    write_smith_build_sections_from_input(source, xyzin)
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")

    assert "OUT_OF_PLANE_MODE SOOP" in gic
    assert any("FUNCTION=SOOP" in line for line in gic)
    write_gicforge_gaussian_input(xyzin, gaussian_input)
    gaussian_text = gaussian_input.read_text(encoding="utf-8")
    assert "U(" not in gaussian_text
    assert "X(" in gaussian_text


def test_gicforge_reduced_symmetry_group_for_paths(tmp_path):
    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True, symmetry_group="C1")
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")

    assert definition.point_group == "C1"
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.symmetry_group == "C1"
    assert definition.symmetry_diagnostics.total_symmetric_irrep == "A"
    assert all(gic.irrep == "A" for gic in definition.gics)
    assert "SYMMETRY_GROUP C1" in gic


def test_gicforge_plan_accepts_pseudo_bond_fragment_mode(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0 0 0",
                "",
                "#VALIDATION",
                "SCHEMA oracle.xyz.validation.v1",
                "STATUS PASS",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    write_gicforge_plan_sections(path, fragment_mode="h-bonds")
    gic = section_content(path.read_text(encoding="utf-8").splitlines(), "GIC")
    assert "FRAGMENT_MODE PSEUDO_BONDS" in gic


def test_preprocess_validate_then_gicforge_plan_pipeline(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.0 0.0 0.0",
                "H 0.0 0.0 1.0",
                "H 0.0 1.0 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "water.xyzin"

    preprocess_to_enriched_xyz(source, target)
    validation = write_validation_section(target)
    write_gicforge_plan_sections(target, symmetrize=True)
    lines = target.read_text(encoding="utf-8").splitlines()

    assert validation.status == "PASS"
    assert "STATUS PASS" in section_content(lines, "VALIDATION")
    assert "SYMMETRIZE TRUE" in section_content(lines, "GIC")


def test_gicforge_rejects_gaussian_input_from_unbuilt_gic_plan(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.0 0.0 0.0",
                "H 0.0 0.0 1.0",
                "H 0.0 1.0 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    gjf = tmp_path / "water.gjf"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_plan_sections(xyzin, symmetrize=True)
    with pytest.raises(GaussianWriteError, match="STATUS BUILT"):
        write_gicforge_gaussian_input(
            xyzin,
            gjf,
            route="#p b3lyp/sto-3g opt",
            title="water from ORACLE",
        )
    assert not gjf.exists()


def test_gaussian_route_normalization_enforces_pickett_output():
    assert ensure_gaussian_output_pickett("#p hf/sto-3g") == "#p hf/sto-3g output=pickett"
    assert (
        ensure_gaussian_output_pickett("#p hf/sto-3g output=wfn") == "#p hf/sto-3g output=pickett"
    )


def test_fragment_delta_gaussian_inputs_enforce_pickett_output(tmp_path):
    from matrix_trinity.fragment_delta_correction import (
        prepare_low_level_gaussian_inputs,
    )

    xyz = tmp_path / "fragment.xyz"
    xyz.write_text("1\nfragment\nN 0.0 0.0 0.0\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "query_fragment_id": "frag1",
                        "suggested_low_level_input_xyz": str(xyz),
                    }
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = prepare_low_level_gaussian_inputs(
        manifest,
        route="#p hf/cc-pVTZ output=wfn",
        nproc=1,
    )

    assert result["generated_inputs"] == 1
    gjf = Path(result["inputs"][0])
    assert "#p hf/cc-pVTZ output=pickett" in gjf.read_text(encoding="utf-8")


def test_gicforge_build_writes_frozen_gics_and_sycart(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.0 0.0 0.0",
                "H 0.0 0.0 1.0",
                "H 0.0 1.0 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True, sycart=True)
    reused = freeze_sonic_definition_from_xyzin(
        xyzin,
        symmetrize=False,
    )
    lines = xyzin.read_text(encoding="utf-8").splitlines()
    gic = section_content(lines, "GIC")
    sycart = section_content(lines, "SYCART")

    assert definition.target_rank == 3
    assert definition.rank == 3
    assert sonic_definition_identity_sha256(reused) == sonic_definition_identity_sha256(definition)
    assert gic[0] == "SCHEMA oracle.xyz.gic.v1"
    assert "STATUS BUILT" in gic
    assert f"BACKEND {definition.backend}" in gic
    assert definition.backend == "matrix-smith-soop-mixed.v1"
    assert "POINT_GROUP C2v" in gic
    assert "SYMMETRY_MODE POINT_GROUP_PROJECTOR" in gic
    assert "SYMMETRY_GROUP C2v" in gic
    assert "TOTAL_SYMMETRIC_IRREP A1" in gic
    assert "TOTAL_SYMMETRIC_GIC_COUNT 2" in gic
    assert "TOTAL_SYMMETRIC_GICS A1Str001,A1Bend001" in gic
    assert "GIC_COUNT 3" in gic
    assert any(line.startswith("FROZEN_SONIC_IDENTITY_SHA256 ") for line in gic)
    assert not any("PENDING" in line for line in gic)
    assert "[SYMMETRY_DIAGNOSTICS]" in gic
    assert "METHOD POINT_GROUP_PROJECTOR" in gic
    assert "STATUS APPLIED" in gic
    assert any(
        line.startswith(
            "GROUP 1 BLOCK=STRETCH FAMILY=STRETCH "
            "SIGNATURE=OPS=E,sigma_yz,sigma_xy,C2y^1 "
            "SOURCES=Stre0001,Stre0002 OUTPUTS=A1Str001,B2Str001"
        )
        for line in gic
    )
    coefficient_line = next(line for line in gic if line.startswith(
        "GIC001 NAME=A1Str001 FAMILY=STRETCH IRREP=A1 COEFFS="))
    coefficients = dict(item.split(':') for item in
                        coefficient_line.split('COEFFS=', 1)[1].split()[0].split(','))
    assert tuple(coefficients) == ('P001', 'P002')
    np.testing.assert_array_max_ulp([float(v) for v in coefficients.values()],
                                  [1. / np.sqrt(2.)] * 2, maxulp=4)
    assert "A1Str001 = 0.707106781187*(R(1,2))+0.707106781187*(R(1,3))" in gic
    assert "B2Str001 = 0.707106781187*(R(1,2))-0.707106781187*(R(1,3))" in gic
    assert "A1Bend001 = A(2,1,3)" in gic
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.status in {
        "APPLIED",
        "APPLIED_PARTITION_QUOTA_RANK_REVEALING",
    }
    assert definition.symmetry_diagnostics.symmetry_group == "C2v"
    assert definition.symmetry_diagnostics.total_symmetric_irrep == "A1"
    assert definition.symmetry_diagnostics.total_symmetric_gics == (
        "A1Str001",
        "A1Bend001",
    )
    assert total_symmetric_gic_names(definition) == (
        "A1Str001",
        "A1Bend001",
    )
    assert definition.gics[0].name == "A1Str001"
    assert definition.gics[0].coefficients[0][1] == pytest.approx(1.0 / np.sqrt(2.0))
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    assert matrix.coordinate_names[:2] == ("A1Str001", "B2Str001")
    stretch_rows = np.asarray(matrix.rows[:2], dtype=float).reshape(2, 3, 3)
    assert np.linalg.norm(stretch_rows, axis=(1, 2)) == pytest.approx((np.sqrt(2.0),) * 2)
    assert np.vdot(stretch_rows[0], stretch_rows[1]) == pytest.approx(0.0, abs=1.0e-12)
    assert np.sum(stretch_rows, axis=1) == pytest.approx(np.zeros((2, 3)), abs=1.0e-12)
    report_lines = gic_report_from_xyzin(xyzin)
    assert "Method: POINT_GROUP_PROJECTOR" in report_lines
    assert "Total irrep: A1" in report_lines
    assert "Closure Summary" in report_lines
    assert "Closed: YES" in report_lines
    assert "Rank complete: YES (3/3)" in report_lines
    assert "SALC coefficient vectors: 2" in report_lines
    norm_error = float(next(line.split(':', 1)[1] for line in report_lines
                            if line.startswith("Max SALC norm error:")))
    assert norm_error <= 4 * np.finfo(float).eps
    assert "Target rank rationale: 3N-6 non-linear vibrational rank for N=3" in report_lines
    assert "Mode: NONE" in report_lines
    assert "Policy: no built fragments were consumed by this GIC definition." in report_lines
    assert (
        "STRETCH OPS=E,sigma_yz,sigma_xy,C2y^1: Stre0001,Stre0002 -> A1Str001,B2Str001"
    ) in report_lines
    assert "Selected by family: BEND:1, STRETCH:2" in report_lines
    assert "Coordinate Definitions" in report_lines
    assert any(
        "A1Str001" in line
        and "state=ACTIVE" in line
        and "unit=angstrom" in line
        and "components=" in line
        for line in report_lines
    )
    assert any("B2Str001" in line and "state=FROZEN" in line for line in report_lines)
    assert any(
        line.startswith("A1Str001 irrep=A1 family=STRETCH")
        and "P001:+0.707106781187" in line
        and "P002:+0.707106781187" in line
        for line in report_lines
    )
    assert sycart[0] == "SCHEMA oracle.xyz.sycart.v1"
    assert "STATUS BUILT" in sycart
    assert "SYMMETRY_MODE COMPLETE_ISOTYPIC_PROJECTORS" in sycart
    assert "EXTERNAL_MODE_COUNT 6" in sycart
    assert "LINEARITY NONLINEAR" in sycart
    assert "COORD_COUNT 3" in sycart
    assert any(line.startswith("SYC001 IRREP=A1 COMPONENTS=") for line in sycart)
    assert any(line.startswith("SYC003 IRREP=B2 COMPONENTS=") for line in sycart)


def test_recenter_frozen_sonic_can_lower_only_the_retained_group(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 0 1 0\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    frozen = write_gicforge_build_sections(xyzin, symmetrize=True)

    path_view = retained_sonic_definition(frozen, retained_group="C1")
    assert path_view.reference_coordinates_angstrom == (
        frozen.reference_coordinates_angstrom
    )
    assert sonic_definition_identity_sha256(path_view) == (
        sonic_definition_identity_sha256(frozen)
    )

    recentered = recenter_sonic_definition_from_xyzin(
        xyzin,
        frozen,
        retained_group="C1",
    )

    assert sonic_definition_identity_sha256(recentered) == (
        sonic_definition_identity_sha256(frozen)
    )
    assert recentered.point_group == "C1"
    assert recentered.symmetrize is False
    assert recentered.symmetry_diagnostics is None
    assert {gic.irrep for gic in recentered.gics} == {"A"}
    persisted = read_gic_definition_from_xyzin(xyzin)
    assert persisted.point_group == "C1"
    assert {gic.irrep for gic in persisted.gics} == {"A"}


def test_recenter_frozen_sonic_records_matching_closed_contact_policy(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 0 1 0\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    frozen = replace(
        write_gicforge_build_sections(xyzin, symmetrize=False),
        fragment_mode="SPECIAL_COORDINATES",
    )

    recentered = recenter_sonic_definition_from_xyzin(
        xyzin,
        frozen,
        retained_group="C1",
        closed_contact_policy="SPECIAL_COORDINATES",
    )

    assert "CLOSED_CONTACT_POLICY SPECIAL_COORDINATES" in (
        recentered.semantic_diagnostics
    )
    assert sonic_definition_identity_sha256(recentered) == (
        sonic_definition_identity_sha256(frozen)
    )


def test_gicforge_local_salc_contract_reports_domains_groups_and_pruning(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater local SALC\nO 0 0 0\nH 0 0 1\nH 0 1 0\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)

    definition = write_gicforge_build_sections(
        xyzin,
        local_salc=True,
        symmetrize=True,
    )
    details = "\n".join(definition.reduction_diagnostics.skipped_dependent_details)
    report = "\n".join(gic_report_from_xyzin(xyzin))

    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert "LOCAL_SALC GIC=Stre0001 KIND=STRETCH DOMAIN=CENTER:1" in details
    assert "GROUP=C2v" in details
    assert "LOCAL_IRREP=A1" in details
    assert "STATUS=KEPT" in details
    assert "GIC=Stre0001 KIND=STRETCH DOMAIN=CENTER:1" in report


def test_local_salc_detects_c3v_methyl_domain_inside_c1_molecule_and_is_rotation_invariant(
    tmp_path,
):
    atoms = ("C", "H", "H", "H", "C", "F", "O", "H")
    coordinates = _c1_methyl_probe_coordinates()
    angle = 0.731
    axis = np.array((1.0, -2.0, 0.5), dtype=float)
    axis /= np.linalg.norm(axis)
    cross = np.array(
        [
            (0.0, -axis[2], axis[1]),
            (axis[2], 0.0, -axis[0]),
            (-axis[1], axis[0], 0.0),
        ],
        dtype=float,
    )
    rotation = (
        np.eye(3) * np.cos(angle)
        + (1.0 - np.cos(angle)) * np.outer(axis, axis)
        + np.sin(angle) * cross
    )

    def build(label: str, coords: np.ndarray):
        source = tmp_path / f"{label}.xyz"
        source.write_text(
            "\n".join(
                [str(len(atoms)), label]
                + [
                    f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
                    for atom, xyz in zip(atoms, coords)
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        xyzin = tmp_path / f"{label}.xyzin"
        preprocess_to_enriched_xyz(source, xyzin)
        write_validation_section(xyzin)
        definition = write_gicforge_build_sections(
            xyzin,
            local_salc=True,
            symmetrize=True,
        )
        local_details = tuple(
            detail
            for detail in definition.reduction_diagnostics.skipped_dependent_details
            if "LOCAL_SALC" in detail and "DOMAIN=CENTER:1" in detail
        )
        return definition, local_details

    original, original_details = build("c1-methyl", coordinates)
    rotated, rotated_details = build("c1-methyl-rotated", coordinates @ rotation.T)

    assert original.point_group == rotated.point_group == "C1"
    assert original.rank == original.target_rank == 18
    assert rotated.rank == rotated.target_rank == 18
    assert original.symmetry_diagnostics.method == "LOCAL_BLOCK_SALC"
    assert original_details == rotated_details
    assert any(
        "KIND=STRETCH" in detail
        and "GROUP=C3v" in detail
        and "LOCAL_IRREP=A1" in detail
        and "SIZE=3" in detail
        for detail in original_details
    )
    assert any(
        "KIND=XY3_ANGLE" in detail
        and "GROUP=C3v" in detail
        and "BASIS=A1_PLUS_2E" in detail
        and "NORMALIZATION=ORTHONORMAL" in detail
        for detail in original_details
    )
    stretch_details = [detail for detail in original_details if "KIND=STRETCH" in detail]
    assert all("ZEFF_TOL=5.0e-04" in detail for detail in stretch_details)
    assert all("DIST_TOL=1.0e-03" in detail for detail in stretch_details)


def test_local_salc_ring_domains_record_substitution_and_shared_edge_ownership(tmp_path):
    definitions = {}
    for source_name in ("benzene.inp", "toluene.inp", "azulene.inp"):
        xyzin = tmp_path / f"{source_name}.xyzin"
        preprocess_to_enriched_xyz(_test_molecule_path(source_name), xyzin)
        write_validation_section(xyzin)
        definitions[source_name] = write_gicforge_build_sections(
            xyzin,
            local_salc=True,
            symmetrize=True,
        )

    benzene = definitions["benzene.inp"]
    toluene = definitions["toluene.inp"]
    azulene = definitions["azulene.inp"]
    for definition in definitions.values():
        assert definition.rank == definition.target_rank

    benzene_ring = "\n".join(
        detail
        for detail in benzene.reduction_diagnostics.skipped_dependent_details
        if "LOCAL_SALC" in detail and "DOMAIN=RING:1" in detail
    )
    toluene_ring = "\n".join(
        detail
        for detail in toluene.reduction_diagnostics.skipped_dependent_details
        if "LOCAL_SALC" in detail and "DOMAIN=RING:1" in detail
    )
    azulene_ring = "\n".join(
        detail
        for detail in (
            azulene.reduction_diagnostics.selected_by_family
            + azulene.reduction_diagnostics.skipped_dependent_details
        )
        if "LOCAL_SALC" in detail and "DOMAIN=RING:" in detail
    )

    assert benzene.point_group == "D6h"
    assert "GROUP=D6" in benzene_ring
    assert "OPERATIONS=12" in benzene_ring
    assert toluene.point_group == "Cs"
    assert "GROUP=C1" in toluene_ring
    assert "OPERATIONS=1" in toluene_ring
    assert azulene.point_group == "C2v"
    assert "DOMAIN=RING:1" in azulene_ring
    assert "DOMAIN=RING:2" in azulene_ring
    assert "SHARED_EDGES=0" in azulene_ring
    assert "SHARED_EDGES=1" in azulene_ring
    assert azulene_ring.count("KIND=RING_ANGLE") >= 2
    assert azulene_ring.count("KIND=AROMATIC_BLOCK_OUT_OF_PLANE") >= 2
    assert "AROMATIC_BLOCK=1" in azulene_ring
    assert "AROMATIC_BLOCK=2" not in azulene_ring


def test_local_salc_c1_ring_keeps_primitive_stretches_and_ring_deformations():
    geometry = read_geometry(_test_molecule_path("toluene.inp"))
    model = build_gicforge_python_model(
        geometry.atoms,
        geometry.coordinates_angstrom,
        local_salc=True,
    )

    ring_stretches = [
        coordinate
        for coordinate in model.coordinates
        if coordinate.block == "Stre" and "DOMAIN=RING:1" in coordinate.diagnostic
    ]
    ring_deformations = [
        coordinate
        for coordinate in model.coordinates
        if coordinate.block == "RDef" and "DOMAIN=RING:1" in coordinate.diagnostic
    ]
    ring_puckers = [
        coordinate
        for coordinate in model.coordinates
        if coordinate.block == "RPck" and "DOMAIN=RING:1" in coordinate.diagnostic
    ]

    assert len(model.coordinates) == model.target_rank
    assert len(ring_stretches) == 6
    assert all(len(coordinate.terms) == 1 for coordinate in ring_stretches)
    assert all("GROUP=C1" in coordinate.diagnostic for coordinate in ring_stretches)
    assert len(ring_deformations) == 3
    assert all(len(coordinate.terms) == 6 for coordinate in ring_deformations)
    assert len(ring_puckers) == 3
    assert all(coordinate.dominant_kind == "out_of_plane" for coordinate in ring_puckers)
    assert all(
        "KIND=AROMATIC_BLOCK_OUT_OF_PLANE" in coordinate.diagnostic for coordinate in ring_puckers
    )
    assert all(
        "MODEL=AROMATIC_LOCAL_OUT_OF_PLANE" in coordinate.diagnostic for coordinate in ring_puckers
    )
    assert all("PRIMITIVE=OUT_OF_PLANE" in coordinate.diagnostic for coordinate in ring_puckers)


@pytest.mark.parametrize(
    ("molecule", "expected_rank", "expected_ring_puckers"),
    [
        ("cyclohexane.inp", 48, 3),
        ("cyclottane.inp", 66, 5),
    ],
)
def test_nonaromatic_minimum_ring_uses_charm_even_if_local_u_is_requested(
    tmp_path,
    molecule,
    expected_rank,
    expected_ring_puckers,
):
    source = _test_molecule_path(molecule)
    xyzin = tmp_path / f"{Path(molecule).stem}.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        local_salc=True,
        symmetrize=False,
        ring_puckering_model="local_out_of_plane",
    )
    rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}
    ring_puckers = [gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"]
    diagnostics = "\n".join(definition.reduction_diagnostics.skipped_dependent_details)

    assert definition.target_rank == expected_rank
    assert definition.rank == expected_rank
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == expected_rank
    assert len(ring_puckers) == expected_ring_puckers
    assert all(
        primitive_by_id[primitive_id].function == "SOOP"
        for gic in ring_puckers
        for primitive_id, _coefficient in gic.coefficients
    )
    assert "KIND=RING_CHARM" in diagnostics
    assert "MODEL=CHARM" in diagnostics
    assert f"H_RANK={expected_ring_puckers}/{expected_ring_puckers}" in diagnostics


def test_gicforge_build_definition_uses_saved_topology(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.0 0.0 0.0",
                "H 0.0 0.0 1.0",
                "H 0.0 1.0 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    definition = build_gic_definition_from_xyzin(xyzin)

    assert [primitive.gaussian_expression() for primitive in definition.primitives] == [
        "R(1,2)",
        "R(1,3)",
        "A(2,1,3)",
    ]


def test_c3v_ring_puckering_global_candidates_are_cartesian_irrep_pure(tmp_path):
    source = tmp_path / "trisilacyclohexane.xyz"
    source.write_text(
        "18\nC3v Baker minimum\n"
        "Si 1.521716 0.878563 0.264641\n"
        "Si -1.521716 0.878563 0.264641\n"
        "Si 0.000000 -1.757127 0.264641\n"
        "C 0.000000 1.754842 -0.347383\n"
        "C 1.519738 -0.877421 -0.347383\n"
        "C -1.519738 -0.877421 -0.347383\n"
        "H 0.000000 2.780311 0.024082\n"
        "H 2.407820 -1.390156 0.024082\n"
        "H -2.407820 -1.390156 0.024082\n"
        "H 0.000000 1.765443 -1.437648\n"
        "H 1.528918 -0.882721 -1.437648\n"
        "H -1.528918 -0.882721 -1.437648\n"
        "H 2.725015 1.573288 -0.247856\n"
        "H -2.725015 1.573288 -0.247856\n"
        "H 1.540501 0.889408 1.744165\n"
        "H -1.540501 0.889408 1.744165\n"
        "H 0.000000 -1.778817 1.744165\n"
        "H 0.000000 -3.146577 -0.247856\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "trisilacyclohexane.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)

    definition = write_gic_definition_from_oracle_contract(
        xyzin,
        symmetrize=True,
        sycart=True,
    )

    assert definition.point_group == "C3v"
    assert definition.rank == 48
    assert len(definition.gics) == 48


def test_xh_stretch_policy_defaults_to_ordinary_stretches(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.0 0.0 0.0",
                "H 0.0 0.0 1.0",
                "H 0.0 1.0 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin)
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")

    assert "LOCAL_XH_STRETCH" not in {primitive.family for primitive in definition.primitives}
    assert "XH_STRETCH_POLICY SYMMETRIZE" in gic


def test_xh_stretch_policy_can_keep_xh2_class_local(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.0 0.0 0.0",
                "H 0.0 0.0 1.0",
                "H 0.0 1.0 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        xh_stretch_policy="local-selected",
        local_xh_classes=("XH2",),
    )
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")
    families = Counter(primitive.family for primitive in definition.primitives)

    assert families["LOCAL_XH_STRETCH"] == 2
    assert families["BEND"] == 1
    assert "LOCAL_XH_CLASSES XH2" in gic


def test_xh_stretch_policy_can_keep_xh3_class_local(tmp_path):
    source = tmp_path / "ammonia.xyz"
    source.write_text(
        "\n".join(
            [
                "4",
                "ammonia",
                "N 0.00000000 0.00000000 0.00000000",
                "H 0.94000000 0.00000000 0.00000000",
                "H -0.31300000 0.88500000 0.00000000",
                "H -0.31300000 -0.44200000 0.76600000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "ammonia.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        xh_stretch_policy="local-selected",
        local_xh_classes=("XH3",),
    )

    assert Counter(primitive.family for primitive in definition.primitives)["LOCAL_XH_STRETCH"] == 3


def test_gicforge_build_gaussian_input_includes_readgic_block(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.0 0.0 0.0",
                "H 0.0 0.0 1.0",
                "H 0.0 1.0 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    gjf = tmp_path / "water.gjf"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin)
    write_gicforge_gaussian_input(xyzin, gjf, route="#p hf/sto-3g")

    text = gjf.read_text(encoding="utf-8")
    assert gaussian_gic_lines_from_xyzin(xyzin) == [
        "GIC001 = R(1,2)",
        "GIC002 = R(1,3)",
        "GIC003 = A(2,1,3)",
    ]
    assert "#p hf/sto-3g geom=readallgic output=pickett" in text
    assert "Pop=Hirshfeld IOp(6/80=1)" in text
    distance_line = next(line for line in text.splitlines() if line.startswith("GIC001(Value="))
    distance_value = float(distance_line.split("Value=", 1)[1].split(")", 1)[0])
    assert distance_value == pytest.approx(1.0, abs=5.0e-9)
    assert distance_line.endswith(" = R(1,2)")
    assert "GIC003(Value=90.0) = A(2,1,3)" in text

    write_gicforge_gaussian_input(xyzin, gjf, route="#p hf/sto-3g opt")
    text = gjf.read_text(encoding="utf-8")
    assert "#p hf/sto-3g opt=readallgic output=pickett" in text

    write_gicforge_gaussian_input(
        xyzin,
        gjf,
        route="#p hf/sto-3g opt=(MaxCycle=1) geom=readallgic",
    )
    text = gjf.read_text(encoding="utf-8")
    assert "#p hf/sto-3g opt=(readallgic,MaxCycle=1) output=pickett" in text
    assert "geom=readallgic" not in text.lower()

    with pytest.raises(GaussianWriteError):
        write_gicforge_gaussian_input(
            xyzin,
            gjf,
            route="#p hf/sto-3g geom=(readallgic,gicallsym)",
        )
    assert "gicallsym" not in text.lower()

    basis = tmp_path / "custom.gbs"
    basis.write_text("-H 0\nS 1 1.0\n 1.0 1.0\n****\n", encoding="utf-8")
    write_gicforge_gaussian_input(
        xyzin,
        gjf,
        route="#p hf/gen opt",
        basis_set_file=basis,
    )
    text = gjf.read_text(encoding="utf-8")
    assert text.index("GIC001(Value=") < text.index("-H 0")


def test_gaussian_writer_uses_one_active_dihedral_proxy_for_g16_compatibility():
    from matrix_gaussian.writers import _gaussian_g16_compatible_active_dihedral_lines

    lines = _gaussian_g16_compatible_active_dihedral_lines(
        [
            "OuPl001 = U(1,2,3,4)",
            "Tors001 = 0.577*(D(1,2,3,4))+0.577*(D(1,2,3,5))",
            "Puck001 = 0.5*(D(1,2,3,4))-0.5*(D(2,3,4,5))",
            "RPck001(Frozen) = 0.5*(D(1,2,3,4))-0.5*(D(2,3,4,5))",
            "Aux001(Inactive) = D(3,4,5,6)+D(4,5,6,7)",
        ]
    )

    assert lines == [
        "OuPl001 = D(2,1,4,3)",
        "Tors001 = D(1,2,3,4)",
        "Puck001 = D(2,3,4,5)",
        "RPck001(Frozen) = 0.5*(Tors001)-0.5*(Puck001)",
        "V0001(Inactive) = D(3,4,5,6)",
        "V0002(Inactive) = D(4,5,6,7)",
        "Aux001(Inactive) = V0001+V0002",
    ]


@pytest.mark.parametrize(
    ("molecule", "expected_point_group", "expected_rank", "expected_tokens"),
    [
        ("pyrrole.inp", "C2v", 24, ("RPck", "Z(")),
        ("azulene.inp", "C2v", 48, ("BtFl", "RPck", "Z(")),
        ("spiro.inp", "C2", 87, ("ASpir001", "ARPck001", "Z(")),
        ("cubane.inp", "Oh", 42, ("EuBtFl001", "Z(")),
        ("ferrocene.inp", "D5h", 57, ("A1pCnAt001", "CxC031(Inactive)", "SQRT(")),
        (
            "ferrocene_staggered.inp",
            "D5d",
            57,
            ("A1gCnAt001", "A2uCnAt001", "CxC031(Inactive)", "SQRT("),
        ),
    ],
)
def test_gicforge_gaussian_input_smoke_for_symmetrized_nontrivial_cases(
    tmp_path,
    molecule,
    expected_point_group,
    expected_rank,
    expected_tokens,
):
    source = _test_molecule_path(molecule)
    xyzin = tmp_path / f"{Path(molecule).stem}.xyzin"
    gjf = tmp_path / f"{Path(molecule).stem}.gjf"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    if molecule.startswith("ferrocene"):
        write_interaction_center_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        sycart=True,
    )
    write_gicforge_gaussian_input(
        xyzin,
        gjf,
        route="#p hf/sto-3g opt=(MaxCycle=1)",
        title=f"MATRIX symmetrized GIC smoke: {Path(molecule).stem}",
        total_symmetric_only=False,
    )
    text = gjf.read_text(encoding="utf-8")
    definition_lines = [
        line
        for line in text.splitlines()
        if "=" in line and not line.lstrip().startswith(("#", "!", "%"))
    ]
    definition_names = [
        line.split("=", 1)[0].strip().replace("(Inactive)", "") for line in definition_lines
    ]

    assert definition.point_group == expected_point_group
    assert definition.rank == expected_rank
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.status in {
        "APPLIED",
        "APPLIED_PARTITION_QUOTA_RANK_REVEALING",
    }
    assert "#p hf/sto-3g opt=(readallgic,MaxCycle=1) output=pickett" in text
    assert "geom=readallgic" not in text.lower()
    assert "! ORACLE_SCHEMA" not in text
    assert len(definition_lines) >= len(definition.gics)
    assert "gicallsym" not in text.lower()
    assert "PENDING" not in text
    assert "UNASSIGNED" not in text
    assert not any("'" in name for name in definition_names)
    for token in expected_tokens:
        if token in {"D(", "H(", "U(", "Z(", "SQRT(", "CxC031(Inactive)"}:
            assert token in text
        else:
            assert any(token in gic.name for gic in definition.gics)


def test_gicforge_native_analytic_b_rows_match_diagnostic_finite_difference():
    coords = np.asarray(
        [
            [0.00, 0.00, 0.00],
            [1.20, 0.00, 0.00],
            [1.80, 1.05, 0.20],
            [2.55, 1.20, 1.05],
        ],
        dtype=float,
    )
    linear_coords = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.001, 0.0],
        ],
        dtype=float,
    )
    primitives = [
        (GICPrimitive("P001", "Str", "STRETCH", "R", (1, 2)), coords),
        (GICPrimitive("P002", "Bend", "BEND", "A", (1, 2, 3)), coords),
        (GICPrimitive("P003", "Tors", "TORSION", "D", (1, 2, 3, 4)), coords),
        (GICPrimitive("P004", "OuPl", "OUT_OF_PLANE", "U", (2, 1, 3, 4)), coords),
        (
            GICPrimitive("P005", "LinB", "LINEAR_BEND", "L", (1, 2, 3), mode=-1),
            linear_coords,
        ),
    ]

    for primitive, primitive_coords in primitives:
        analytic = _analytic_b_row(primitive, primitive_coords)
        diagnostic_fd = _finite_difference_b_row(
            primitive,
            primitive_coords,
            step_angstrom=1.0e-6,
        )
        assert np.max(np.abs(analytic - diagnostic_fd)) < 1.0e-5


def test_gicforge_generates_out_of_plane_or_improper_dihedral_mode():
    coords = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.2],
            [0.0, 1.0, -0.1],
            [0.0, 0.0, 1.1],
        ],
        dtype=float,
    )
    bonds = ((1, 2), (1, 3), (1, 4))

    oop_candidates = _primitive_candidates(bonds, coords=coords, natoms=4)
    oop = next(primitive for primitive in oop_candidates if primitive.family == "OUT_OF_PLANE")
    assert oop.function == "U"
    assert oop.name == "OuPl0001"
    assert oop.gaussian_expression() == "U(1,2,3,4)"

    improper_candidates = _primitive_candidates(
        bonds,
        coords=coords,
        natoms=4,
        improper_dihedrals=True,
    )
    improper = next(
        primitive for primitive in improper_candidates if primitive.family == "IMPROPER_DIHEDRAL"
    )
    assert improper.function == "IMPD"
    assert improper.name == "ImpD0001"
    assert improper.gaussian_expression() == "D(2,1,4,3)"
    assert _primitive_value(improper, coords) == pytest.approx(
        _test_dihedral_value(coords, (2, 1, 4, 3))
    )
    assert (
        np.max(
            np.abs(_analytic_b_row(improper, coords) - _finite_difference_b_row(improper, coords))
        )
        < 1.0e-5
    )


def test_xy2z_out_of_plane_order_gives_covariant_analytic_b_row():
    coords = np.asarray(
        [
            [0.65712719, 0.0, -0.01026361],
            [-0.67473428, 0.0, 0.05001258],
            [-1.15609395, 0.93773362, -0.23653031],
            [-1.15609395, -0.93773362, -0.23653031],
        ],
        dtype=float,
    )
    candidates = _primitive_candidates(
        ((1, 2), (2, 3), (2, 4)),
        coords=coords,
        natoms=4,
        atom_symbols=("O", "C", "H", "H"),
    )
    oop = next(primitive for primitive in candidates if primitive.family == "OUT_OF_PLANE")
    assert oop.atoms == (2, 3, 4, 1)

    reflection = GICPointGroupOperation(
        "sigma_xz",
        ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
        (1, 2, 4, 3),
    )
    cartesian = _cartesian_operation_matrix(reflection, natoms=4)
    analytic = _analytic_b_row(oop, coords)
    np.testing.assert_allclose(analytic @ cartesian, analytic, atol=1.0e-12)
    np.testing.assert_allclose(
        analytic,
        _finite_difference_b_row(oop, coords, step_angstrom=1.0e-6),
        atol=1.0e-5,
    )


def test_pyramidal_cs_sonic_contract_has_cross_irrep_orthogonal_analytic_b(tmp_path):
    source = tmp_path / "pyramidal_xy2z.xyz"
    source.write_text(
        """4
pyramidal XY2Z, exact Cs
O  0.65712719  0.00000000 -0.01026361
C -0.67473428  0.00000000  0.05001258
H -1.15609395  0.93773362 -0.23653031
H -1.15609395 -0.93773362 -0.23653031
""",
        encoding="utf-8",
    )
    xyzin = tmp_path / "pyramidal_xy2z.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    assert definition.point_group == "Cs"
    oop = [gic for gic in definition.gics if gic.family == "OUT_OF_PLANE"]
    assert len(oop) == 1
    assert oop[0].irrep == "A'"

    rows = np.asarray(build_gic_b_matrix_from_xyzin(xyzin).rows, dtype=float)
    normalized = rows / np.linalg.norm(rows, axis=1)[:, None]
    for left, left_gic in enumerate(definition.gics):
        for right in range(left + 1, len(definition.gics)):
            if left_gic.irrep != definition.gics[right].irrep:
                assert abs(float(np.dot(normalized[left], normalized[right]))) < 1.0e-10


def test_heterogeneous_tricoordinate_center_uses_analytic_cyclic_mean():
    coords = np.asarray(
        [
            [0.0, 0.0, 0.15],
            [1.20, 0.0, 0.0],
            [-0.55, 1.02, 0.0],
            [-0.72, -0.91, 0.0],
        ],
        dtype=float,
    )
    adjacency = {1: {2, 3, 4}, 2: {1}, 3: {1}, 4: {1}}
    orders = _out_of_plane_atom_orders(
        1,
        (2, 3, 4),
        adjacency=adjacency,
        atom_symbols=("N", "F", "Cl", "Br"),
        coords=coords,
        bond_orders={},
    )
    assert orders == ((1, 2, 3, 4), (1, 3, 4, 2), (1, 4, 2, 3))

    primitives = tuple(
        GICPrimitive(f"P{index}", f"U{index}", "OUT_OF_PLANE", "U", atoms)
        for index, atoms in enumerate(orders, start=1)
    )
    analytic_mean = sum((_analytic_b_row(primitive, coords) for primitive in primitives)) / 3.0
    finite_difference_mean = (
        sum(
            (
                _finite_difference_b_row(primitive, coords, step_angstrom=1.0e-6)
                for primitive in primitives
            )
        )
        / 3.0
    )
    np.testing.assert_allclose(analytic_mean, finite_difference_mean, atol=1.0e-5)


def test_gicforge_build_handles_corpus_zmatrix_case(tmp_path):
    source = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "test_molecules"
        / "molecules"
        / "h2cozmat.inp"
    )
    xyzin = tmp_path / "h2co.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin)

    assert definition.target_rank == 6
    assert definition.rank == 6
    assert len(definition.gics) == 6


@pytest.mark.parametrize("ring_size", range(4, 17))
def test_oracle_ring_puckering_fourier_coefficients_are_full_rank(ring_size):
    components = _ring_pucker_component_terms(tuple(range(ring_size)))
    coefficients = np.asarray(
        [[coefficient for coefficient, _atoms in component] for component in components]
    )

    assert coefficients.shape == (ring_size - 3, ring_size)
    assert np.linalg.matrix_rank(coefficients, tol=1.0e-12) == ring_size - 3


def test_gicforge_ring_puckering_weights_high_bond_order_dihedral():
    ring = (1, 2, 3, 4, 5)
    unweighted = _ring_pucker_component_terms(ring)[0]
    weighted = _ring_pucker_component_terms(
        ring,
        bond_orders={
            (1, 2): 1.1,
            (2, 3): 1.8,
            (3, 4): 1.1,
            (4, 5): 1.1,
            (1, 5): 1.1,
        },
    )[0]
    by_atoms = {atoms: coefficient for coefficient, atoms in weighted}
    unweighted_by_atoms = {atoms: coefficient for coefficient, atoms in unweighted}

    assert abs(by_atoms[(1, 2, 3, 4)]) < abs(unweighted_by_atoms[(1, 2, 3, 4)])
    np.testing.assert_allclose(
        np.linalg.norm([coefficient for coefficient, _atoms in weighted]),
        1.0,
        atol=1.0e-14,
    )


def test_gicforge_ring_puckering_keeps_equivalent_high_order_ring_unweighted():
    ring = (1, 2, 3, 4, 5)
    unweighted = _ring_pucker_component_terms(ring)
    weighted = _ring_pucker_component_terms(
        ring,
        bond_orders={
            (1, 2): 1.45,
            (2, 3): 1.45,
            (3, 4): 1.45,
            (4, 5): 1.45,
            (1, 5): 1.45,
        },
    )

    np.testing.assert_allclose(
        [[coefficient for coefficient, _atoms in component] for component in weighted],
        [[coefficient for coefficient, _atoms in component] for component in unweighted],
        atol=1.0e-14,
    )


def test_gicforge_writes_ring_puckering_bond_order_diagnostics(tmp_path):
    source = _test_molecule_path("pyrrole.inp")
    xyzin = tmp_path / "pyrrole.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin)
    diagnostics = section_content(
        xyzin.read_text(encoding="utf-8").splitlines(),
        "GIC",
    )
    ring_block = []
    capture = False
    for line in diagnostics:
        if line.strip().upper() == "[RING_PUCKERING_DIAGNOSTICS]":
            capture = True
            continue
        if capture and line.startswith("["):
            break
        if capture:
            ring_block.append(line)

    assert ring_block
    assert any(
        "BOND_ORDERS=" in line
        and "MODEL=AROMATIC_LOCAL_OUT_OF_PLANE" in line
        and "PRIMITIVE=SOOP" in line
        and "WEIGHTING=LOCAL_SALC" in line
        and "FLEX=" not in line
        for line in ring_block
    )


@pytest.mark.parametrize(
    ("molecule", "expected_rank", "expected_rpck_count"),
    [
        ("naphtalene.inp", 48, 6),
        ("phenantrene.inp", 66, 9),
        ("pyrene.inp", 72, 8),
    ],
)
def test_gicforge_ring_puckering_numeric_corpus_fused(
    tmp_path,
    molecule,
    expected_rank,
    expected_rpck_count,
):
    source = _test_molecule_path(molecule)
    xyzin = tmp_path / f"{molecule}.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin)
    rpck_gics = [gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"]
    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)

    assert definition.target_rank == expected_rank
    assert definition.rank == expected_rank
    assert len(rpck_gics) == expected_rpck_count
    if expected_rpck_count == 0:
        assert not any(line.startswith("RPck") for line in gaussian_lines)
        return
    assert any(line.startswith("RPck") for line in gaussian_lines)
    assert not any(line.startswith("QPck") for line in gaussian_lines)
    assert not any(line.startswith("PhiP") for line in gaussian_lines)
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}
    for gic in rpck_gics:
        assert sum(coefficient**2 for _primitive_id, coefficient in gic.coefficients) == (
            pytest.approx(1.0, abs=1.0e-12)
        )
        assert all(
            primitive_by_id[primitive_id].family == "RING_PUCKER_COMPONENT"
            and primitive_by_id[primitive_id].function == "SOOP"
            for primitive_id, _coefficient in gic.coefficients
        )


def test_gicforge_build_uses_built_fragments_for_relative_coordinates(tmp_path):
    source = tmp_path / "dimer.xyz"
    source.write_text(
        "\n".join(
            [
                "6",
                "water dimer fragments",
                "O 0.00 0.00 0.00",
                "H 0.96 0.00 0.00",
                "H -0.24 0.93 0.00",
                "O 0.00 0.00 3.20",
                "H 0.96 0.00 3.20",
                "H -0.24 0.93 3.20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "dimer.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, fragment_mode="special-coordinates")
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")
    primitive_lines = [line for line in gic if line.startswith("P")]
    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)

    assert definition.target_rank == 12
    assert definition.rank == 12
    assert len(definition.gics) == 12
    assert "RANK_METHOD analytic_b_matrix_mgs_greedy" in gic
    assert "REDUCTION_POLICY SPECIAL_PROTECTED_FIRST_THEN_ORDINARY_ANALYTIC_RANK" in gic
    assert "[REDUCTION_DIAGNOSTICS]" in gic
    assert any(line.startswith("SELECTED P") for line in gic)
    assert sum("FAMILY=STRETCH" in line for line in primitive_lines) == 4
    assert sum("FAMILY=BEND" in line for line in primitive_lines) == 2
    assert sum("FAMILY=FRAG_TRANSLATION" in line for line in primitive_lines) == 2
    assert sum("FAMILY=FRAG_DISTANCE" in line for line in primitive_lines) == 1
    assert any(
        "FAMILY=FRAG_ORIENTATION CLASS=SPECIAL_PROTECTED FUNCTION=FROT" in line
        for line in primitive_lines
    )
    assert any("REFS=F002,F001" in line for line in primitive_lines)
    assert "F001=Fragment(1,2,3)" in gaussian_lines
    assert "F002=Fragment(4,5,6)" in gaussian_lines
    assert "CxF001(Inactive)=XCntr(F001)" in gaussian_lines
    assert any("KxF002F001" in line for line in gaussian_lines)
    assert "ExF002F001(Inactive)=4*KxF002F001/(1+KwF002F001)" in gaussian_lines
    assert "EyF002F001(Inactive)=4*KyF002F001/(1+KwF002F001)" in gaussian_lines
    assert "EzF002F001(Inactive)=4*KzF002F001/(1+KwF002F001)" in gaussian_lines
    assert not any(line.startswith(("KnF002F001", "ThF002F001")) for line in gaussian_lines)
    assert any(" = ExF002F001" in line for line in gaussian_lines)
    from matrix_gaussian.writers import _gaussian_gic_lines_with_values

    valued_lines = _gaussian_gic_lines_with_values(
        gaussian_lines,
        definition.reference_coordinates_angstrom,
    )
    assert "F001=Fragment(1,2,3)" in valued_lines
    assert "F002=Fragment(4,5,6)" in valued_lines
    report_lines = gic_report_from_xyzin(xyzin)
    assert "Mode: SPECIAL_COORDINATES" in report_lines
    assert "Policy: frozen ORACLE atlas; keep fragments as protected bodies." in report_lines
    assert any("family=FRAG_TRANSLATION" in line for line in report_lines)
    assert any("family=FRAG_ORIENTATION" in line for line in report_lines)


def test_gicforge_build_auto_materializes_disconnected_fragments(tmp_path):
    source = tmp_path / "water_dimer_auto.xyz"
    source.write_text(
        "\n".join(
            [
                "6",
                "water dimer automatic fragment detection",
                "O 0.00 0.00 0.00",
                "H 0.96 0.00 0.00",
                "H -0.24 0.93 0.00",
                "O 0.00 0.00 3.20",
                "H 0.96 0.00 3.20",
                "H -0.24 0.93 3.20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water_dimer_auto.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)

    assert any(
        line.startswith("SCHEMA matrix.xyz.fragments.v1")
        for line in section_content(xyzin.read_text(encoding="utf-8").splitlines(), "FRAGMENTS")
    )
    assert definition.target_rank == 12
    assert definition.rank == 12
    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    assert not definition.pseudo_bonds
    assert sum(item.family == "FRAG_TRANSLATION" for item in definition.gics) == 2
    assert sum(item.family == "FRAG_DISTANCE" for item in definition.gics) == 1
    assert sum(item.family == "FRAG_ORIENTATION" for item in definition.gics) == 3


@pytest.mark.parametrize(
    "xyz",
    [
        """8
formic acid-water planar-center conditioning
C -1.166834 -0.022170 -0.001233
H -2.249909 0.120090 -0.014417
O -0.641761 -1.110525 0.004735
O -0.534762 1.139864 0.007628
H 0.431140 0.961257 0.018692
O 1.918928 -0.022479 -0.051660
H 2.588864 -0.130351 0.623746
H 1.340688 -0.795897 0.010336
""",
        """9
formamide-water planar-center conditioning
N -0.700127 -1.128742 -0.015445
H -1.321756 -1.912711 0.014357
H 0.301187 -1.264892 -0.043617
C -1.189037 0.122238 0.008679
H -2.285085 0.166223 0.042991
O -0.510300 1.136274 -0.006758
O 1.970971 -0.100951 0.043015
H 2.709891 0.208354 -0.479510
H 1.299330 0.599360 0.001634
""",
    ],
)
def test_fragment_sonic_keeps_soop_and_eliminates_third_tricoordinated_bend(tmp_path, xyz):
    source = tmp_path / "complex.xyz"
    source.write_text(xyz, encoding="utf-8")
    xyzin = tmp_path / "complex.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=False)
    rows = np.asarray(build_gic_b_matrix_from_xyzin(xyzin).rows, dtype=float)

    assert definition.rank == definition.target_rank
    assert any(gic.family == "OUT_OF_PLANE" for gic in definition.gics)
    assert not any(gic.family == "IMPROPER_DIHEDRAL" for gic in definition.gics)
    normalized_rows = rows / np.linalg.norm(rows, axis=1)[:, None]
    assert np.linalg.cond(normalized_rows) < 20.0
    gic_lines = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")
    assert "OUT_OF_PLANE_MODE SOOP" in gic_lines
    assert all(primitive.function != "U" for primitive in definition.primitives)


def test_smith_writes_symmetric_cartesian_motion_for_every_sonic(tmp_path):
    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"
    diagnostics_directory = tmp_path / "water_sonic"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
    )
    result = write_sonic_diagnostics(xyzin, diagnostics_directory)
    payload = json.loads(result.manifest.read_text(encoding="utf-8"))

    assert len(result.motions) == len(definition.gics) == 3
    assert payload["schema"] == "matrix.smith.sonic_diagnostics.v2"
    assert payload["motion_model"] == "CONSTANT_REFERENCE_B_PSEUDOINVERSE"
    assert payload["cartesian_metric"] == "euclidean"
    assert payload["b_pseudoinverse_rcond"] == pytest.approx(1.0e-8)
    assert payload["coordinate_count"] == 3
    assert payload["mass_source_resolved"] == "not-used"
    assert payload["topology_validation"] == "FULL_ORACLE_PER_ACCEPTED_FRAME"
    assert payload["topology_workers_requested"] == "auto"
    assert payload["topology_workers_used"] == 1
    assert payload["topology_parallel_backend"] == "SERIAL"
    assert payload["topology_cache_hits"] == 0
    assert payload["topology_cache_misses"] == 3
    assert payload["topology_checks_reused"] == 0
    assert payload["topology_checks_executed"] == payload["full_topology_check_count"]
    assert payload["full_topology_check_count"] == sum(
        record["full_topology_checks"] for record in payload["coordinates"]
    )
    assert result.coordinate_report.is_file()
    assert result.aggregate_trajectory.is_file()
    assert all(motion.status == "CONSTANT_B" for motion in result.motions)
    for motion, record in zip(result.motions, payload["coordinates"], strict=True):
        assert motion.trajectory_path.is_file()
        assert motion.vector_path.is_file()
        np.testing.assert_allclose(
            motion.cartesian_vector_angstrom,
            motion.plus_coordinates_angstrom - motion.minus_coordinates_angstrom,
            atol=1.0e-15,
        )
        np.testing.assert_allclose(
            motion.plus_coordinates_angstrom - motion.reference_coordinates_angstrom,
            motion.reference_coordinates_angstrom - motion.minus_coordinates_angstrom,
            atol=1.0e-14,
        )
        assert motion.minus_residual_norm < 1.0e-10
        assert motion.plus_residual_norm < 1.0e-10
        assert record["cartesian_vector_norm_angstrom"] > 0.0
        assert record["conditioning_status"] in {"GOOD", "MODERATE", "ILL_CONDITIONED"}
        assert record["participation_ratio"] >= 1.0
        assert record["significant_atom_count"] >= 1
        assert record["maximum_atom_index"] in record["significant_atoms"]
        assert record["highlighted_atoms"]
        assert record["component_terms"]
        assert isinstance(record["locally_totally_symmetric"], bool)
        assert isinstance(record["globally_totally_symmetric"], bool)
        assert record["full_topology_checks"] >= 2
        assert motion.trajectory_path.read_text(encoding="utf-8").count("phase=") == 3

    report = result.coordinate_report.read_text(encoding="utf-8")
    assert "Human formula: A1Str001" in report
    assert "Cartesian Motion Diagnostics" in report


@pytest.mark.parametrize(
    ("filename", "target_rank", "required_families"),
    (
        ("pagodane.xyz", 114, {"STRETCH", "BEND", "CYCLIC_BEND"}),
        (
            "indane.xyz",
            51,
            {"STRETCH", "BEND", "BUTTERFLY", "CYCLIC_BEND", "RING_PUCKER_COMPONENT"},
        ),
    ),
)
def test_smith_publication_polycycles_close_and_pass_full_sonic_derivative_audit(
    tmp_path,
    filename,
    target_rank,
    required_families,
):
    source = PUBLICATION_FIXTURES / filename
    xyzin = tmp_path / f"{source.stem}.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=False,
        local_salc=True,
    )
    rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    audit = audit_gic_b_matrix_derivatives(definition)
    motions = write_sonic_diagnostics(xyzin, tmp_path / f"{source.stem}_sonic")
    manifest = json.loads(motions.manifest.read_text(encoding="utf-8"))

    from matrix_gui.owner_engines.motion_data import load_sonic_motion_collection

    viewer_collection = load_sonic_motion_collection(xyzin)
    natoms = len(read_enriched_xyz(xyzin).atoms)

    assert definition.rank == definition.target_rank == target_rank
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == target_rank
    assert required_families.issubset({gic.family for gic in definition.gics})
    assert audit.passed
    assert audit.max_abs_error < 1.0e-7
    assert required_families.issubset(set(audit.families))
    assert len(motions.motions) == len(definition.gics) == target_rank
    assert len(viewer_collection.motions) == target_rank
    assert manifest["coordinate_count"] == target_rank
    assert np.isfinite(manifest["normalized_b_condition_number"])
    ring_record_count = 0
    for motion, record, display_motion in zip(
        motions.motions,
        manifest["coordinates"],
        viewer_collection.motions,
        strict=True,
    ):
        assert motion.status in {"CONSTANT_B", "CONSTANT_B_REDUCED_STEP"}
        assert motion.connectivity_preserved
        assert motion.orientation_preserved
        assert motion.minimum_alignment_determinant == pytest.approx(1.0, abs=1.0e-10)
        assert motion.max_atom_displacement_angstrom <= 0.10
        assert motion.max_bond_relative_change < 0.15
        assert max(motion.minus_residual_norm, motion.plus_residual_norm) < 1.0e-9
        np.testing.assert_allclose(
            motion.plus_coordinates_angstrom - motion.reference_coordinates_angstrom,
            motion.reference_coordinates_angstrom - motion.minus_coordinates_angstrom,
            atol=1.0e-14,
        )
        assert len(motion.trajectory_path.read_text(encoding="utf-8").splitlines()) == (
            3 * (natoms + 2)
        )
        assert len(motion.vector_path.read_text(encoding="utf-8").splitlines()) == (natoms + 1)
        assert motion.significant_atom_count >= 1
        assert motion.participation_ratio >= 1.0
        assert motion.highlighted_atoms
        assert display_motion.highlighted_atoms
        if record["ring_atoms"]:
            ring_record_count += 1
            assert len(record["ring_atoms"]) >= 3
            assert display_motion.ring_atoms == tuple(atom - 1 for atom in record["ring_atoms"])
    assert ring_record_count > 0


def test_smith_pagodane_d2h_preserves_families_and_complete_irrep_counts(tmp_path):
    source = PUBLICATION_FIXTURES / "pagodane.xyz"
    xyzin = tmp_path / "pagodane.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        local_salc=True,
    )
    matrix = build_gic_b_matrix(definition)

    assert definition.point_group == "D2h"
    assert definition.rank == definition.target_rank == 114
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.status == "APPLIED"
    assert Counter(gic.family for gic in definition.gics) == Counter(
        {"STRETCH": 50, "BEND": 40, "BUTTERFLY": 16, "CYCLIC_BEND": 8}
    )
    assert Counter(gic.irrep for gic in definition.gics) == Counter(
        {
            "Ag": 18,
            "Au": 12,
            "B1g": 14,
            "B1u": 14,
            "B2g": 13,
            "B2u": 15,
            "B3g": 12,
            "B3u": 16,
        }
    )
    assert np.linalg.matrix_rank(np.asarray(matrix.rows), tol=1.0e-8) == 114
    assert all(
        group.signature.startswith("CARTESIAN_BROWS_OPS=")
        for group in definition.symmetry_diagnostics.groups
    )

    _validate_cartesian_irrep_b_covariance(
        definition.gics,
        primitive_by_id={primitive.identifier: primitive for primitive in definition.primitives},
        point_group=definition.point_group,
        reference_coordinates_angstrom=np.asarray(
            definition.reference_coordinates_angstrom,
            dtype=float,
        ),
        operations=_symmetry_operations(xyzin.read_text(encoding="utf-8").splitlines()),
    )


def test_smith_mass_weighted_constant_b_motion_is_a_distinct_right_inverse(tmp_path):
    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)
    euclidean = write_sonic_diagnostics(xyzin, tmp_path / "euclidean")
    mass_weighted = write_sonic_diagnostics(
        xyzin,
        tmp_path / "mass_weighted",
        cartesian_metric="mass-weighted",
    )
    payload = json.loads(mass_weighted.manifest.read_text(encoding="utf-8"))

    assert payload["cartesian_metric"] == "mass-weighted"
    assert payload["mass_source_requested"] == "auto"
    assert payload["mass_source_resolved"] == "average"
    assert len(payload["masses_amu"]) == 3
    assert all(motion.cartesian_metric == "mass-weighted" for motion in mass_weighted.motions)
    assert (
        max(
            np.linalg.norm(left.plus_coordinates_angstrom - right.plus_coordinates_angstrom)
            for left, right in zip(euclidean.motions, mass_weighted.motions, strict=True)
        )
        > 1.0e-5
    )
    assert all(
        max(motion.minus_residual_norm, motion.plus_residual_norm) < 1.0e-10
        for motion in mass_weighted.motions
    )


def test_smith_diagnostics_v2_schema_and_v1_reader_compatibility(tmp_path):
    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)
    result = write_sonic_diagnostics(xyzin, coordinate_indices=(1,))
    payload = load_sonic_diagnostics_manifest(result.manifest)

    assert sonic_diagnostics_schema_path().is_file()
    validate_sonic_diagnostics_payload(payload)
    legacy = dict(payload)
    legacy["schema"] = "matrix.smith.sonic_diagnostics.v1"
    for field in (
        "mass_source_requested",
        "mass_source_resolved",
        "mass_source_detail",
        "masses_amu",
        "isotope_mass_numbers",
        "topology_validation",
        "full_topology_check_count",
    ):
        legacy.pop(field)
    validate_sonic_diagnostics_payload(legacy, allow_v1=True)
    with pytest.raises(ValueError, match="coordinate_count"):
        validate_sonic_diagnostics_payload({**payload, "coordinate_count": 99})


def test_smith_mass_provenance_supports_hessian_and_named_isotopologue(tmp_path):
    from matrix_chem import (
        XyzinIsotopologueRecord,
        write_xyzin_isotopologue_records,
    )
    from matrix_qm import CartesianHessianSection, write_cartesian_hessian_section

    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
    )
    geometry = read_enriched_xyz(xyzin)
    write_xyzin_isotopologue_records(
        xyzin,
        (XyzinIsotopologueRecord(label="D2O", substitutions={1: 2, 3: 2}),),
    )
    isotopic = write_sonic_diagnostics(
        xyzin,
        tmp_path / "isotopic",
        cartesian_metric="mass-weighted",
        mass_source="isotopologue",
        isotopologue_label="D2O",
        coordinate_indices=(1,),
    )
    isotopic_payload = load_sonic_diagnostics_manifest(isotopic.manifest)
    assert isotopic_payload["mass_source_resolved"] == "isotopologue"
    assert isotopic_payload["isotope_mass_numbers"] == [2, 16, 2]

    write_cartesian_hessian_section(
        xyzin,
        CartesianHessianSection(
            atomic_numbers=(1, 8, 1),
            cartesian_coordinates_bohr=np.asarray(geometry.coordinates_angstrom),
            masses_amu=(17.0, 3.0, 4.0),
            cartesian_hessian=np.eye(3 * geometry.natoms),
            source="unit-test",
        ),
    )
    hessian = write_sonic_diagnostics(
        xyzin,
        tmp_path / "hessian",
        cartesian_metric="mass-weighted",
        mass_source="auto",
        coordinate_indices=(1,),
    )
    hessian_payload = load_sonic_diagnostics_manifest(hessian.manifest)
    assert hessian_payload["mass_source_resolved"] == "hessian"
    assert hessian_payload["masses_amu"] == [17.0, 3.0, 4.0]
    assert hessian_payload["coordinate_count"] == 1
    assert len(definition.gics) == 3


def test_smith_motion_evaluates_one_sonic_and_counts_full_topology_checks(
    tmp_path,
    monkeypatch,
):
    import matrix_smith.sonic_diagnostics as diagnostics_module

    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    geometry = read_enriched_xyz(xyzin)
    all_values = evaluate_gic_values(
        definition,
        coordinates_angstrom=geometry.coordinates_angstrom,
    )
    for index in range(len(definition.gics)):
        assert evaluate_gic_value(
            definition,
            index,
            coordinates_angstrom=geometry.coordinates_angstrom,
        ) == pytest.approx(all_values[index])

    calls = 0
    original = diagnostics_module._topology_signature

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(diagnostics_module, "_topology_signature", counted)
    result = write_sonic_diagnostics(xyzin, tmp_path / "counted")
    payload = load_sonic_diagnostics_manifest(result.manifest)
    assert calls == payload["full_topology_check_count"]
    assert calls >= 2 * len(definition.gics)


def test_smith_parallel_oracle_perceptions_match_serial_contract(tmp_path):
    if available_topology_workers() < 2:
        pytest.skip("parallel ORACLE perception test needs two available processors")

    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)

    serial = write_sonic_diagnostics(xyzin, tmp_path / "serial", topology_workers=1)
    parallel = write_sonic_diagnostics(xyzin, tmp_path / "parallel", topology_workers=2)
    serial_payload = load_sonic_diagnostics_manifest(serial.manifest)
    parallel_payload = load_sonic_diagnostics_manifest(parallel.manifest)

    assert parallel_payload["topology_workers_requested"] == 2
    assert parallel_payload["topology_workers_used"] == 2
    assert parallel_payload["topology_parallel_backend"] == "PROCESS_POOL"
    assert (
        parallel_payload["full_topology_check_count"] == serial_payload["full_topology_check_count"]
    )
    assert [record["identifier"] for record in parallel_payload["coordinates"]] == [
        record["identifier"] for record in serial_payload["coordinates"]
    ]
    for serial_motion, parallel_motion in zip(
        serial.motions,
        parallel.motions,
        strict=True,
    ):
        assert parallel_motion.status == serial_motion.status
        assert parallel_motion.step == serial_motion.step
        assert parallel_motion.full_topology_checks == serial_motion.full_topology_checks
        np.testing.assert_array_equal(
            parallel_motion.cartesian_vector_angstrom,
            serial_motion.cartesian_vector_angstrom,
        )


def test_smith_topology_worker_contract_rejects_negative_counts(tmp_path):
    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)

    with pytest.raises(ValueError, match="workers must be zero or positive"):
        write_sonic_diagnostics(xyzin, topology_workers=-1)


def test_smith_auto_worker_policy_avoids_small_process_pools():
    assert recommended_topology_workers(0) == 1
    assert recommended_topology_workers(8) == 1
    assert recommended_topology_workers(9, start_method="spawn") == 1
    assert recommended_topology_workers(114, start_method="forkserver") == 1
    assert recommended_topology_workers(9, start_method="fork") == min(
        2, available_topology_workers()
    )
    assert recommended_topology_workers(114, start_method="fork") == min(
        8, available_topology_workers()
    )


def test_smith_topology_cache_supports_partial_restart_and_cache_only_run(
    tmp_path,
    monkeypatch,
):
    import matrix_smith.sonic_diagnostics as diagnostics_module

    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"
    output = tmp_path / "restartable"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)

    first = write_sonic_diagnostics(xyzin, output, coordinate_indices=(1,))
    first_payload = load_sonic_diagnostics_manifest(first.manifest)
    assert first_payload["topology_cache_hits"] == 0
    assert first_payload["topology_cache_misses"] == 1
    assert (output / "oracle_perception_cache.json").is_file()
    assert not (output / ".oracle_perception_cache.json.tmp").exists()

    calls = 0
    original = diagnostics_module._topology_signature

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(diagnostics_module, "_topology_signature", counted)
    resumed = write_sonic_diagnostics(xyzin, output, coordinate_indices=(1, 2))
    resumed_payload = load_sonic_diagnostics_manifest(resumed.manifest)
    assert resumed_payload["topology_cache_hits"] == 1
    assert resumed_payload["topology_cache_misses"] == 1
    assert resumed_payload["topology_checks_reused"] >= 2
    assert resumed_payload["topology_checks_executed"] == calls >= 2

    def forbidden(*_args, **_kwargs):
        raise AssertionError("a cache-only restart must not rerun ORACLE")

    monkeypatch.setattr(diagnostics_module, "_topology_signature", forbidden)
    cached = write_sonic_diagnostics(xyzin, output, coordinate_indices=(1, 2))
    cached_payload = load_sonic_diagnostics_manifest(cached.manifest)
    assert cached_payload["topology_cache_hits"] == 2
    assert cached_payload["topology_cache_misses"] == 0
    assert cached_payload["topology_workers_used"] == 0
    assert cached_payload["topology_parallel_backend"] == "CACHE_ONLY"
    assert cached_payload["topology_checks_executed"] == 0


def test_smith_topology_progress_and_frame_specific_error_diagnostics(
    tmp_path,
    monkeypatch,
):
    import matrix_smith.sonic_diagnostics as diagnostics_module

    source = _test_molecule_path("h2ocart.inp")
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)
    progress: list[tuple[int, int, str]] = []
    write_sonic_diagnostics(
        xyzin,
        tmp_path / "progress",
        topology_workers=1,
        progress_callback=lambda current, total, detail: progress.append((current, total, detail)),
    )
    assert [item[0] for item in progress] == [1, 2, 3]
    assert all(item[1] == 3 for item in progress)

    def broken(*_args, **_kwargs):
        raise RuntimeError("synthetic perception failure")

    monkeypatch.setattr(diagnostics_module, "_topology_signature", broken)
    with pytest.raises(RuntimeError, match=r"SONIC 1, frame -Delta, attempt 1"):
        write_sonic_diagnostics(
            xyzin,
            tmp_path / "broken",
            coordinate_indices=(1,),
            topology_workers=1,
            use_topology_cache=False,
        )


def test_fragment_sonic_uses_natural_contact_chart_for_pyramidal_ammonia(tmp_path):
    source = tmp_path / "ammonia_water.xyz"
    source.write_text(
        """7
ammonia-water pyramidal-center conditioning
N -1.460175 -0.014174 0.000000
H -1.920739 -0.399867 -0.813129
H -1.920739 -0.399867 0.813129
H -1.647462 0.979788 0.000000
O 1.475088 0.057733 0.000000
H 1.851180 -0.821644 0.000000
H 0.515226 -0.077727 0.000000
""",
        encoding="utf-8",
    )
    xyzin = tmp_path / "ammonia_water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=False)
    selected_ids = {
        primitive_id
        for gic in definition.gics
        for primitive_id, _coefficient in (gic.coefficients or ((gic.primitive_id, 1.0),))
    }
    selected = [
        primitive for primitive in definition.primitives if primitive.identifier in selected_ids
    ]

    assert definition.fragment_mode == "PSEUDO_BONDS"
    assert definition.pseudo_bonds == ((1, 7),)
    assert any(gic.family == "PSEUDO_BOND_DISTANCE" for gic in definition.gics)
    assert any(
        primitive.family in {"PSEUDO_BOND_BEND", "PSEUDO_BOND_TORSION"} for primitive in selected
    )
    assert any(primitive.function in {"FROT", "FTRANS"} for primitive in selected)


def test_gicforge_atlas_uses_classified_contact_without_fragment_pose(tmp_path):
    source = tmp_path / "formic_acid_water.xyz"
    source.write_text(
        "\n".join(
            [
                "8",
                "formic acid-water non-covalent probe",
                "6    -1.171727   -0.018999   -0.001370",
                "1    -2.256869    0.130369   -0.015107",
                "8    -0.651376   -1.113045    0.004964",
                "8    -0.533544    1.143228    0.007603",
                "1     0.435203    0.960633    0.019343",
                "8     1.930145   -0.025976   -0.052269",
                "1     2.594643   -0.128917    0.633345",
                "1     1.351317   -0.802634    0.008831",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "formic_acid_water.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin)
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    rows = np.asarray(matrix.rows, dtype=float)
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")

    assert definition.fragment_mode == "PSEUDO_BONDS"
    assert definition.pseudo_bonds == ((5, 6),)
    assert definition.pseudo_bond_kinds == ("HYDROGEN_BOND",)
    assert definition.target_rank == 18
    assert definition.rank == 18
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == 18
    gic_families = {gic.family for gic in definition.gics}
    assert {"STRETCH", "PSEUDO_BOND_DISTANCE"}.issubset(gic_families)
    assert gic_families & {"FRAG_DISTANCE", "PSEUDO_BOND_BEND", "PSEUDO_BOND_TORSION"}
    assert sum(gic.family in {
        "PSEUDO_BOND_DISTANCE", "FRAG_DISTANCE", "PSEUDO_BOND_BEND",
        "PSEUDO_BOND_TORSION", "FRAG_TRANSLATION", "FRAG_ORIENTATION",
    } for gic in definition.gics) == 6
    assert any(
        primitive.family == "PSEUDO_BOND_DISTANCE" and primitive.atoms == (5, 6)
        for primitive in definition.primitives
    )
    assert not any(
        primitive.family == "STRETCH" and primitive.atoms in definition.pseudo_bonds
        for primitive in definition.primitives
    )
    assert not any(
        primitive.family.startswith("PSEUDO_CYCLE") for primitive in definition.primitives
    )
    assert all(
        primitive.function == "RPCB" and primitive.refs
        for primitive in definition.primitives
        if primitive.family == "PSEUDO_CYCLE_BEND"
    )
    assert all(
        primitive.function == "RPCK" and primitive.refs
        for primitive in definition.primitives
        if primitive.family == "PSEUDO_CYCLE_TORSION"
    )
    assert "FRAGMENT_MODE PSEUDO_BONDS" in gic
    assert "PSEUDO_BOND_COUNT 1" in gic
    assert "[PSEUDO_BONDS]" in gic
    assert "1 5 6 KIND=HYDROGEN_BOND" in gic
    report_lines = gic_report_from_xyzin(xyzin)
    assert "Mode: PSEUDO_BONDS" in report_lines
    assert "Pseudo-bonds: 5-6:HYDROGEN_BOND" in report_lines


def test_pseudobond_does_not_augment_valence_angle_graph(tmp_path):
    source = tmp_path / "water_dimer.xyz"
    source.write_text(
        "\n".join(
            [
                "6",
                "near-linear water dimer hydrogen bond",
                "O -1.29843366 -0.02829720  0.09484283",
                "H -1.89045639 -0.47633517 -0.50930087",
                "H -1.36840894  0.89645453 -0.14216302",
                "O  1.44453123 -0.10433901  0.00057088",
                "H  0.49141671 -0.19269170 -0.00003229",
                "H  1.59866811  0.83366202 -0.11181348",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water_dimer.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)

    definition = write_gicforge_build_sections(xyzin)

    matching = [primitive for primitive in definition.primitives if primitive.atoms == (1, 5, 4)]
    assert definition.pseudo_bonds == ((1, 5),)
    assert {primitive.family for primitive in matching} <= {"PSEUDO_BOND_BEND"}
    assert any(gic.family == "PSEUDO_BOND_DISTANCE" for gic in definition.gics)
    assert any(
        gic.family in {"FRAG_TRANSLATION", "FRAG_ORIENTATION"} for gic in definition.gics
    )
    torsions = {
        primitive.atoms for primitive in definition.primitives if primitive.family == "TORSION"
    }
    assert (2, 1, 5, 4) not in torsions
    assert (1, 5, 4, 6) not in torsions
    assert torsions.issubset({(2, 1, 4, 6), (3, 1, 4, 6)})

    repeated = tmp_path / "water_dimer_repeated.xyzin"
    preprocess_to_enriched_xyz(source, repeated)
    write_validation_section(repeated)
    write_fragment_build_section(repeated)
    repeated_definition = write_gicforge_build_sections(repeated)
    repeated_matrix = build_gic_b_matrix_from_xyzin(repeated)
    assert repeated_definition.pseudo_bonds == definition.pseudo_bonds
    assert repeated_definition.pseudo_bond_kinds == definition.pseudo_bond_kinds
    assert tuple(gic.gaussian_expression for gic in repeated_definition.gics) == tuple(
        gic.gaussian_expression for gic in definition.gics
    )
    assert np.asarray(repeated_matrix.rows) == pytest.approx(
        np.asarray(build_gic_b_matrix_from_xyzin(xyzin).rows), abs=1.0e-13
    )


def test_water_dimer_cs_sonics_are_operation_projected(tmp_path):
    source = (
        Path(__file__).resolve().parents[1]
        / "packages/matrix-oracle/src/matrix_oracle/data/examples/water_dimer.xyz"
    )
    xyzin = tmp_path / "water_dimer.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)

    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
    )

    assert definition.point_group == "Cs"
    assert Counter(gic.irrep for gic in definition.gics) == Counter({"A'": 8, "A''": 4})
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"


def test_relaxed_cs_pseudobond_projection_is_scale_stable(tmp_path):
    source = tmp_path / "relaxed_water_dimer.xyz"
    source.write_text(
        "\n".join(
            [
                "6",
                "relaxed Cs water dimer with weak projected linear-bend component",
                "O  0.00000002125548  0.10152603946149  1.42008845147635",
                "H  0.77265423811325 -0.40620118575044  1.67873281260107",
                "H -0.77265424558715 -0.40620111970300  1.67873279797891",
                "O  0.00000000756948 -0.08175504958882 -1.40862236735701",
                "H -0.00000003107156  0.77977447968267 -1.82888362564472",
                "H  0.00000000972050  0.08509754589810 -0.45387187905459",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "relaxed_water_dimer.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)

    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
    )

    assert definition.point_group == "Cs"
    assert definition.rank == definition.target_rank == 12
    assert Counter(gic.irrep for gic in definition.gics) == Counter({"A'": 8, "A''": 4})
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"


def test_covalent_linear_sequence_uses_same_threshold_and_excludes_singular_dihedrals(tmp_path):
    source = tmp_path / "linear_chain.xyz"
    source.write_text(
        "\n".join(
            [
                "6",
                "branched ends around a linear covalent sequence",
                "C -1.20  0.00  0.00",
                "C  0.00  0.00  0.00",
                "C  1.20  0.00  0.00",
                "H -1.20  1.00  0.00",
                "H  1.20  1.00  0.00",
                "H  1.20  0.00  1.00",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "linear_chain.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin)

    assert {
        (primitive.function, primitive.mode)
        for primitive in definition.primitives
        if primitive.atoms == (1, 2, 3)
    } == {("L", -1), ("L", -2)}
    torsions = {primitive.atoms for primitive in definition.primitives if primitive.function == "D"}
    assert all(
        _angle_key not in {(1, 2, 3), (3, 2, 1)}
        for torsion in torsions
        for _angle_key in (torsion[:3], torsion[1:])
    )
    assert torsions & {(4, 1, 3, 5), (4, 1, 3, 6)}
    matrix = build_gic_b_matrix(definition)
    assert np.linalg.matrix_rank(np.asarray(matrix.rows), tol=1.0e-8) == definition.target_rank


def test_gicforge_noncovalent_probe_is_deterministically_atlas_driven(tmp_path):
    xyz = "\n".join(
        [
            "8",
            "formic acid-water non-covalent probe",
            "6    -1.171727   -0.018999   -0.001370",
            "1    -2.256869    0.130369   -0.015107",
            "8    -0.651376   -1.113045    0.004964",
            "8    -0.533544    1.143228    0.007603",
            "1     0.435203    0.960633    0.019343",
            "8     1.930145   -0.025976   -0.052269",
            "1     2.594643   -0.128917    0.633345",
            "1     1.351317   -0.802634    0.008831",
        ]
    )
    results = {}

    for label in ("first", "repeat"):
        source = tmp_path / f"{label}.xyz"
        xyzin = tmp_path / f"{label}.xyzin"
        source.write_text(xyz + "\n", encoding="utf-8")
        preprocess_to_enriched_xyz(source, xyzin)
        write_validation_section(xyzin)
        write_fragment_build_section(xyzin)
        definition = write_gicforge_build_sections(xyzin)
        matrix = build_gic_b_matrix_from_xyzin(xyzin)
        rows = np.asarray(matrix.rows, dtype=float)
        results[label] = definition

        assert definition.target_rank == 18
        assert definition.rank == 18
        assert np.linalg.matrix_rank(rows, tol=1.0e-8) == 18

    fragment_definition = results["first"]
    fragment_families = {gic.family for gic in fragment_definition.gics}
    assert fragment_definition.fragment_mode == "PSEUDO_BONDS"
    assert fragment_definition.pseudo_bonds == ((5, 6),)
    assert "PSEUDO_BOND_DISTANCE" in fragment_families
    assert fragment_families & {
        "FRAG_DISTANCE",
        "PSEUDO_BOND_BEND",
        "PSEUDO_BOND_TORSION",
    }
    assert sum(gic.family in {
        "PSEUDO_BOND_DISTANCE", "FRAG_DISTANCE", "PSEUDO_BOND_BEND",
        "PSEUDO_BOND_TORSION", "FRAG_TRANSLATION", "FRAG_ORIENTATION",
    } for gic in fragment_definition.gics) == 6
    assert sonic_definition_identity_sha256(results["first"]) == sonic_definition_identity_sha256(
        results["repeat"]
    )


def test_gicforge_atlas_keeps_only_open_bifurcated_hbond(tmp_path):
    source = tmp_path / "formamide_water.xyz"
    source.write_text(
        "\n".join(
            [
                "9",
                "formamide-water bifurcated probe",
                "N       -0.700127      -1.128742      -0.015445",
                "H       -1.321756      -1.912711       0.014357",
                "H        0.301187      -1.264892      -0.043617",
                "C       -1.189037       0.122238       0.008679",
                "H       -2.285085       0.166223       0.042991",
                "O       -0.510300       1.136274      -0.006758",
                "O        1.970971      -0.100951       0.043015",
                "H        2.709891       0.208354      -0.479510",
                "H        1.299330       0.599360       0.001634",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "formamide_water.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin)
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")

    assert definition.fragment_mode == "PSEUDO_BONDS"
    assert definition.pseudo_bonds == ((6, 9),)
    assert definition.pseudo_bond_kinds == ("HYDROGEN_BOND",)
    assert not any(gic.family.startswith("PSEUDO_CYCLE") for gic in definition.gics)
    assert "PSEUDO_BOND_COUNT 1" in gic
    assert "1 6 9 KIND=HYDROGEN_BOND" in gic


def test_gicforge_pseudo_bond_mode_handles_glycine_contact_fixtures(tmp_path):
    systems = {
        "glycine_I": (
            [
                "C -0.768058 -0.744960 0.000000",
                "N -2.003394 0.006849 -0.000000",
                "H -2.035495 0.617509 -0.807580",
                "C 0.500998 0.087190 -0.000000",
                "O 0.552240 1.291109 -0.000000",
                "O 1.601457 -0.698022 0.000000",
                "H 2.366332 -0.106134 0.000000",
                "H -0.730192 -1.402411 -0.872200",
                "H -0.730192 -1.402411 0.872200",
                "H -2.035495 0.617509 0.807580",
            ],
            1,
        ),
        "glycine_II": (
            [
                "C -0.605409 0.048618 0.008294",
                "O -0.466207 -1.283076 0.040998",
                "O -1.672626 0.597583 -0.065929",
                "H 0.498731 -1.438884 0.086538",
                "C 0.713796 0.816690 0.100999",
                "N 1.864651 -0.072827 -0.071081",
                "H 0.738859 1.262069 1.097259",
                "H 0.667972 1.637619 -0.617124",
                "H 2.630486 0.180667 0.537016",
                "H 2.210109 -0.053398 -1.021716",
            ],
            2,
        ),
    }

    for name, (atom_lines, expected_contacts) in systems.items():
        source = tmp_path / f"{name}.xyz"
        xyzin = tmp_path / f"{name}.xyzin"
        source.write_text(
            "\n".join([str(len(atom_lines)), name, *atom_lines]) + "\n",
            encoding="utf-8",
        )
        preprocess_to_enriched_xyz(source, xyzin)
        write_validation_section(xyzin)
        definition = write_gicforge_build_sections(xyzin)
        matrix = build_gic_b_matrix_from_xyzin(xyzin)

        if name in {"glycine_I", "glycine_II"}:
            # Ordinary intramolecular H-bonds belong to ORACLE's charge
            # response, not to SONIC, because they would create artificial
            # cycles.  Only central proton bridges are promoted.
            assert definition.fragment_mode == "NONE"
            assert definition.pseudo_bonds == ()
            continue
        assert definition.fragment_mode == "PSEUDO_BONDS"
        assert len(definition.pseudo_bonds) == expected_contacts
        assert definition.rank == definition.target_rank == 24
        assert np.linalg.matrix_rank(np.asarray(matrix.rows), tol=1.0e-8) == 24


def test_gicforge_symmetrizes_pseudo_bond_interfragment_coordinates(tmp_path):
    source = tmp_path / "formic_acid_water.xyz"
    source.write_text(
        "\n".join(
            [
                "8",
                "formic acid-water non-covalent probe",
                "6    -1.171727   -0.018999   -0.001370",
                "1    -2.256869    0.130369   -0.015107",
                "8    -0.651376   -1.113045    0.004964",
                "8    -0.533544    1.143228    0.007603",
                "1     0.435203    0.960633    0.019343",
                "8     1.930145   -0.025976   -0.052269",
                "1     2.594643   -0.128917    0.633345",
                "1     1.351317   -0.802634    0.008831",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "formic_acid_water.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")

    assert definition.symmetrize is True
    assert definition.fragment_mode == "PSEUDO_BONDS"
    assert definition.pseudo_bonds == ((5, 6),)
    assert definition.symmetry_diagnostics is not None
    assert not any(gic.family.startswith("PSEUDO_CYCLE") for gic in definition.gics)
    assert definition.symmetry_diagnostics.policy == "ORACLE_TYPE_BLOCK_SUM_AND_DIFFERENCE"
    rows = np.asarray(matrix.rows, dtype=float)
    assert np.linalg.cond(rows) < 60.0
    assert all(
        sum(float(coefficient) ** 2 for _primitive, coefficient in gic.coefficients)
        == pytest.approx(1.0, abs=1.0e-12)
        for gic in definition.gics
        if gic.family == "TORSION"
    )
    assert "TOTAL_SYMMETRIC_IRREP A" in gic
    assert any(name.startswith("A") for name in total_symmetric_gic_names(definition))
    assert len(matrix.rows) == definition.rank


def test_gicforge_symmetrizes_hcooh_nh3_minimum_contact_chart_as_cs(tmp_path):
    source = tmp_path / "hcooh_nh3.xyz"
    source.write_text(
        "\n".join(
            [
                "9",
                "HCOOH--NH3 Cs non-covalent probe",
                "1  2.259057 1.251445  0.814639",
                "1  2.259057 1.251445 -0.814639",
                "1  1.803014 -0.092345 0.000000",
                "7  1.760374 0.920924 0.000000",
                "6 -1.127166 -0.587218 0.000000",
                "1 -2.186981 -0.860473 0.000000",
                "8 -0.976020 0.726058 0.000000",
                "1  0.000000 0.929044 0.000000",
                "8 -0.235701 -1.401342 0.000000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "hcooh_nh3.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")

    assert definition.fragment_mode == "PSEUDO_BONDS"
    assert definition.point_group == "Cs"
    # The physical H-bond alone produces the exact 21-dimensional chart;
    # no nonphysical cycle closure is admitted once the complete chart rank is
    # evaluated.
    assert definition.rank == definition.target_rank == len(definition.gics) == 21
    from matrix_chem import read_oracle_coordinate_atlas_contract
    atlas = read_oracle_coordinate_atlas_contract(xyzin)
    contacts = tuple(item for item in atlas.interactions if item.pseudobond_policy == "REQUIRED")
    assert contacts and all(item.semantic_kind == "HYDROGEN_BOND" for item in contacts)
    assert definition.pseudo_bonds == tuple(
        tuple(sorted((int(item.endpoint_a[1]), int(item.endpoint_b[1])))) for item in contacts
    )
    assert definition.pseudo_bond_kinds == ("HYDROGEN_BOND",)
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert definition.symmetry_diagnostics.policy == "HOMOGENEOUS_TYPE_BLOCK_POINT_GROUP_PROJECTOR"
    assert not any(gic.name.startswith("ApTorsM") for gic in definition.gics)
    assert not any(
        primitive.family.startswith("PSEUDO_CYCLE") for primitive in definition.primitives
    )
    assert "TOTAL_SYMMETRIC_IRREP A'" in gic
    assert any(name.startswith("A") for name in total_symmetric_gic_names(definition))
    assert len(matrix.rows) == definition.rank


def test_gicforge_does_not_close_long_range_pseudo_cycle(tmp_path):
    source = tmp_path / "far_water_methane.xyz"
    source.write_text(
        "\n".join(
            [
                "8",
                "far non-covalent fragments",
                "O 0.0 0.0 0.0",
                "H 0.0 0.8 0.6",
                "H 0.0 -0.8 0.6",
                "C 8.0 0.0 0.0",
                "H 9.0 0.0 0.0",
                "H 8.0 1.0 0.0",
                "H 8.0 0.0 1.0",
                "H 8.0 -1.0 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "far_water_methane.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)

    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    assert definition.pseudo_bonds == ()
    assert definition.pseudo_bond_kinds == ()
    assert not any(primitive.family == "PSEUDO_CYCLE_BEND" for primitive in definition.primitives)
    assert not any(
        primitive.family == "PSEUDO_CYCLE_TORSION" for primitive in definition.primitives
    )


def test_gicforge_symmetrizes_special_fragment_coordinates(tmp_path):
    source = tmp_path / "dimer.xyz"
    source.write_text(
        "\n".join(
            [
                "6",
                "water dimer fragments",
                "O 0.00 0.00 0.00",
                "H 0.96 0.00 0.00",
                "H -0.24 0.93 0.00",
                "O 0.00 0.00 3.20",
                "H 0.96 0.00 3.20",
                "H -0.24 0.93 3.20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "dimer.xyzin"

    preprocess_to_enriched_xyz(
        source,
        xyzin,
        symmetry_thresholds=SymmetryThresholds(distance_angstrom=2.0e-3),
    )
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        fragment_mode="special-coordinates",
    )
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")

    assert definition.symmetry_diagnostics is not None
    special_groups = [
        group
        for group in definition.symmetry_diagnostics.groups
        if group.block.startswith("SPECIAL_")
    ]
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert {group.family for group in special_groups} == {
        "FRAG_DISTANCE",
        "FRAG_TRANSLATION",
        "FRAG_ORIENTATION",
    }
    assert all(group.signature.startswith("CARTESIAN_BROWS_OPS=") for group in special_groups)
    assert "TOTAL_SYMMETRIC_IRREP A1" in gic
    assert Counter(item.family for item in definition.gics)["FRAG_TRANSLATION"] == 2
    assert Counter(item.family for item in definition.gics)["FRAG_DISTANCE"] == 1
    assert Counter(item.family for item in definition.gics)["FRAG_ORIENTATION"] == 3
    assert len(matrix.rows) == definition.rank


@pytest.mark.parametrize(
    ("case_name", "source_text", "target_rank", "fragment_pose_count"),
    (
        (
            "formic_acid_ammonia",
            """9
PCS4 formic-acid-ammonia geometry from microsolvation
H 2.259057 1.251445 0.814639
H 2.259057 1.251445 -0.814639
H 1.803014 -0.092345 0.000000
N 1.760374 0.920924 0.000000
C -1.127166 -0.587218 0.000000
H -2.186981 -0.860473 0.000000
O -0.976020 0.726058 0.000000
H 0.000000 0.929044 0.000000
O -0.235701 -1.401342 0.000000
""",
            21,
            3,
        ),
        (
            "ammonia_water",
            """7
PCS4 ammonia-water geometry from microsolvation
N -1.460175 -0.014174 0.000000
H -1.920739 -0.399867 -0.813129
H -1.920739 -0.399867 0.813129
H -1.647462 0.979788 0.000000
O 1.475088 0.057733 0.000000
H 1.851180 -0.821644 0.000000
H 0.515226 -0.077727 0.000000
""",
            15,
            3,
        ),
        (
            "formic_acid_ammonia_water",
            """12
HCOOH--NH3--H2O complex 3, L4 geometry
H 2.112352 1.514203 0.812973
H 2.112352 1.514203 -0.812973
H 1.909693 0.107986 0.000000
N 1.678009 1.098172 0.000000
H 0.000000 1.230996 0.000000
C -1.686995 0.286235 0.000000
H -2.763470 0.482832 0.000000
O -0.998831 1.400113 0.000000
O -1.242414 -0.841749 0.000000
O 1.382404 -1.797991 0.000000
H 0.436040 -1.585574 0.000000
H 1.439666 -2.752242 0.000000
""",
            30,
            6,
        ),
    ),
)
def test_gicforge_cs_fragment_projector_preserves_family_quotas_and_rank(
    tmp_path,
    case_name,
    source_text,
    target_rank,
    fragment_pose_count,
):
    source = tmp_path / f"{case_name}.xyz"
    source.write_text(source_text, encoding="utf-8")
    definitions = {}
    for label, symmetrize in (("native", False), ("symmetrized", True)):
        xyzin = tmp_path / f"{case_name}_{label}.xyzin"
        preprocess_to_enriched_xyz(source, xyzin)
        write_validation_section(xyzin)
        write_fragment_build_section(xyzin)
        definitions[label] = write_gicforge_build_sections(
            xyzin,
            symmetrize=symmetrize,
        )

    native = definitions["native"]
    symmetrized = definitions["symmetrized"]
    rows = np.asarray(build_gic_b_matrix(symmetrized).rows, dtype=float)
    symmetrized_families = Counter(gic.family for gic in symmetrized.gics)

    assert native.point_group == symmetrized.point_group == "Cs"
    assert native.rank == symmetrized.rank == target_rank
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == target_rank
    assert (
        sum(
            symmetrized_families[family]
            for family in (
                "FRAG_DISTANCE",
                "FRAG_TRANSLATION",
                "FRAG_ORIENTATION",
                "PSEUDO_BOND_DISTANCE",
                "PSEUDO_BOND_BEND",
                "PSEUDO_BOND_TORSION",
            )
        )
        == 2 * fragment_pose_count
    )
    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.status in {
        "APPLIED",
        "APPLIED_PARTITION_QUOTA_RANK_REVEALING",
    }


@pytest.mark.parametrize(
    ("case_name", "source_text", "expected_group", "target_rank"),
    (
        (
            "stacked_water_dimer",
            """6
symmetric stacked water dimer
O 0.00 0.00 0.00
H 0.96 0.00 0.00
H -0.24 0.93 0.00
O 0.00 0.00 3.20
H 0.96 0.00 3.20
H -0.24 0.93 3.20
""",
            "C2v",
            12,
        ),
        (
            "ammonia_borane_fragments",
            """8
C3v ammonia and borane separated fragments
N 0.000000 0.000000 -1.600000
H 0.900000 0.000000 -1.950000
H -0.450000 0.779423 -1.950000
H -0.450000 -0.779423 -1.950000
B 0.000000 0.000000 1.600000
H 1.190000 0.000000 1.600000
H -0.595000 1.030570 1.600000
H -0.595000 -1.030570 1.600000
""",
            "C3v",
            18,
        ),
        (
            "inversion_related_ammonia_fragments",
            """8
Ci inversion-related ammonia fragments
N -0.300000 0.100000 -2.000000
H 0.600000 0.100000 -2.200000
H -0.500000 0.900000 -1.700000
H -0.600000 -0.400000 -1.300000
N 0.300000 -0.100000 2.000000
H -0.600000 -0.100000 2.200000
H 0.500000 -0.900000 1.700000
H 0.600000 0.400000 1.300000
""",
            "Ci",
            18,
        ),
    ),
)
def test_gicforge_fragment_projector_is_group_independent(
    tmp_path,
    case_name,
    source_text,
    expected_group,
    target_rank,
):
    source = tmp_path / f"{case_name}.xyz"
    source.write_text(source_text, encoding="utf-8")
    definitions = {}
    for label, symmetrize in (("native", False), ("symmetrized", True)):
        xyzin = tmp_path / f"{case_name}_{label}.xyzin"
        preprocess_to_enriched_xyz(
            source,
            xyzin,
            symmetry_thresholds=SymmetryThresholds(distance_angstrom=2.0e-3),
        )
        write_validation_section(xyzin)
        write_fragment_build_section(xyzin)
        definitions[label] = write_gicforge_build_sections(
            xyzin,
            symmetrize=symmetrize,
            fragment_mode="special-coordinates",
        )

    native = definitions["native"]
    symmetrized = definitions["symmetrized"]
    rows = np.asarray(build_gic_b_matrix(symmetrized).rows, dtype=float)

    assert native.point_group == symmetrized.point_group == expected_group
    assert native.rank == symmetrized.rank == target_rank
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == target_rank
    assert Counter(gic.family for gic in symmetrized.gics) == Counter(
        gic.family for gic in native.gics
    )
    assert (
        Counter(gic.family for gic in symmetrized.gics)["FRAG_TRANSLATION"]
        + Counter(gic.family for gic in symmetrized.gics)["FRAG_DISTANCE"]
        == 3
    )
    assert Counter(gic.family for gic in symmetrized.gics)["FRAG_ORIENTATION"] == 3
    assert all(gic.irrep != "UNASSIGNED" for gic in symmetrized.gics)
    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"


def test_gicforge_b_matrix_includes_fragment_coordinate_rows(tmp_path):
    from matrix_smith import (
        build_sparse_gic_and_primitive_b_matrices,
        build_sparse_gic_b_matrix,
    )

    source = tmp_path / "dimer.xyz"
    source.write_text(
        "\n".join(
            [
                "6",
                "water dimer fragments",
                "O 0.00 0.00 0.00",
                "H 0.96 0.00 0.00",
                "H -0.24 0.93 0.00",
                "O 0.00 0.00 3.20",
                "H 0.96 0.00 3.20",
                "H -0.24 0.93 3.20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "dimer.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, fragment_mode="special-coordinates")
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    sparse_matrix = build_sparse_gic_b_matrix(definition)
    paired_gics, paired_primitives = build_sparse_gic_and_primitive_b_matrices(definition)

    assert matrix.coordinate_labels == tuple(f"GIC{idx:03d}" for idx in range(1, 13))
    assert matrix.cartesian_columns[:6] == ("1:X", "1:Y", "1:Z", "2:X", "2:Y", "2:Z")
    assert len(matrix.rows) == 12
    assert len(matrix.rows[0]) == 18
    assert all(value == value for row in matrix.rows for value in row)
    np.testing.assert_allclose(
        sparse_matrix.to_dense(), np.asarray(matrix.rows), rtol=0.0, atol=1.0e-12
    )
    np.testing.assert_allclose(
        paired_gics.to_dense(), np.asarray(matrix.rows), rtol=0.0, atol=1.0e-12
    )
    assert paired_primitives.row_count == len(definition.primitives)
    assert paired_gics.structural_rank() == paired_gics.row_count

    translation_index = matrix.coordinate_names.index("FTrn0001")
    translation_row = np.asarray(matrix.rows[translation_index])
    translation_primitive = next(
        primitive for primitive in definition.primitives if primitive.name == "FTrn0001"
    )
    # FTRANS is expressed in the reference fragment's body frame.  Its row is
    # therefore not a hard-coded laboratory-axis average; certify the actual
    # derivative instead.
    translation_fd = _finite_difference_b_row(
        translation_primitive,
        np.asarray(definition.reference_coordinates_angstrom, dtype=float),
        step_angstrom=1.0e-6,
    )
    assert np.max(np.abs(translation_row - translation_fd)) < 1.0e-7

    lines = gic_b_matrix_lines(matrix)
    assert lines[0] == "SCHEMA oracle.gic.bmatrix.v1"
    assert "BACKEND oracle-native-analytic-bmatrix.v1" in lines
    assert "DERIVATIVE_MODE ANALYTIC" in lines
    assert "ROW_COUNT 12" in lines
    assert "COLUMN_COUNT 18" in lines
    translation_label = matrix.coordinate_labels[matrix.coordinate_names.index("FTrn0001")]
    assert any(
        line.startswith(f"{translation_label} NAME=FTrn0001 IRREP=UNASSIGNED VALUES=")
        for line in lines
    )

    coords = np.asarray(definition.reference_coordinates_angstrom, dtype=float)
    dense_rows = np.asarray(matrix.rows, dtype=float)
    rigid_modes = []
    for axis in range(3):
        mode = np.zeros_like(coords)
        mode[:, axis] = 1.0
        rigid_modes.append(mode.reshape(-1))
    centered = coords - np.mean(coords, axis=0)
    for axis in np.eye(3):
        rigid_modes.append(np.cross(centered, axis).reshape(-1))
    assert np.max(np.abs(dense_rows @ np.asarray(rigid_modes).T)) < 2.0e-12

    from matrix_chem import rotation_matrix_from_vector

    global_rotation = rotation_matrix_from_vector(np.asarray([0.43, -0.31, 0.27]))
    transformed_coords = coords @ global_rotation + np.asarray([2.7, -1.4, 0.8])
    transformed_values = evaluate_gic_values(definition, coordinates_angstrom=transformed_coords)
    reference_values = evaluate_gic_values(definition, coordinates_angstrom=coords)
    assert transformed_values == pytest.approx(reference_values, abs=3.0e-12)

    frot = next(primitive for primitive in definition.primitives if primitive.function == "FROT")
    analytic = _analytic_b_row(frot, coords)
    diagnostic_fd = _finite_difference_b_row(frot, coords, step_angstrom=1.0e-6)
    assert np.max(np.abs(analytic - diagnostic_fd)) < 1.0e-5

    # Frozen FROT values are exponential-map increments relative to the
    # reference frame, not differences of two absolute rotation vectors.
    angle = 0.45
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    displaced = coords.copy()
    center = np.mean(displaced[3:6], axis=0)
    displaced[3:6] = (displaced[3:6] - center) @ rotation + center
    displaced_matrix = build_gic_b_matrix(definition, coordinates_angstrom=displaced)
    frot_index = displaced_matrix.coordinate_names.index("FRot0001")
    finite_difference = np.zeros(displaced.size)
    step = 1.0e-6
    for column in range(displaced.size):
        plus = displaced.copy().reshape(-1)
        minus = displaced.copy().reshape(-1)
        plus[column] += step
        minus[column] -= step
        plus_value = evaluate_gic_values(
            definition, coordinates_angstrom=plus.reshape(displaced.shape)
        )[frot_index]
        minus_value = evaluate_gic_values(
            definition, coordinates_angstrom=minus.reshape(displaced.shape)
        )[frot_index]
        finite_difference[column] = (plus_value - minus_value) / (2.0 * step)
    assert (
        np.max(np.abs(np.asarray(displaced_matrix.rows[frot_index]) - finite_difference)) < 1.0e-5
    )

    atlas = FragmentRotationAtlas(definition)
    local_values = evaluate_gic_values(definition, coordinates_angstrom=displaced)
    before, _rows = atlas.transform(local_values, np.asarray(displaced_matrix.rows))
    atlas.rebase(local_values, displaced)
    rebased_values = evaluate_gic_values(
        definition,
        coordinates_angstrom=displaced,
        rotation_reference_coordinates=atlas.reference_coordinates,
    )
    after, _rows = atlas.transform(rebased_values, np.asarray(displaced_matrix.rows))
    frot_indices = [
        displaced_matrix.coordinate_names.index(f"FRot{mode:04d}") for mode in range(1, 4)
    ]
    assert np.allclose(before[frot_indices], after[frot_indices], atol=1.0e-10)

    def evaluate_for_backtransform(trial):
        values = evaluate_gic_values(definition, coordinates_angstrom=trial)
        rows = np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=trial).rows)
        return values, rows

    target = evaluate_gic_values(definition, coordinates_angstrom=coords)
    target[frot_indices[2]] += 1.6
    hybrid = hybrid_internal_coordinate_step(
        definition,
        coords,
        target,
        evaluate_for_backtransform,
    )
    assert hybrid.converged
    assert set(frot_indices) <= set(hybrid.finite_fragment_indices)
    assert hybrid.substeps == 1
    assert hybrid.values == pytest.approx(target, abs=2.0e-8)

    blocks = special_symmetry_source_blocks(definition)
    assert {block.block for block in blocks} >= {
        "SPECIAL_FRAGMENT_TRANSLATION",
        "SPECIAL_FRAGMENT_ORIENTATION",
    }

    report_lines = gic_report_from_xyzin(xyzin)
    assert "MATRIX SMITH/SONIC Report" in report_lines
    assert "Rank method: analytic_b_matrix_mgs_greedy" in report_lines
    assert any("SPECIAL_FRAGMENT_TRANSLATION" in line for line in report_lines)


def test_gicforge_parallel_benzene_fragments_have_full_reference_relative_rank(tmp_path):
    source = tmp_path / "benzene-dimer.xyz"
    source.write_text(
        "\n".join(
            [
                "24",
                "parallel-displaced pi-stacked benzene dimer",
                "C 1.39700000 0.00000000 0.00000000",
                "C 0.69850000 1.20983749 0.00000000",
                "C -0.69850000 1.20983749 0.00000000",
                "C -1.39700000 0.00000000 0.00000000",
                "C -0.69850000 -1.20983749 0.00000000",
                "C 0.69850000 -1.20983749 0.00000000",
                "H 2.48700000 0.00000000 0.00000000",
                "H 1.24350000 2.15120710 0.00000000",
                "H -1.24350000 2.15120710 0.00000000",
                "H -2.48700000 0.00000000 0.00000000",
                "H -1.24350000 -2.15120710 0.00000000",
                "H 1.24350000 -2.15120710 0.00000000",
                "C 2.70983749 0.69850000 3.50000000",
                "C 1.50000000 1.39700000 3.50000000",
                "C 0.29016251 0.69850000 3.50000000",
                "C 0.29016251 -0.69850000 3.50000000",
                "C 1.50000000 -1.39700000 3.50000000",
                "C 2.70983749 -0.69850000 3.50000000",
                "H 3.65120710 1.24350000 3.50000000",
                "H 1.50000000 2.48700000 3.50000000",
                "H -0.65120710 1.24350000 3.50000000",
                "H -0.65120710 -1.24350000 3.50000000",
                "H 1.50000000 -2.48700000 3.50000000",
                "H 3.65120710 -1.24350000 3.50000000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "benzene-dimer.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, fragment_mode="special-coordinates")
    matrix = build_gic_b_matrix_from_xyzin(xyzin)

    assert definition.target_rank == 66
    assert definition.rank == 66
    assert sum(item.family == "FRAG_ORIENTATION" for item in definition.gics) == 3
    assert np.linalg.matrix_rank(np.asarray(matrix.rows), tol=1.0e-8) == 66
    assert np.all(np.isfinite(np.asarray(matrix.rows)))

    coords = np.asarray(definition.reference_coordinates_angstrom, dtype=float)
    values = evaluate_gic_values(
        definition,
        coordinates_angstrom=coords,
        rotation_reference_coordinates=coords,
    )
    orientation_indices = [
        index
        for index, primitive in enumerate(definition.gics)
        if primitive.family == "FRAG_ORIENTATION"
    ]
    assert values[orientation_indices] == pytest.approx(0.0, abs=1.0e-12)


def test_gicforge_center_atom_distance_uses_analytic_b_and_gaussian_center():
    primitive = GICPrimitive(
        identifier="P001",
        name="CnAt0001",
        family="CENTER_ATOM_DISTANCE",
        function="CENTER_ATOM_DIST",
        atoms=(1, 2),
        ref_atoms=(3,),
        refs=("C001", "A3"),
    )
    coords = np.asarray(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
        ],
        dtype=float,
    )

    analytic = _analytic_b_row(primitive, coords)
    diagnostic_fd = _finite_difference_b_row(primitive, coords, step_angstrom=1.0e-6)
    assert np.max(np.abs(analytic - diagnostic_fd)) < 1.0e-8
    assert analytic[2] == pytest.approx(-0.5)
    assert analytic[5] == pytest.approx(-0.5)
    assert analytic[8] == pytest.approx(1.0)

    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coords),
        primitives=(primitive,),
        gics=(
            FrozenGIC(
                identifier="GIC001",
                name="CnAt0001",
                family="CENTER_ATOM_DISTANCE",
                irrep="A",
                primitive_id="P001",
                gaussian_expression="NONE",
                coefficients=(("P001", 1.0),),
            ),
        ),
    )
    gaussian_lines = gic_definition_section_lines(definition)
    assert "CxC001(Inactive)=(X(1)+X(2))/2" in gaussian_lines
    assert any(line.startswith("GIC001 = SQRT((CxC001-X(3))**2") for line in gaussian_lines)


def test_gicforge_rank_reduction_protects_special_coordinates():
    ordinary = GICPrimitive(
        identifier="P001",
        name="Str0001",
        family="STRETCH",
        function="R",
        atoms=(1, 2),
    )
    special = GICPrimitive(
        identifier="P002",
        name="CnAt0001",
        family="CENTER_ATOM_DISTANCE",
        function="CENTER_ATOM_DIST",
        atoms=(1,),
        ref_atoms=(2,),
        refs=("C001", "A2"),
    )
    coords = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=float,
    )

    selected, rank = _select_ranked_primitives(
        (ordinary, special),
        coords,
        target_rank=1,
        rank_tolerance=1.0e-7,
    )

    assert rank == 1
    assert selected == (special,)
    assert selected[0].reduction_class == "SPECIAL_PROTECTED"


def test_gicforge_symmetry_labels_use_point_group_irreps():
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{idx:03d}",
            name=f"Str{idx:04d}",
            family="STRETCH",
            function="R",
            atoms=(1, idx + 1),
        )
        for idx in range(1, 5)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C2v",
        symmetrize=False,
        target_rank=4,
        rank=4,
        candidate_count=4,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 5,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("O", "H", "H", "H", "H"),
    )

    assert [gic.irrep for gic in symmetrized.gics] == ["A1", "A2", "B1", "B2"]
    assert [gic.name for gic in symmetrized.gics] == [
        "A1StrS001",
        "A2StrD001",
        "B1StrD001",
        "B2StrD001",
    ]
    assert total_symmetric_gic_names(symmetrized) == ("A1StrS001",)


def test_c1_intermolecular_local_symmetry_never_mixes_covalent_components():
    primitive_atoms = ((1, 2), (1, 3), (4, 5), (4, 6))
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{idx:03d}",
            name=f"Str{idx:04d}",
            family="STRETCH",
            function="R",
            atoms=atoms,
        )
        for idx, atoms in enumerate(primitive_atoms, start=1)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=4,
        rank=4,
        candidate_count=4,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 6,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
        fragment_mode="PSEUDO_BONDS",
        pseudo_bonds=((2, 4),),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("O", "H", "H", "O", "H", "H"),
    )

    first_component = {"P001", "P002"}
    second_component = {"P003", "P004"}
    assert [gic.name for gic in symmetrized.gics] == [
        "AStrS001",
        "AStrD001",
        "AStrS002",
        "AStrD002",
    ]
    for gic in symmetrized.gics:
        sources = {primitive_id for primitive_id, _coefficient in gic.coefficients}
        assert sources <= first_component or sources <= second_component


def test_oracle_symmetry_detects_tetrahedral_operations():
    coords = _tetrahedral_methane_coordinates()
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(
            atoms=("C", "H", "H", "H", "H"),
            coordinates_angstrom=coords,
            comment="methane td",
        ),
        distance_tolerance=1.0e-5,
        inertia_tolerance=1.0e-5,
        max_rotation_order=6,
    )

    assert symmetry.point_group == "Td"
    assert len(symmetry.operations) == 24


def test_oracle_symmetry_detects_icosahedral_operations():
    vertices = _icosahedral_vertices()
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(
            atoms=tuple("B" for _ in range(len(vertices))),
            coordinates_angstrom=vertices,
            comment="icosahedron ih",
        ),
        distance_tolerance=1.0e-5,
        inertia_tolerance=1.0e-5,
        max_rotation_order=6,
    )

    assert symmetry.point_group == "Ih"
    assert len(symmetry.operations) == 120


@pytest.mark.parametrize(
    ("atoms", "coordinates", "expected_group", "expected_order"),
    (
        (("C", "H", "H", "H", "H"), _tetrahedral_methane_coordinates(), "Td", 24),
        (
            tuple("B" for _ in range(12)),
            _icosahedral_vertices(),
            "Ih",
            120,
        ),
    ),
)
def test_oracle_spherical_top_symmetry_is_covariant_under_rigid_orientation(
    atoms,
    coordinates,
    expected_group,
    expected_order,
):
    rotation = _rotation_matrix((1.0, 2.0, -0.5), 0.731)
    transformed = np.asarray(coordinates, dtype=float) @ rotation.T + np.asarray((2.3, -1.7, 0.4))
    geometry = MolecularGeometry(
        atoms=atoms,
        coordinates_angstrom=transformed,
        comment=f"rotated {expected_group}",
    )

    symmetry = analyze_molecular_symmetry(
        geometry,
        distance_tolerance=1.0e-5,
        inertia_tolerance=1.0e-5,
        max_rotation_order=6,
    )

    assert symmetry.point_group == expected_group
    assert len(symmetry.operations) == expected_order
    weights = np.asarray([6 if atom == "C" else 1 for atom in atoms], dtype=float)
    if expected_group == "Ih":
        weights = np.full(len(atoms), 5.0)
    centered = transformed - np.average(transformed, axis=0, weights=weights)
    for operation in symmetry.operations:
        permutation = np.asarray(operation.permutation, dtype=int) - 1
        mapped = centered[permutation] @ np.asarray(operation.rotation, dtype=float).T
        assert float(np.max(np.linalg.norm(mapped - centered, axis=1))) < 1.0e-8


@pytest.mark.parametrize(
    ("filename", "expected_group", "expected_order"),
    (
        ("benzene.inp", "D6h", 24),
        ("pyrrole.inp", "C2v", 4),
        ("cubane.inp", "Oh", 48),
        ("ferrocene.inp", "D5h", 20),
        ("ferrocene_staggered.inp", "D5d", 20),
    ),
)
def test_oracle_corpus_symmetry_is_covariant_under_rigid_orientation(
    filename,
    expected_group,
    expected_order,
):
    reference = read_geometry(_test_molecule_path(filename))
    rotation = _rotation_matrix((-0.4, 1.3, 0.8), 0.917)
    transformed = np.asarray(reference.coordinates_angstrom) @ rotation.T + np.asarray(
        (-3.1, 0.7, 2.4)
    )
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(
            atoms=reference.atoms,
            coordinates_angstrom=transformed,
            comment=f"rotated {filename}",
        ),
        distance_tolerance=1.0e-3,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
    )

    assert symmetry.point_group == expected_group
    assert len(symmetry.operations) == expected_order


def test_oracle_d5h_symmetric_top_does_not_collapse_to_c5h_after_rotation():
    rings = []
    for height in (1.65, -1.65):
        angle = np.arange(5) * 2.0 * np.pi / 5.0
        rings.append(
            np.column_stack((1.65 * np.cos(angle), 1.65 * np.sin(angle), np.full(5, height)))
        )
    coordinates = np.vstack((np.zeros((1, 3)), *rings))
    rotation = _rotation_matrix((0.3, -0.8, 1.1), 0.731)
    transformed = coordinates @ rotation.T + np.asarray((2.0, -3.0, 0.7))

    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(
            atoms=("Fe",) + ("C",) * 10,
            coordinates_angstrom=transformed,
            comment="strict rotated analytic D5h",
        ),
        distance_tolerance=1.0e-5,
        inertia_tolerance=1.0e-5,
        max_rotation_order=6,
    )

    assert symmetry.point_group == "D5h"
    assert len(symmetry.operations) == 20


def test_oracle_d5_intermediate_recovers_the_complete_dihedral_group():
    angles = np.arange(5) * 2.0 * np.pi / 5.0
    upper = np.column_stack((1.65 * np.cos(angles), 1.65 * np.sin(angles), np.full(5, 1.65)))
    lower_angles = angles + np.pi / 10.0
    lower = np.column_stack(
        (
            1.65 * np.cos(lower_angles),
            1.65 * np.sin(lower_angles),
            np.full(5, -1.65),
        )
    )
    coordinates = np.vstack((np.zeros((1, 3)), upper, lower))
    rotation = _rotation_matrix((0.3, -0.8, 1.1), 0.731)
    transformed = coordinates @ rotation.T + np.asarray((2.0, -3.0, 0.7))

    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(
            atoms=("Fe",) + ("C",) * 10,
            coordinates_angstrom=transformed,
            comment="strict rotated analytic D5 intermediate",
        ),
        distance_tolerance=1.0e-5,
        inertia_tolerance=1.0e-5,
        max_rotation_order=6,
    )

    assert symmetry.point_group == "D5"
    assert len(symmetry.operations) == 10
    assert {operation.label for operation in symmetry.operations} == {
        "E",
        "C5z^1",
        "C5z^2",
        "C5z^3",
        "C5z^4",
        "C2x^1",
        "C2_xy_5_1",
        "C2_xy_5_2",
        "C2_xy_5_3",
        "C2_xy_5_4",
    }
    weights = np.asarray((26.0,) + (6.0,) * 10)
    centered = transformed - np.average(transformed, axis=0, weights=weights)
    for operation in symmetry.operations:
        permutation = np.asarray(operation.permutation, dtype=int) - 1
        mapped = centered[permutation] @ np.asarray(operation.rotation, dtype=float).T
        np.testing.assert_allclose(mapped, centered, atol=1.0e-8, rtol=0.0)


def _finite_matrix_group_closure(generators: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    matrices = [np.eye(3)]
    while True:
        new: list[np.ndarray] = []
        for left in tuple(matrices):
            for right in generators + tuple(matrices):
                candidate = left @ right
                if not any(np.allclose(candidate, known, atol=1.0e-9) for known in matrices + new):
                    new.append(candidate)
        if not new:
            return tuple(matrices)
        matrices.extend(new)


def _generic_finite_group_geometry(
    matrices: tuple[np.ndarray, ...],
) -> tuple[tuple[str, ...], np.ndarray]:
    seeds = (
        np.asarray((0.713, 0.293, 0.811)),
        np.asarray((-0.421, 0.877, 1.337)),
        np.asarray((1.119, -0.271, -0.633)),
        np.asarray((0.207, -1.191, 0.419)),
    )
    symbols = ("C", "N", "O", "F")
    atoms: list[str] = []
    coordinates: list[np.ndarray] = []
    for symbol, seed in zip(symbols, seeds):
        orbit: list[np.ndarray] = []
        for matrix in matrices:
            point = matrix @ seed
            if not any(np.allclose(point, known, atol=1.0e-9) for known in orbit):
                orbit.append(point)
        atoms.extend(symbol for _point in orbit)
        coordinates.extend(orbit)
    rotation = _rotation_matrix((0.3, -0.8, 1.1), 0.731)
    transformed = np.asarray(coordinates) @ rotation.T + np.asarray((2.0, -3.0, 0.7))
    return tuple(atoms), transformed


def _single_atom_projector_operations(symmetry) -> tuple[GICPointGroupOperation, ...]:
    return tuple(
        GICPointGroupOperation(operation.label, operation.rotation, (1,))
        for operation in symmetry.operations
    )


def _assert_cartesian_irrep_projector_resolution(symmetry) -> None:
    characters = dict(
        irrep_characters_for_operations(
            tuple(operation.label for operation in symmetry.operations),
            symmetry.point_group,
            operation_matrices=tuple(operation.rotation for operation in symmetry.operations),
        )
    )
    character_norms = {
        irrep: float(np.dot(values, values)) / len(symmetry.operations)
        for irrep, values in characters.items()
    }
    assert sum(
        irrep_dimension(irrep) ** 2 / character_norms[irrep]
        for irrep in characters
    ) == pytest.approx(len(symmetry.operations), abs=2e-8)
    for index, (irrep, values) in enumerate(characters.items()):
        assert character_norms[irrep] == pytest.approx(round(character_norms[irrep]), abs=2e-8)
        assert character_norms[irrep] > 0.5
        for other_irrep, other_values in tuple(characters.items())[index + 1 :]:
            assert float(np.dot(values, other_values)) == pytest.approx(
                0.0,
                abs=2e-8,
            ), f"non-orthogonal character rows {irrep}/{other_irrep}"

    projectors = _cartesian_irrep_character_projectors(
        point_group=symmetry.point_group,
        operations=_single_atom_projector_operations(symmetry),
        natoms=1,
    )
    identity = np.eye(3)
    np.testing.assert_allclose(sum((matrix for _irrep, matrix in projectors)), identity, atol=2e-8)
    for index, (irrep, projector) in enumerate(projectors):
        np.testing.assert_allclose(projector, projector.T, atol=2e-8)
        np.testing.assert_allclose(projector @ projector, projector, atol=2e-8)
        rank = int(np.linalg.matrix_rank(projector, tol=2e-8))
        assert rank % irrep_dimension(irrep) == 0
        for other_irrep, other in projectors[index + 1 :]:
            np.testing.assert_allclose(
                projector @ other,
                np.zeros((3, 3)),
                atol=2e-8,
                err_msg=f"non-orthogonal Cartesian projectors {irrep}/{other_irrep}",
            )


def _assert_linear_bend_transverse_irreps(symmetry, axis: np.ndarray) -> None:
    """Resolve the two transverse components of a linear angle by characters."""

    unit_axis = np.asarray(axis, dtype=float)
    unit_axis /= np.linalg.norm(unit_axis)
    transverse = np.eye(3) - np.outer(unit_axis, unit_axis)
    operations = _single_atom_projector_operations(symmetry)
    projectors = _cartesian_irrep_character_projectors(
        point_group=symmetry.point_group,
        operations=operations,
        natoms=1,
    )
    characters = dict(
        irrep_characters_for_operations(
            tuple(operation.label for operation in symmetry.operations),
            symmetry.point_group,
            operation_matrices=tuple(operation.rotation for operation in symmetry.operations),
        )
    )
    transverse_characters = []
    for operation in symmetry.operations:
        rotation = np.asarray(operation.rotation, dtype=float)
        longitudinal_character = float(unit_axis @ rotation @ unit_axis)
        assert abs(abs(longitudinal_character) - 1.0) < 2e-8
        transverse_characters.append(float(np.trace(rotation) - longitudinal_character))

    resolved = np.zeros((3, 3), dtype=float)
    resolved_rank = 0
    for irrep, projector in projectors:
        dimension = irrep_dimension(irrep)
        character_norm = sum(float(character) ** 2 for character in characters[irrep]) / len(
            symmetry.operations
        )
        multiplicity = int(
            round(
                sum(
                    float(character) * transverse_character
                    for character, transverse_character in zip(
                        characters[irrep],
                        transverse_characters,
                        strict=True,
                    )
                )
                / (len(symmetry.operations) * character_norm)
            )
        )
        restricted = transverse @ projector @ transverse
        rank = int(np.linalg.matrix_rank(restricted, tol=2e-8))
        assert rank == multiplicity * dimension
        resolved += restricted
        resolved_rank += rank
        eigenvalues, eigenvectors = np.linalg.eigh(restricted)
        for component in eigenvectors[:, eigenvalues > 0.5].T:
            np.testing.assert_allclose(component @ projector, component, atol=2e-8)

    assert resolved_rank == 2
    np.testing.assert_allclose(resolved, transverse, atol=2e-8)


def _axial_group_matrices(point_group: str) -> tuple[np.ndarray, ...]:
    match = re.fullmatch(r"([CD])(\d+)([vhd]?)", point_group)
    if match is None:
        raise AssertionError(f"not an axial test group: {point_group}")
    family, order_text, suffix = match.groups()
    order = int(order_text)
    rotation = _rotation_matrix((0.0, 0.0, 1.0), 2.0 * np.pi / order)
    generators = [rotation]
    if family == "D":
        generators.append(_rotation_matrix((1.0, 0.0, 0.0), np.pi))
    if suffix == "v":
        generators.append(np.diag((1.0, -1.0, 1.0)))
    elif suffix == "h":
        generators.append(np.diag((1.0, 1.0, -1.0)))
    elif suffix == "d":
        angle = np.pi / (2.0 * order)
        normal = np.asarray((-np.sin(angle), np.cos(angle), 0.0))
        generators.append(np.eye(3) - 2.0 * np.outer(normal, normal))
    return _finite_matrix_group_closure(tuple(generators))


_ALL_FINITE_AXIAL_GROUPS = tuple(
    f"{family}{order}{suffix}"
    for order in range(2, 7)
    for family, suffix in (
        ("C", ""),
        ("C", "v"),
        ("C", "h"),
        ("D", ""),
        ("D", "h"),
        ("D", "d"),
    )
)


@pytest.mark.parametrize("expected_group", _ALL_FINITE_AXIAL_GROUPS)
def test_oracle_and_smith_complete_every_supported_finite_axial_group(expected_group):
    matrices = _axial_group_matrices(expected_group)
    atoms, coordinates = _generic_finite_group_geometry(matrices)
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=atoms, coordinates_angstrom=coordinates, comment=expected_group),
        distance_tolerance=1.0e-5,
        inertia_tolerance=1.0e-5,
        max_rotation_order=6,
    )

    assert symmetry.point_group.lower() == expected_group.lower()
    assert len(symmetry.operations) == len(matrices)
    characters = irrep_characters_for_operations(
        tuple(operation.label for operation in symmetry.operations),
        symmetry.point_group,
        operation_matrices=tuple(operation.rotation for operation in symmetry.operations),
    )
    assert tuple(name for name, _values in characters) == irrep_sequence(expected_group)
    assert all(
        len(values) == len(matrices) and np.all(np.isfinite(values)) for _name, values in characters
    )
    _assert_cartesian_irrep_projector_resolution(symmetry)
    frame_rotation = _rotation_matrix((0.3, -0.8, 1.1), 0.731)
    _assert_linear_bend_transverse_irreps(symmetry, frame_rotation @ np.asarray((0.0, 0.0, 1.0)))


@pytest.mark.parametrize("order", range(4, 13, 2))
def test_oracle_and_smith_complete_every_supported_improper_rotation_group(order):
    generator = np.diag((1.0, 1.0, -1.0)) @ _rotation_matrix(
        (0.0, 0.0, 1.0),
        2.0 * np.pi / order,
    )
    matrices = _finite_matrix_group_closure((generator,))
    atoms, coordinates = _generic_finite_group_geometry(matrices)
    expected_group = f"S{order}"
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=atoms, coordinates_angstrom=coordinates, comment=expected_group),
        distance_tolerance=1.0e-5,
        inertia_tolerance=1.0e-5,
        max_rotation_order=6,
    )

    assert symmetry.point_group == expected_group
    assert len(symmetry.operations) == order
    characters = irrep_characters_for_operations(
        tuple(operation.label for operation in symmetry.operations),
        symmetry.point_group,
        operation_matrices=tuple(operation.rotation for operation in symmetry.operations),
    )
    assert tuple(name for name, _values in characters) == irrep_sequence(expected_group)
    _assert_cartesian_irrep_projector_resolution(symmetry)
    frame_rotation = _rotation_matrix((0.3, -0.8, 1.1), 0.731)
    _assert_linear_bend_transverse_irreps(symmetry, frame_rotation @ np.asarray((0.0, 0.0, 1.0)))


@pytest.mark.parametrize(
    ("expected_group", "generators"),
    (
        ("C1", ()),
        ("Cs", (np.diag((1.0, -1.0, 1.0)),)),
        ("Ci", (-np.eye(3),)),
    ),
)
def test_oracle_and_smith_complete_low_order_finite_groups(expected_group, generators):
    matrices = _finite_matrix_group_closure(tuple(generators))
    atoms, coordinates = _generic_finite_group_geometry(matrices)
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=atoms, coordinates_angstrom=coordinates, comment=expected_group),
        distance_tolerance=1.0e-5,
        inertia_tolerance=1.0e-5,
        max_rotation_order=6,
    )

    assert symmetry.point_group.lower() == expected_group.lower()
    assert len(symmetry.operations) == len(matrices)
    characters = irrep_characters_for_operations(
        tuple(operation.label for operation in symmetry.operations),
        symmetry.point_group,
        operation_matrices=tuple(operation.rotation for operation in symmetry.operations),
    )
    assert tuple(name for name, _values in characters) == irrep_sequence(expected_group)
    _assert_cartesian_irrep_projector_resolution(symmetry)
    frame_rotation = _rotation_matrix((0.3, -0.8, 1.1), 0.731)
    _assert_linear_bend_transverse_irreps(symmetry, frame_rotation @ np.asarray((0.0, 0.0, 1.0)))


def test_oracle_and_smith_complete_all_polyhedral_families():
    td_matrices = tuple(np.asarray(operation.rotation) for operation in _tetrahedral_operations())
    t_matrices = tuple(matrix for matrix in td_matrices if np.linalg.det(matrix) > 0.0)
    th_matrices = _finite_matrix_group_closure(t_matrices + (-np.eye(3),))
    oh_matrices = tuple(np.asarray(matrix) for matrix in _octahedral_operation_matrices())
    o_matrices = tuple(matrix for matrix in oh_matrices if np.linalg.det(matrix) > 0.0)
    ih_reference = analyze_molecular_symmetry(
        MolecularGeometry(
            atoms=tuple("B" for _vertex in _icosahedral_vertices()),
            coordinates_angstrom=_icosahedral_vertices(),
            comment="Ih operation source",
        ),
        distance_tolerance=1.0e-5,
        inertia_tolerance=1.0e-5,
        max_rotation_order=6,
    )
    ih_matrices = tuple(np.asarray(operation.rotation) for operation in ih_reference.operations)
    i_matrices = tuple(matrix for matrix in ih_matrices if np.linalg.det(matrix) > 0.0)
    families = (
        ("T", t_matrices),
        ("Td", td_matrices),
        ("Th", th_matrices),
        ("O", o_matrices),
        ("Oh", oh_matrices),
        ("I", i_matrices),
        ("Ih", ih_matrices),
    )
    rotation = _rotation_matrix((0.3, -0.8, 1.1), 0.731)
    seed = np.asarray((0.713, 0.293, 0.811))
    for expected_group, matrices in families:
        coordinates = np.asarray([matrix @ seed for matrix in matrices])
        coordinates = coordinates @ rotation.T + np.asarray((2.0, -3.0, 0.7))
        symmetry = analyze_molecular_symmetry(
            MolecularGeometry(
                atoms=tuple("C" for _point in coordinates),
                coordinates_angstrom=coordinates,
                comment=expected_group,
            ),
            distance_tolerance=1.0e-5,
            inertia_tolerance=1.0e-5,
            max_rotation_order=6,
        )
        assert symmetry.point_group.lower() == expected_group.lower()
        assert len(symmetry.operations) == len(matrices)
        characters = irrep_characters_for_operations(
            tuple(operation.label for operation in symmetry.operations),
            symmetry.point_group,
            operation_matrices=tuple(operation.rotation for operation in symmetry.operations),
        )
        assert tuple(name for name, _values in characters) == irrep_sequence(expected_group)
        _assert_cartesian_irrep_projector_resolution(symmetry)


def test_gicforge_polyhedral_irrep_characters_use_operation_matrices():
    operations = _tetrahedral_operations()
    irreps = dict(
        irrep_characters_for_operations(
            tuple(operation.label for operation in operations),
            "Td",
            operation_matrices=tuple(operation.rotation for operation in operations),
        )
    )

    assert tuple(irreps) == ("A1", "A2", "E", "T1", "T2")
    assert Counter(round(value) for value in irreps["E"]) == Counter({2: 4, -1: 8, 0: 12})
    assert Counter(round(value) for value in irreps["T2"]) == Counter({3: 1, 0: 8, -1: 9, 1: 6})


def test_gicforge_octahedral_irrep_characters_use_operation_matrices():
    matrices = _octahedral_operation_matrices()
    labels = tuple(
        "E" if np.allclose(matrix, np.eye(3)) else f"Oh{idx}" for idx, matrix in enumerate(matrices)
    )
    irreps = dict(
        irrep_characters_for_operations(
            labels,
            "Oh",
            operation_matrices=matrices,
        )
    )

    assert tuple(irreps) == (
        "A1g",
        "A2g",
        "Eg",
        "T1g",
        "T2g",
        "A1u",
        "A2u",
        "Eu",
        "T1u",
        "T2u",
    )
    assert Counter(round(value) for value in irreps["A1g"]) == Counter({1: 48})
    assert Counter(round(value) for value in irreps["A1u"]) == Counter({1: 24, -1: 24})
    assert irreps["T1u"] == pytest.approx(
        tuple(float(np.trace(np.asarray(matrix, dtype=float))) for matrix in matrices)
    )


def test_gicforge_icosahedral_irrep_characters_use_operation_matrices():
    vertices = _icosahedral_vertices()
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(
            atoms=tuple("B" for _ in range(len(vertices))),
            coordinates_angstrom=vertices,
            comment="icosahedron ih",
        ),
        distance_tolerance=1.0e-5,
        inertia_tolerance=1.0e-5,
        max_rotation_order=6,
    )
    irreps = dict(
        irrep_characters_for_operations(
            tuple(operation.label for operation in symmetry.operations),
            "Ih",
            operation_matrices=tuple(operation.rotation for operation in symmetry.operations),
        )
    )

    assert tuple(irreps) == (
        "Ag",
        "T1g",
        "T2g",
        "Gg",
        "Hg",
        "Au",
        "T1u",
        "T2u",
        "Gu",
        "Hu",
    )
    _assert_character_rows_orthonormal(irreps, group_order=120)
    assert irreps["T1u"] == pytest.approx(
        tuple(
            float(np.trace(np.asarray(operation.rotation, dtype=float)))
            for operation in symmetry.operations
        )
    )


def test_gicforge_point_group_projector_uses_operations_without_type_mixing():
    primitives = (
        GICPrimitive("P001", "Str0001", "STRETCH", "R", (1, 2)),
        GICPrimitive("P002", "Str0002", "STRETCH", "R", (1, 3)),
        GICPrimitive("P003", "Bend0001", "BEND", "A", (2, 1, 3)),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C2v",
        symmetrize=False,
        target_rank=3,
        rank=3,
        candidate_count=3,
        reference_coordinates_angstrom=(
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (-1.0, 1.0, 0.0),
        ),
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
    )
    operations = (
        GICPointGroupOperation(
            "E",
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (1, 2, 3),
        ),
        GICPointGroupOperation(
            "sigma_yz",
            ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (1, 3, 2),
        ),
        GICPointGroupOperation(
            "sigma_xy",
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
            (1, 2, 3),
        ),
        GICPointGroupOperation(
            "C2y^1",
            ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
            (1, 3, 2),
        ),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("O", "H", "H"),
        symmetry_operations=operations,
    )

    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert [gic.name for gic in symmetrized.gics] == [
        "A1Str001",
        "B2Str001",
        "A1Bend001",
    ]
    assert [gic.irrep for gic in symmetrized.gics] == ["A1", "B2", "A1"]
    assert [
        (group.block, group.family, group.output_gics)
        for group in symmetrized.symmetry_diagnostics.groups
    ] == [
        ("STRETCH", "STRETCH", ("A1Str001", "B2Str001")),
        ("BEND", "BEND", ("A1Bend001",)),
    ]
    assert total_symmetric_gic_names(symmetrized) == ("A1Str001", "A1Bend001")


def test_gicforge_point_group_projector_symmetrizes_ring_puckering_components():
    ring_left = (1, 2, 3, 4, 5, 6)
    ring_right = (7, 8, 9, 10, 11, 12)
    primitives = (
        _rpck_test_primitive("P001", "RPck0001", ring_left, 0),
        _rpck_test_primitive("P002", "RPck0002", ring_left, 1),
        _rpck_test_primitive("P003", "RPck0003", ring_right, 0),
        _rpck_test_primitive("P004", "RPck0004", ring_right, 1),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C2",
        symmetrize=False,
        target_rank=4,
        rank=4,
        candidate_count=4,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 12,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression="NONE",
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
    )
    operations = (
        GICPointGroupOperation(
            "E",
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            tuple(range(1, 13)),
        ),
        GICPointGroupOperation(
            "C2z^1",
            ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            (7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6),
        ),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("C",) * 12,
        symmetry_operations=operations,
    )
    unfrozen_gaussian_lines = gic_definition_section_lines(symmetrized)
    assert not any(line.startswith(("QPck", "PhiP")) for line in unfrozen_gaussian_lines)
    assert any(line.startswith("ARPck001 =") for line in unfrozen_gaussian_lines)
    symmetrized = replace(
        symmetrized,
        semantic_diagnostics=(
            "RING_PHASE_CHART RING=1,2,3,4,5,6 IRREP=A "
            "COMPONENTS=ARPck001,ARPck002 CHART=RING_POLAR MODE=ATAN2",
            "RING_PHASE_CHART RING=1,2,3,4,5,6 IRREP=B "
            "COMPONENTS=BRPck001,BRPck002 CHART=RING_POLAR MODE=ATAN2",
        ),
    )
    gaussian_lines = gic_definition_section_lines(symmetrized)

    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert [gic.name for gic in symmetrized.gics] == [
        "ARPck001",
        "ARPck002",
        "BRPck001",
        "BRPck002",
    ]
    assert [gic.irrep for gic in symmetrized.gics] == ["A", "A", "B", "B"]
    assert symmetrized.symmetry_diagnostics.groups[0].block == "RING_PUCKER_COMPONENT"
    assert symmetrized.symmetry_diagnostics.groups[0].family == "RING_PUCKER_COMPONENT"
    assert total_symmetric_gic_names(symmetrized) == ("ARPck001", "ARPck002")
    assert any(line.startswith("ARPck001(Inactive) =") for line in gaussian_lines)
    assert any(line.startswith("ARPck002(Inactive) =") for line in gaussian_lines)
    assert any(line.startswith("BRPck001(Inactive) =") for line in gaussian_lines)
    assert any(line.startswith("BRPck002(Inactive) =") for line in gaussian_lines)
    assert "QPck0001 = SQRT(ARPck001*ARPck001+ARPck002*ARPck002)" in gaussian_lines
    assert "PhiP0001 = ATAN2(ARPck002,ARPck001)" in gaussian_lines
    assert "QPck0002 = SQRT(BRPck001*BRPck001+BRPck002*BRPck002)" in gaussian_lines
    assert "PhiP0002 = ATAN2(BRPck002,BRPck001)" in gaussian_lines


def test_gicforge_benzene_d6h_projector_symmetrizes_ring_puckering(tmp_path):
    source = _test_molecule_path("benzene.inp")
    xyzin = tmp_path / "benzene.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        ring_puckering_model="local_out_of_plane",
    )
    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")
    rpck = [gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"]

    assert definition.point_group == "D6h"
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert "POINT_GROUP D6h" in gic
    assert "SYMMETRY_MODE POINT_GROUP_PROJECTOR" in gic
    assert [gic.irrep for gic in rpck] == ["B1g", "E2u", "E2u"]
    assert [gic.name for gic in rpck] == ["B1gRPck001", "E2uRPck001", "E2uRPck002"]
    assert not any(name.startswith("A1gRPck") for name in total_symmetric_gic_names(definition))
    assert any(
        group.family == "RING_PUCKER_COMPONENT"
        and group.signature.startswith(("OPS=", "CARTESIAN_BROWS_OPS=", "BROWS_OPS="))
        for group in definition.symmetry_diagnostics.groups
    )
    assert any(line.startswith("B1gRPck001(Frozen) =") for line in gaussian_lines)
    assert any(line.startswith("E2uRPck001(Frozen) =") for line in gaussian_lines)
    assert any(line.startswith("E2uRPck002(Frozen) =") for line in gaussian_lines)
    assert not any(line.startswith("QPck") for line in gaussian_lines)
    assert not any(line.startswith("PhiP") for line in gaussian_lines)
    ring_seeds = [
        record
        for record in definition.periodic_coordinate_estimates
        if record.target == "RING_PUCKERING_PHASE"
    ]
    assert len(ring_seeds) == 2
    assert ring_seeds[0].coordinate_identifier == "PhiP0001"
    assert ring_seeds[0].source_coordinates == ("RPck0002", "RPck0001")
    assert ring_seeds[0].reference_value_radian == 0.0
    assert ring_seeds[0].reference_value_status == "GAUGE_FIXED_ZERO_RADIAL_AMPLITUDE"
    assert ring_seeds[0].periodicity == 3
    assert ring_seeds[0].symmetry_number == 3
    assert ring_seeds[1].coordinate_identifier == "PhiP0002"
    assert ring_seeds[1].source_coordinates == ("RPck0001", "RPck0002", "RPck0003")
    assert ring_seeds[1].reference_value_radian == 0.0
    assert ring_seeds[1].reference_value_status == "GAUGE_FIXED_ZERO_TOTAL_AMPLITUDE"
    assert ring_seeds[1].coordinate_domain == "BOUNDED_0_PI"
    assert ring_seeds[1].periodicity == 2
    assert len({record.barrier_kcal_mol for record in ring_seeds}) == 1
    assert ring_seeds[0].barrier_kcal_mol > 20.0
    assert all(record.ring_atoms for record in ring_seeds)
    assert not any(
        record.family == "CYCLIC_BEND" for record in definition.periodic_coordinate_estimates
    )
    assert not any(
        record.family == "RING_PUCKER_COMPONENT"
        for record in definition.periodic_coordinate_estimates
    )
    report = "\n".join(gic_report_from_xyzin(xyzin))
    assert "Periodicity and Barrier Seeds" in report
    assert "barrier=22.0572 kcal/mol" in report


def test_default_aromatic_out_of_plane_salcs_use_b_row_symmetry_closure(tmp_path):
    source = _test_molecule_path("benzene.inp")
    xyzin = tmp_path / "benzene-flap.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)
    rpck = [gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"]
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}

    assert [gic.irrep for gic in rpck] == ["B1g", "E2u", "E2u"]
    assert all(
        primitive_by_id[primitive_id].function == "SOOP"
        for gic in rpck
        for primitive_id, _coefficient in gic.coefficients
    )
    assert any(
        group.family == "RING_PUCKER_COMPONENT"
        and group.signature.startswith(("OPS=", "CARTESIAN_BROWS_OPS=", "BROWS_OPS="))
        for group in definition.symmetry_diagnostics.groups
    )
    assert not any(line.startswith("QPck") for line in gaussian_lines)
    assert not any(line.startswith("PhiP") for line in gaussian_lines)
    assert all(
        "(Frozen)" in line or "(Inactive)" in line
        for line in gaussian_lines
        if "RPck" in line or line.startswith(("QPck", "PhiP"))
    )
    assert any(
        estimate.target == "RING_PUCKERING_PHASE"
        for estimate in definition.periodic_coordinate_estimates
    )


def test_rounded_d3d_cyclohexane_has_complete_irrep_counts_in_sonic_and_sycart(
    tmp_path,
):
    source = tmp_path / "rounded-d3d-cyclohexane.xyz"
    source.write_text(
        """18
rounded D3d cyclohexane
C -0.726744 -1.258757 -0.233388
C  0.726744 -1.258757  0.233388
C  1.453488  0.000000 -0.233388
H  0.750647 -1.300160  1.327244
H  1.241529 -2.150392 -0.128741
C  0.726744  1.258757  0.233388
C -0.726744  1.258757 -0.233388
H  1.241530  2.150392 -0.128741
H  0.750648  1.300159  1.327244
C -1.453488  0.000000  0.233388
H -1.241529  2.150392  0.128741
H -0.750647  1.300160 -1.327244
H -1.241530 -2.150392  0.128741
H -0.750648 -1.300159 -1.327244
H -2.483059  0.000000 -0.128741
H -1.501295  0.000001  1.327244
H  1.501295 -0.000001 -1.327244
H  2.483059  0.000000  0.128741
""",
        encoding="utf-8",
    )
    xyzin = tmp_path / "rounded-d3d-cyclohexane.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)

    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    persisted = read_gic_definition_from_xyzin(xyzin)
    sycart = build_sycart_definition_from_xyzin(xyzin)
    expected = Counter(
        {"A1g": 6, "A2g": 2, "Eg": 16, "A1u": 3, "A2u": 5, "Eu": 16}
    )

    assert definition.point_group == "D3d"
    assert Counter(gic.irrep for gic in definition.gics) == expected
    assert Counter(gic.irrep for gic in persisted.gics) == expected
    assert Counter(sycart.irreps) == expected
    assert len(definition.symmetry_diagnostics.total_symmetric_gics) == 6

    first_a1g = next(index for index, gic in enumerate(definition.gics) if gic.irrep == "A1g")
    corrupted_gics = list(definition.gics)
    corrupted_gics[first_a1g] = replace(corrupted_gics[first_a1g], irrep="A2g")
    with pytest.raises(GICForgeContractError, match="incorrect molecular vibrational irrep counts"):
        validate_molecular_vibrational_irrep_counts(
            replace(definition, gics=tuple(corrupted_gics)),
            symmetry_operations=_symmetry_operations(
                xyzin.read_text(encoding="utf-8").splitlines()
            ),
        )


def test_sycart_remains_available_when_topology_validation_fails(tmp_path) -> None:
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    text = xyzin.read_text(encoding="utf-8")
    xyzin.write_text(text.replace("STATUS PASS", "STATUS FAIL", 1), encoding="utf-8")

    sycart = build_sycart_definition_from_xyzin(xyzin)

    assert sycart.target_rank == 3
    assert len(sycart.vectors) == 3


@pytest.mark.parametrize(
    ("source_name", "expected_periodicities"),
    (("pyrrolidine.inp", (5,)), ("cyclohexane.inp", (3, 2))),
)
def test_ring_phase_count_periodicity_and_reference_values(
    tmp_path,
    source_name,
    expected_periodicities,
):
    xyzin = tmp_path / f"{Path(source_name).stem}.xyzin"
    preprocess_to_enriched_xyz(_test_molecule_path(source_name), xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        ring_puckering_model="local_out_of_plane",
    )
    phases = tuple(
        record
        for record in definition.periodic_coordinate_estimates
        if record.target == "RING_PUCKERING_PHASE"
    )

    assert tuple(record.periodicity for record in phases) == expected_periodicities
    assert len(phases) == len(expected_periodicities)
    assert all(record.source_coordinates for record in phases)
    assert all(record.reference_value_status for record in phases)
    assert not any(record.family == "CYCLIC_BEND" for record in phases)
    assert not any(record.family == "RING_PUCKER_COMPONENT" for record in phases)
    stored = read_gic_definition_from_xyzin(xyzin)
    assert stored.periodic_coordinate_estimates == definition.periodic_coordinate_estimates

    if source_name == "cyclohexane.inp":
        diagnostics = write_sonic_diagnostics(
            xyzin,
            tmp_path / "cyclohexane_sonic",
            coordinate_indices=(1,),
            topology_workers=1,
        )
        output_lines = diagnostics.coordinate_report.read_text(encoding="utf-8").splitlines()
        definitions_index = output_lines.index("Coordinate Definitions")
        periodicity_index = output_lines.index("Periodicity and Barrier Seeds")
        motion_index = output_lines.index("Cartesian Motion Diagnostics")
        assert definitions_index < periodicity_index < motion_index
        assert output_lines[periodicity_index - 1] == ""
        seed_lines = output_lines[periodicity_index + 2 : motion_index]
        assert any(
            line.startswith("PhiP0001 ")
            and f"definition={phases[0].coordinate_definition}" in line
            and "periodicity=3" in line
            and "reference_value=0 deg" in line
            and "value_status=GAUGE_FIXED_ZERO_RADIAL_AMPLITUDE" in line
            and "barrier=" in line
            for line in seed_lines
        )
        assert any(
            line.startswith("PhiP0002 ")
            and f"definition={phases[1].coordinate_definition}" in line
            and "periodicity=2" in line
            and "reference_value=0 deg" in line
            and "value_status=DEFINED_CLAMPED_TO_ZERO" in line
            and "barrier=" in line
            for line in seed_lines
        )


def test_oxane_ring_phase_results_are_written_to_sonic_output(tmp_path):
    switch_layout_phase_tolerance_degrees = 5.0e-3
    source = _test_molecule_path("oxane.smi")
    xyzin = tmp_path / "oxane.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        ring_puckering_model="local_out_of_plane",
    )
    phases = tuple(
        record
        for record in definition.periodic_coordinate_estimates
        if record.target == "RING_PUCKERING_PHASE"
    )

    assert definition.point_group == "Cs"
    assert tuple(record.periodicity for record in phases) == (3, 2)
    assert tuple(record.symmetry_number for record in phases) == (1, 1)
    assert tuple(record.reference_value_radian for record in phases) == pytest.approx(
        (-4.7957390947317435e-08, 0.050511884840652055),
        rel=0.0,
        abs=np.deg2rad(switch_layout_phase_tolerance_degrees),
    )
    assert tuple(record.priority_atom for record in phases) == (4, 4)
    assert tuple(record.barrier_kcal_mol for record in phases) == pytest.approx(
        (10.8129480855, 10.8129480855)
    )

    diagnostics = write_sonic_diagnostics(
        xyzin,
        tmp_path / "oxane_sonic",
        coordinate_indices=(1,),
        topology_workers=1,
    )
    output = diagnostics.coordinate_report.read_text(encoding="utf-8")
    assert (
        "PhiP0001 PhiP0001 family=RING_PUCKERING_PHASE "
        f"definition={phases[0].coordinate_definition} periodicity=3 barrier=10.8129 kcal/mol" in output
    )
    phase_lines = {
        line.split(maxsplit=1)[0]: line
        for line in output.splitlines()
        if line.startswith(("PhiP0001 ", "PhiP0002 "))
    }
    phase_reference_degrees = {
        identifier: float(
            next(
                field.removeprefix("reference_value=")
                for field in line.split()
                if field.startswith("reference_value=")
            )
        )
        for identifier, line in phase_lines.items()
    }
    assert phase_reference_degrees["PhiP0001"] == pytest.approx(
        -2.74775610e-06,
        rel=0.0,
        abs=switch_layout_phase_tolerance_degrees,
    )
    assert (
        "PhiP0002 PhiP0002 family=RING_PUCKERING_PHASE "
        f"definition={phases[1].coordinate_definition} "
        "periodicity=2 barrier=10.8129 kcal/mol" in output
    )
    assert phase_reference_degrees["PhiP0002"] == pytest.approx(
        2.89411782,
        rel=0.0,
        abs=switch_layout_phase_tolerance_degrees,
    )
    assert output.count("priority_atom=4") >= 2
    assert output.count("symmetry_number=1") >= 2


def test_ring_periodicity_includes_exocyclic_substitution():
    from matrix_smith.periodic_estimates import _SynthonAtom, _ring_periodicity

    ring = (1, 2, 3, 4, 5, 6)
    graph = {
        atom: {ring[(index - 1) % 6], ring[(index + 1) % 6]} for index, atom in enumerate(ring)
    }
    synthons = {atom: _SynthonAtom(6, 5.86, "C") for atom in ring}
    assert _ring_periodicity(ring, synthons, graph=graph) == 6

    graph[4].add(7)
    graph[7] = {4}
    synthons[7] = _SynthonAtom(8, 7.95, "O")
    assert _ring_periodicity(ring, synthons, graph=graph) == 1


@pytest.mark.parametrize(
    ("molecule", "expected_group", "expected_tokens"),
    [
        ("h2ocart.inp", "C2v", ("KIND=STRETCH",)),
        ("benzene.inp", "D6h", ("KIND=STRETCH",)),
        ("pyrrole.inp", "C2v", ("KIND=STRETCH",)),
        ("cubane.inp", "Oh", ("KIND=STRETCH",)),
        ("ferrocene.inp", "D5h", ()),
        (
            "sf6_octahedral.inp",
            "Oh",
            ("KIND=STRETCH", "KIND=ANGLE", "SOURCE=TEMPLATE", "TEMPLATE=OCTAHEDRAL"),
        ),
    ],
)
def test_gicforge_local_equivalence_golden_corpus_reports_real_cases(
    tmp_path,
    molecule,
    expected_group,
    expected_tokens,
):
    source = _test_molecule_path(molecule)
    xyzin = tmp_path / f"{Path(molecule).stem}.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    if molecule.startswith("ferrocene"):
        write_interaction_center_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    report = "\n".join(gic_report_from_xyzin(xyzin))

    assert definition.point_group == expected_group
    assert definition.rank == definition.target_rank
    assert "Local Equivalence Diagnostics" in report
    for token in expected_tokens:
        assert token in report


@pytest.mark.parametrize("example", ["benzene", "cubane", "sf6_octahedral"])
def test_gaussian_readallgic_examples_are_matrix_generated_and_frozen(example):
    root = Path(__file__).resolve().parents[1]
    gjf = root / "examples" / "gaussian_readallgic" / example / f"{example}.gjf"
    xyzin = root / "examples" / "gaussian_readallgic" / example / f"{example}.xyzin"

    text = gjf.read_text(encoding="utf-8")
    gic = "\n".join(section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC"))

    assert "#p hf/sto-3g opt=readallgic output=pickett" in text
    assert "SYMMETRY_MODE POINT_GROUP_PROJECTOR" in gic
    assert "LOCAL_EQUIVALENCE KIND=STRETCH" in gic
    if example == "sf6_octahedral":
        assert "TEMPLATE=OCTAHEDRAL" in gic
    assert "Str001 =" in text
    assert "(Frozen) =" in text


@pytest.mark.parametrize(
    ("name", "xyz", "expected_group", "expected_rank", "bridge_pairs"),
    (
        (
            "malonaldehyde_c2v_shared_proton",
            """9
malonaldehyde C2v proton-transfer transition structure
C -1.214535 -0.434752 0.000000
H -2.165903 -0.978889 0.000000
C 0.000000 -1.138148 0.000000
H 0.000000 -2.221955 0.000000
C 1.214535 -0.434752 0.000000
H 2.165903 -0.978889 0.000000
H 0.000000 1.220202 0.000000
O -1.300854 0.846345 0.000000
O 1.300854 0.846345 0.000000
""",
            "C2v",
            21,
            {(7, 8), (7, 9)},
        ),
        (
            "diborane_d2h_shared_hydrogens",
            """8
diborane D2h three-centre bridges
B -0.890000 0.000000 0.000000
B 0.890000 0.000000 0.000000
H 0.000000 0.980000 0.000000
H 0.000000 -0.980000 0.000000
H -1.440000 0.000000 1.050000
H -1.440000 0.000000 -1.050000
H 1.440000 0.000000 1.050000
H 1.440000 0.000000 -1.050000
""",
            "D2h",
            18,
            {(1, 3), (2, 3), (1, 4), (2, 4)},
        ),
    ),
)
def test_gicforge_shared_hydrogen_salc_basis_is_complete(
    tmp_path,
    name,
    xyz,
    expected_group,
    expected_rank,
    bridge_pairs,
):
    source = tmp_path / f"{name}.xyz"
    source.write_text(xyz, encoding="utf-8")
    xyzin = tmp_path / f"{name}.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    matrix = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)

    stretch_pairs = {
        tuple(sorted(primitive.atoms))
        for primitive in definition.primitives
        if primitive.family == "STRETCH"
    }
    assert bridge_pairs <= stretch_pairs
    assert definition.point_group == expected_group
    assert definition.target_rank == definition.rank == expected_rank
    assert len(definition.gics) == expected_rank
    assert np.linalg.matrix_rank(matrix, tol=1.0e-8) == expected_rank
    assert all(gic.irrep != "UNASSIGNED" for gic in definition.gics)
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"


def test_gicforge_pyrrole_c2v_projector_keeps_ring_coordinates(tmp_path):
    source = _test_molecule_path("pyrrole.inp")
    xyzin = tmp_path / "pyrrole.xyzin"
    gjf = tmp_path / "pyrrole.gjf"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    report_lines = gic_report_from_xyzin(xyzin)
    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)
    total_gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin, total_symmetric_only=True)
    gic = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "GIC")
    rpck = [gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"]
    oop = [gic for gic in definition.gics if gic.family == "OUT_OF_PLANE"]
    cyclic_bends = [gic for gic in definition.gics if gic.family == "CYCLIC_BEND"]

    assert definition.point_group == "C2v"
    assert definition.target_rank == 24
    assert definition.rank == 24
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert definition.symmetry_diagnostics.status == "APPLIED"
    assert "POINT_GROUP C2v" in gic
    assert "SYMMETRY_MODE POINT_GROUP_PROJECTOR" in gic
    assert [gic.name for gic in rpck] == ["A2RPck001", "B1RPck001"]
    assert [gic.irrep for gic in rpck] == ["A2", "B1"]
    assert [gic.irrep for gic in oop] == ["A2", "A2", "B1", "B1", "B1"]
    assert [gic.name for gic in cyclic_bends] == ["A1CyBe001", "B2CyBe001"]
    assert [gic.irrep for gic in cyclic_bends] == ["A1", "B2"]
    assert not any(
        any(token in name for token in ("RPck", "OuPl"))
        for name in total_symmetric_gic_names(definition)
    )
    assert any(line.startswith("A2RPck001(Frozen) =") for line in gaussian_lines)
    assert any(line.startswith("B1RPck001(Frozen) =") for line in gaussian_lines)
    assert any(
        line.startswith("A2RPck001(Frozen) =")
        for line in gaussian_gic_lines_from_xyzin(
            xyzin,
            freeze_non_total=True,
        )
    )
    assert not any("RPck" in line and "(Inactive)" in line for line in gaussian_lines)
    assert not any(line.startswith("QPck") for line in gaussian_lines)
    assert not any(line.startswith("PhiP") for line in gaussian_lines)
    assert not any("RPck" in line or "OuPl" in line for line in total_gaussian_lines)
    assert "Ring Puckering Diagnostics" in report_lines
    assert any(
        line.startswith("RING 1 ATOMS=")
        and "BOND_ORDERS=" in line
        and "MODEL=AROMATIC_LOCAL_OUT_OF_PLANE" in line
        and "PRIMITIVE=SOOP" in line
        and "WEIGHTING=LOCAL_SALC" in line
        for line in report_lines
    )
    assert any(
        "selective out-of-plane SOOP" in line and "frozen local frame" in line
        for line in report_lines
    )
    assert "Closed: YES" in report_lines

    write_gicforge_gaussian_input(xyzin, gjf, route="#p hf/sto-3g opt=readallgic")
    text = gjf.read_text(encoding="utf-8")
    assert "#p hf/sto-3g opt=readallgic output=pickett" in text
    assert "A1Str001(Value=" in text
    assert " = 0.707106781187*(R(1,4))+0.707106781187*(R(2,6))" in text
    assert "A1Str004(Value=" in text and " = R(1,2)" in text
    assert "A1CyBe001(Value=" in text
    assert "A2RPck001(Frozen)" in text
    assert "B1RPck001(Frozen)" in text
    assert "A2OuPl001(Frozen)" in text
    assert "B1OuPl003(Frozen)" in text
    assert "V0001(Inactive)" in text
    assert "Z(3)" in text
    assert "U(" not in text and "H(" not in text
    assert "A1Str001(Frozen)" not in text
    assert "A1CyBe001(Frozen)" not in text

    g16_gjf = tmp_path / "pyrrole_g16.gjf"
    write_gicforge_gaussian_input(
        xyzin,
        g16_gjf,
        route="#p hf/sto-3g opt=readallgic",
        g16_compatibility=True,
        total_symmetric_only=True,
    )
    g16_text = g16_gjf.read_text(encoding="utf-8")
    assert "RPck" not in g16_text
    assert "OuPl" not in g16_text
    assert "U(" not in g16_text and "H(" not in g16_text

    full_gjf = tmp_path / "pyrrole_full_chart.gjf"
    write_gicforge_gaussian_input(
        xyzin,
        full_gjf,
        route="#p hf/sto-3g opt=readallgic",
        total_symmetric_only=False,
    )
    assert "A2RPck001(Frozen)" in full_gjf.read_text(encoding="utf-8")


def test_gicforge_projector_handles_large_noncondensed_ring_puckering(tmp_path):
    source = _test_molecule_path("cyclottane.inp")
    xyzin = tmp_path / "cyclottane.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    rows = np.asarray(matrix.rows, dtype=float)
    rpck = [gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"]
    cyclic_bends = [gic for gic in definition.gics if gic.family == "CYCLIC_BEND"]

    assert definition.point_group == "C2"
    assert definition.target_rank == 66
    assert definition.rank == 66
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert definition.symmetry_diagnostics.status == "APPLIED"
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == 66
    assert len(rpck) == 5
    assert len(cyclic_bends) == 5
    assert not any(line.startswith("QPck") for line in gaussian_lines)
    assert not any(line.startswith("PhiP") for line in gaussian_lines)
    assert all(group.block == group.family for group in definition.symmetry_diagnostics.groups)


@pytest.mark.parametrize(
    (
        "molecule",
        "expected_group",
        "expected_rank",
        "expected_rpck_count",
        "expected_symmetry_method",
    ),
    [
        ("naphtalene.inp", "D2h", 48, 6, "POINT_GROUP_PROJECTOR"),
        ("phenantrene.inp", "C2v", 66, 9, "POINT_GROUP_PROJECTOR"),
        ("anthracene.inp", "D2h", 66, 9, "POINT_GROUP_PROJECTOR"),
        ("pyrene.inp", "D2h", 72, 8, "POINT_GROUP_PROJECTOR"),
        ("fluorene.inp", "C2v", 63, 8, "POINT_GROUP_PROJECTOR"),
    ],
)
def test_gicforge_projector_handles_fused_ring_corpus_without_fallback(
    tmp_path,
    molecule,
    expected_group,
    expected_rank,
    expected_rpck_count,
    expected_symmetry_method,
):
    source = _test_molecule_path(molecule)
    xyzin = tmp_path / f"{Path(molecule).stem}.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    rpck = [gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"]

    assert definition.point_group == expected_group
    assert definition.target_rank == expected_rank
    assert definition.rank == expected_rank
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == expected_symmetry_method
    assert definition.symmetry_diagnostics.status == "APPLIED"
    assert len(rpck) == expected_rpck_count
    assert all(gic.name.startswith(gic.irrep) for gic in rpck)
    if expected_symmetry_method == "POINT_GROUP_PROJECTOR":
        assert all(group.block == group.family for group in definition.symmetry_diagnostics.groups)


@pytest.mark.parametrize(
    (
        "molecule",
        "expected_group",
        "expected_rank",
        "expected_rpck_count",
        "expected_btfl_count",
        "expected_symmetry_method",
    ),
    [
        ("azulene.inp", "C2v", 48, 6, 1, "POINT_GROUP_PROJECTOR"),
        ("norbornane.inp", "C2v", 51, 3, 0, "POINT_GROUP_PROJECTOR"),
        ("norbornene.inp", "Cs", 45, 3, 0, "POINT_GROUP_PROJECTOR"),
        # The closed C2v primitive orbit now supports a complete rank-39
        # point-group projection; the former local fallback is no longer needed.
        ("norbornadiene.inp", "C2v", 39, 3, 0, "POINT_GROUP_PROJECTOR"),
        ("norcamphor.inp", "C1", 48, 3, 0, "LOCAL_BLOCK_SALC"),
    ],
)
def test_gicforge_projector_handles_bridged_and_nonbenzenoid_ring_probe(
    tmp_path,
    molecule,
    expected_group,
    expected_rank,
    expected_rpck_count,
    expected_btfl_count,
    expected_symmetry_method,
):
    source = _test_molecule_path(molecule)
    xyzin = tmp_path / f"{Path(molecule).stem}.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)
    rpck = [gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"]
    btfl = [gic for gic in definition.gics if gic.family == "BUTTERFLY"]

    assert definition.point_group == expected_group
    assert definition.target_rank == expected_rank
    assert definition.rank == expected_rank
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == expected_symmetry_method
    assert definition.symmetry_diagnostics.status == "APPLIED"
    assert len(rpck) == expected_rpck_count
    assert len(btfl) == expected_btfl_count
    assert not any(line.startswith("QPck") for line in gaussian_lines)
    assert not any(line.startswith("PhiP") for line in gaussian_lines)
    if expected_symmetry_method == "POINT_GROUP_PROJECTOR":
        assert all(group.block == group.family for group in definition.symmetry_diagnostics.groups)


def test_saccharin_fused_ring_projector_preserves_full_native_sonic_rank_and_link_contract(
    tmp_path,
):
    source = PUBLICATION_FIXTURES / "saccharin.xyz"
    xyzin = tmp_path / "saccharin.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        local_salc=True,
    )
    geometry = read_enriched_xyz(xyzin)
    coords = np.asarray(geometry.coordinates_angstrom, dtype=float)
    matrix = build_gic_b_matrix(definition, coordinates_angstrom=coords)
    parallel_matrix = build_gic_b_matrix(
        definition,
        coordinates_angstrom=coords,
        parallel_workers=4,
    )
    rows = np.asarray(matrix.rows, dtype=float)
    butterfly = tuple(gic for gic in definition.gics if gic.family == "BUTTERFLY")
    puckering = tuple(gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT")
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}

    assert definition.point_group == "Cs"
    assert len(definition.gics) == definition.rank == definition.target_rank == 45
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == 45
    assert np.asarray(parallel_matrix.rows) == pytest.approx(rows, abs=1.0e-13)
    assert parallel_matrix.sparse_rows == matrix.sparse_rows
    assert len(butterfly) == 1
    assert butterfly[0].irrep == "A''"
    assert butterfly[0].coefficients == ((butterfly[0].primitive_id, 1.0),)
    assert len(puckering) == 5
    assert all(gic.irrep == "A''" for gic in puckering)
    puckering_functions = [
        {primitive_by_id[primitive_id].function for primitive_id, _coefficient in gic.coefficients}
        for gic in puckering
    ]
    assert puckering_functions.count({"SOOP"}) == 5


    values = evaluate_gic_values(definition, coordinates_angstrom=coords)

    def evaluate_for_link(trial):
        return (
            evaluate_gic_values(definition, coordinates_angstrom=trial),
            np.asarray(
                build_gic_b_matrix(definition, coordinates_angstrom=trial).rows,
                dtype=float,
            ),
        )

    consumed = hybrid_internal_coordinate_step(
        definition,
        coords,
        values,
        evaluate_for_link,
    )
    assert consumed.converged
    assert consumed.cartesian_from_q.shape == (3 * len(geometry.atoms), 45)
    assert np.linalg.matrix_rank(consumed.cartesian_from_q, tol=1.0e-8) == 45

    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)
    butterfly_line = next(line for line in gaussian_lines if line.startswith("AppBtFl001"))
    assert "Z(" in butterfly_line


def test_equivalent_aromatic_rings_keep_special_modes_and_exclude_endocyclic_torsions(
    tmp_path,
):
    source = PUBLICATION_FIXTURES / "benzidine_baker.xyz"
    xyzin = tmp_path / "benzidine.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}
    ring_bonds = {
        tuple(sorted(pair))
        for ring in ((3, 7, 11, 8, 4, 13), (5, 9, 12, 10, 6, 14))
        for pair in zip(ring, (*ring[1:], ring[0]))
    }
    selected_primitives = {
        primitive_id
        for gic in definition.gics
        for primitive_id, _coefficient in gic.coefficients
    }
    selected_endocyclic_torsions = tuple(
        primitive
        for primitive_id, primitive in primitive_by_id.items()
        if primitive_id in selected_primitives
        and primitive.function == "D"
        and len(primitive.atoms) == 4
        and tuple(sorted(primitive.atoms[1:3])) in ring_bonds
    )

    assert definition.point_group == "D2"
    assert definition.rank == definition.target_rank == len(definition.gics) == 72
    assert Counter(gic.irrep for gic in definition.gics) == Counter(
        {"A": 18, "B1": 19, "B2": 19, "B3": 16}
    )
    assert sum(gic.family == "CYCLIC_BEND" for gic in definition.gics) == 6
    ring_gics = tuple(
        gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"
    )
    assert len(ring_gics) == 6
    assert Counter(gic.irrep for gic in ring_gics) == Counter(
        {"A": 1, "B1": 2, "B2": 2, "B3": 1}
    )
    assert all(
        primitive_by_id[primitive_id].function == "SOOP"
        for gic in ring_gics
        for primitive_id, _coefficient in gic.coefficients
    )
    assert not selected_endocyclic_torsions
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    rows = np.asarray(matrix.rows, dtype=float)
    ring_indices = tuple(
        index
        for index, gic in enumerate(definition.gics)
        if gic.family == "RING_PUCKER_COMPONENT"
    )
    assert min(float(np.linalg.norm(rows[index])) for index in ring_indices) > 0.1
    singular_values = np.linalg.svd(rows, compute_uv=False)
    assert float(singular_values[0] / singular_values[-1]) < 100.0


def test_projector_identity_preserves_oriented_torsion_and_out_of_plane_sources():
    identity = GICPointGroupOperation(
        "E",
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (1, 2, 3, 4),
    )
    primitives = (
        GICPrimitive("D1", "BtFl0001", "BUTTERFLY", "D", (4, 2, 1, 3)),
        GICPrimitive(
            "U1",
            "RPck0001",
            "RING_PUCKER_COMPONENT",
            "U",
            (2, 4, 1, 3),
        ),
        GICPrimitive("U2", "OuPl0001", "OUT_OF_PLANE", "U", (2, 4, 1, 3)),
    )
    for primitive in primitives:
        one_primitive = (primitive,)
        key_index = _primitive_projector_key_index(one_primitive)
        assert key_index is not None
        transform = _operation_primitive_transform(
            one_primitive,
            operation=identity,
            primitive_key_index=key_index,
        )
        assert transform is not None
        np.testing.assert_allclose(transform, np.eye(1), atol=1.0e-14)


def test_gicforge_projector_handles_spiro_ring_probe(tmp_path):
    source = _test_molecule_path("spiro.inp")
    xyzin = tmp_path / "spiro.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)
    spiro = [gic for gic in definition.gics if gic.family == "SPIRO_BEND"]
    rpck = [gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"]

    assert definition.point_group == "C2"
    assert definition.target_rank == 87
    assert definition.rank == 87
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert definition.symmetry_diagnostics.status == "APPLIED"
    assert len(spiro) == 3
    assert len(rpck) == 6
    assert all(gic.name.startswith(gic.irrep) for gic in spiro + rpck)
    assert any("Spir" in line for line in gaussian_lines)
    assert not any(line.startswith("QPck") for line in gaussian_lines)
    assert not any(line.startswith("PhiP") for line in gaussian_lines)
    assert all(group.block == group.family for group in definition.symmetry_diagnostics.groups)


def test_gicforge_projector_handles_cubane_oh_without_rank_loss(tmp_path):
    source = _test_molecule_path("cubane.inp")
    xyzin = tmp_path / "cubane.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    rows = np.asarray(matrix.rows, dtype=float)

    assert definition.point_group == "Oh"
    assert definition.target_rank == 42
    assert definition.rank == 42
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert definition.symmetry_diagnostics.status == "APPLIED"
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == 42
    families = {group.family for group in definition.symmetry_diagnostics.groups}
    assert {"BUTTERFLY", "CYCLIC_BEND"}.issubset(families)


def test_unused_interaction_centers_do_not_replace_full_rank_cubane_sonics(tmp_path):
    source = _test_molecule_path("cubane.inp")
    xyzin = tmp_path / "cubane.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    centers = write_interaction_center_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    rows = np.asarray(build_gic_b_matrix_from_xyzin(xyzin).rows, dtype=float)

    assert centers.centers
    assert not centers.interactions
    assert definition.backend == "matrix-smith-soop-mixed.v1"
    assert definition.rank == definition.target_rank == 42
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == 42


def test_gicforge_ferrocene_uses_metal_ring_center_coordinates(tmp_path):
    source = _test_molecule_path("ferrocene.inp")
    xyzin = tmp_path / "ferrocene.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    centers = write_interaction_center_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)
    symmetry_section = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "SYMMETRY")
    rows = np.asarray(matrix.rows, dtype=float)

    ring_center_ids = {
        center.identifier for center in centers.centers if center.kind == "RING_CENTER"
    }
    center_atom_primitives = tuple(
        primitive
        for primitive in definition.primitives
        if primitive.family == "CENTER_ATOM_DISTANCE"
    )
    center_atom_gics = tuple(gic for gic in definition.gics if gic.family == "CENTER_ATOM_DISTANCE")
    haptic_translation_gics = tuple(
        gic for gic in definition.gics if gic.family == "FRAG_TRANSLATION"
    )
    haptic_orientation_gics = tuple(
        gic for gic in definition.gics if gic.family == "FRAG_ORIENTATION"
    )
    ordinary_metal_primitives = tuple(
        primitive
        for primitive in definition.primitives
        if primitive.family
        in {
            "STRETCH",
            "BEND",
            "CYCLIC_BEND",
            "TORSION",
            "OUT_OF_PLANE",
            "IMPROPER_DIHEDRAL",
            "LINEAR_BEND",
        }
        and 2 in primitive.atoms
    )

    assert definition.point_group == "D5h"
    assert any(line == "POINT_GROUP D5h" for line in symmetry_section)
    assert sum(1 for line in symmetry_section if " LABEL=" in line and "PERMUTATION=" in line) == 20
    _assert_symmetry_operations_closed(symmetry_section)
    assert definition.target_rank == 57
    assert definition.rank == 57
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == 57
    assert len(center_atom_primitives) == 2
    assert len(center_atom_gics) == 2
    assert not ordinary_metal_primitives
    assert len(haptic_translation_gics) == 6
    assert len(haptic_orientation_gics) == 3
    assert {primitive.refs[0] for primitive in center_atom_primitives} == ring_center_ids
    assert all(primitive.ref_atoms == (2,) for primitive in center_atom_primitives)
    assert {"A1'", "A2''"} == {gic.irrep for gic in center_atom_gics}
    assert any("(X(1)+X(3)+X(6)+X(5)+X(4))/5" in line for line in gaussian_lines)
    assert any("(X(7)+X(8)+X(9)+X(10)+X(11))/5" in line for line in gaussian_lines)


def test_gicforge_eta3_uses_one_haptic_center_without_metal_donor_spokes(tmp_path):
    source = tmp_path / "eta3_allyl.xyz"
    source.write_text(
        """7
eta3 allyl
Ni 0.0 -1.50 0.0
C -1.20 0.0 0.0
C 0.0 0.70 0.0
C 1.20 0.0 0.0
H -2.10 0.60 0.0
H 0.0 1.78 0.0
H 2.10 0.60 0.0
""",
        encoding="utf-8",
    )
    xyzin = tmp_path / "eta3_allyl.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    centers = write_interaction_center_section(
        xyzin,
        haptic_interactions=(
            HapticInteractionRequest(
                metal_atom=1,
                donor_atoms=(2, 3, 4),
                effective_order=0.30,
                source="TEST_ETA3",
            ),
        ),
    )
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    rows = np.asarray(build_gic_b_matrix_from_xyzin(xyzin).rows, dtype=float)

    haptic_center = next(center for center in centers.centers if center.kind == "HAPTIC_CENTER")
    ordinary_metal_primitives = tuple(
        primitive
        for primitive in definition.primitives
        if primitive.family in {"STRETCH", "BEND", "TORSION", "OUT_OF_PLANE", "LINEAR_BEND"}
        and 1 in primitive.atoms
    )
    haptic_translations = tuple(gic for gic in definition.gics if gic.family == "FRAG_TRANSLATION")
    center_distance_gics = tuple(
        gic for gic in definition.gics if gic.family == "CENTER_ATOM_DISTANCE"
    )

    assert haptic_center.atoms == (2, 3, 4)
    assert haptic_center.hapticity == 3
    assert not ordinary_metal_primitives
    assert len(center_distance_gics) == 1
    assert len(haptic_translations) == 3
    assert definition.rank == definition.target_rank == 15
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == 15
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"


def test_gicforge_staggered_ferrocene_d5d_projector_closes_b_rank(tmp_path):
    source = _test_molecule_path("ferrocene_staggered.inp")
    xyzin = tmp_path / "ferrocene_staggered.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    centers = write_interaction_center_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    symmetry_section = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "SYMMETRY")
    rows = np.asarray(matrix.rows, dtype=float)
    ring_centers = tuple(center for center in centers.centers if center.kind == "RING_CENTER")
    haptic_translation_gics = tuple(
        gic for gic in definition.gics if gic.family == "FRAG_TRANSLATION"
    )
    haptic_orientation_gics = tuple(
        gic for gic in definition.gics if gic.family == "FRAG_ORIENTATION"
    )
    center_distance_gics = tuple(
        gic for gic in definition.gics if gic.family == "CENTER_ATOM_DISTANCE"
    )

    assert definition.point_group == "D5d"
    assert any(line == "POINT_GROUP D5d" for line in symmetry_section)
    assert sum(1 for line in symmetry_section if " LABEL=" in line and "PERMUTATION=" in line) == 20
    _assert_symmetry_operations_closed(symmetry_section)
    assert definition.target_rank == 57
    assert definition.rank == 57
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert np.linalg.matrix_rank(rows, tol=1.0e-8) == 57
    assert [center.atoms for center in ring_centers] == [(1, 3, 6, 5, 4), (7, 8, 9, 10, 11)]
    assert len(center_distance_gics) == 2
    assert len(haptic_translation_gics) == 6
    assert len(haptic_orientation_gics) == 3
    assert {"A1g", "A2u"} == {gic.irrep for gic in center_distance_gics}


def test_gicforge_point_group_projector_handles_c3v_degenerate_irrep():
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{idx:03d}",
            name=f"Str{idx:04d}",
            family="STRETCH",
            function="R",
            atoms=(1, idx + 1),
        )
        for idx in range(1, 4)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C3v",
        symmetrize=False,
        target_rank=3,
        rank=3,
        candidate_count=3,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 4,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
    )
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    operations = (
        GICPointGroupOperation("E", identity, (1, 2, 3, 4)),
        GICPointGroupOperation("C3z^1", identity, (1, 3, 4, 2)),
        GICPointGroupOperation("C3z^2", identity, (1, 4, 2, 3)),
        GICPointGroupOperation("sigma_v_3_0", identity, (1, 2, 4, 3)),
        GICPointGroupOperation("sigma_v_3_1", identity, (1, 4, 3, 2)),
        GICPointGroupOperation("sigma_v_3_2", identity, (1, 3, 2, 4)),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("N", "H", "H", "H"),
        symmetry_operations=operations,
    )

    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert [gic.name for gic in symmetrized.gics] == [
        "A1Str001",
        "EStr001",
        "EStr002",
    ]
    assert [gic.irrep for gic in symmetrized.gics] == ["A1", "E", "E"]
    assert total_symmetric_gic_names(symmetrized) == ("A1Str001",)


def test_gicforge_point_group_projector_handles_dnd_even_group():
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{idx:03d}",
            name=f"Str{idx:04d}",
            family="STRETCH",
            function="R",
            atoms=(1, idx + 1),
        )
        for idx in range(1, 5)
    )
    definition = GICDefinition(
        backend="test",
        point_group="D2d",
        symmetrize=False,
        target_rank=4,
        rank=4,
        candidate_count=4,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 5,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("C", "H", "H", "H", "H"),
        symmetry_operations=_d2d_stretch_operations(),
    )

    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert Counter(gic.irrep for gic in symmetrized.gics) == Counter({"A1": 1, "B2": 1, "E": 2})
    assert total_symmetric_gic_names(symmetrized) == ("A1Str001",)


def test_gicforge_d2d_character_rows_are_distinct_and_orthonormal():
    operations = _d2d_stretch_operations()
    characters = dict(
        irrep_characters_for_operations(
            tuple(operation.label for operation in operations),
            "D2d",
            operation_matrices=tuple(operation.rotation for operation in operations),
        )
    )

    assert tuple(characters) == ("A1", "A2", "B1", "B2", "E")
    assert characters["A2"] != characters["B1"]
    _assert_character_rows_orthonormal(characters, group_order=len(operations))


def test_gicforge_d2d_cyclobutane_closes_every_irrep_subspace(tmp_path):
    source = tmp_path / "cyclobutane.xyz"
    source.write_text(
        """12
cyclobutane D2d HF/STO-3G
C  0.3052027056  0.9819017665 -0.3840504995
C  1.0538866792 -0.2810994811  0.1228026268
C -0.3079136407 -0.9500714398  0.4553328574
C -1.0511757413  0.2492691517 -0.1940849852
H  0.4252900701  1.8457658676  0.2640500369
H  0.5332391064  1.2771976947 -1.4046494544
H  1.6107099173 -0.7959206842 -0.6554155091
H  1.7108208157 -0.1200682655  0.9732901271
H -0.4791077137 -1.9127791339 -0.0187019416
H -0.4931961515 -1.0484495156  1.5214982333
H -1.5428038339 -0.0013956642 -1.1301327595
H -1.7649522100  0.7556497057  0.4500612649
""",
        encoding="utf-8",
    )
    xyzin = tmp_path / "cyclobutane.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    matrix = build_gic_b_matrix_from_xyzin(xyzin)

    assert definition.point_group == "D2d"
    assert definition.rank == 30
    assert np.linalg.matrix_rank(np.asarray(matrix.rows), tol=1.0e-8) == 30
    assert Counter(matrix.irreps) == Counter({"A1": 6, "A2": 2, "B1": 3, "B2": 5, "E": 14})
    assert [
        (gic.name, gic.irrep)
        for gic in definition.gics
        if gic.family == "RING_PUCKER_COMPONENT"
    ] == [("A1RPck001", "A1")]


def test_gicforge_d2d_allene_couples_the_complete_angular_subspace(tmp_path):
    source = tmp_path / "allene.xyz"
    source.write_text(
        """7
allene D2d
C  0.000000  0.000000  0.000000
C  0.000000  1.319870  0.000000
C  0.000000 -1.319870  0.000000
H  0.935437 -1.860075  0.000000
H -0.935437 -1.860075  0.000000
H  0.000000  1.860075  0.935437
H  0.000000  1.860075 -0.935437
""",
        encoding="utf-8",
    )
    xyzin = tmp_path / "allene.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    matrix = build_gic_b_matrix_from_xyzin(xyzin)

    assert definition.point_group == "D2d"
    assert definition.rank == definition.target_rank == 15
    assert np.linalg.matrix_rank(np.asarray(matrix.rows), tol=1.0e-8) == 15
    assert Counter(gic.irrep for gic in definition.gics) == Counter(
        {"A1": 3, "B1": 1, "B2": 3, "E": 8}
    )
    assert Counter(gic.family for gic in definition.gics) == Counter(
        {"STRETCH": 6, "COUPLED_ANGULAR": 9}
    )
    primitive_by_id = {
        primitive.identifier: primitive for primitive in definition.primitives
    }
    for gic in definition.gics:
        if gic.family != "COUPLED_ANGULAR":
            continue
        functions = {
            primitive_by_id[primitive_id].function
            for primitive_id, _coefficient in gic.coefficients
        }
        assert functions <= {"A", "L", "D", "SOOP"}
        assert "U" not in functions and "IMPD" not in functions


def test_gicforge_point_group_projector_handles_tetrahedral_stretches():
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{idx:03d}",
            name=f"Str{idx:04d}",
            family="STRETCH",
            function="R",
            atoms=(1, idx + 1),
        )
        for idx in range(1, 5)
    )
    definition = GICDefinition(
        backend="test",
        point_group="Td",
        symmetrize=False,
        target_rank=4,
        rank=4,
        candidate_count=4,
        reference_coordinates_angstrom=tuple(map(tuple, _tetrahedral_methane_coordinates())),
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("C", "H", "H", "H", "H"),
        symmetry_operations=_tetrahedral_operations(),
    )

    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert [gic.name for gic in symmetrized.gics] == [
        "A1Str001",
        "T2Str001",
        "T2Str002",
        "T2Str003",
    ]
    assert [gic.irrep for gic in symmetrized.gics] == ["A1", "T2", "T2", "T2"]
    assert total_symmetric_gic_names(symmetrized) == ("A1Str001",)


def test_gicforge_projector_symmetrizes_special_fragment_center_atom_coordinates():
    primitives = (
        GICPrimitive(
            "P001",
            "FCAt0001",
            "FRAG_CENTER_ATOM_DISTANCE",
            "FCA_DIST",
            (1, 2),
            ref_atoms=(3,),
        ),
        GICPrimitive(
            "P002",
            "FCAt0002",
            "FRAG_CENTER_ATOM_DISTANCE",
            "FCA_DIST",
            (4, 5),
            ref_atoms=(6,),
        ),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C2",
        symmetrize=False,
        target_rank=2,
        rank=2,
        candidate_count=2,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 6,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
    )
    operations = (
        GICPointGroupOperation(
            "E",
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (1, 2, 3, 4, 5, 6),
        ),
        GICPointGroupOperation(
            "C2z^1",
            ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            (4, 5, 6, 1, 2, 3),
        ),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("O", "H", "H", "O", "H", "H"),
        symmetry_operations=operations,
    )

    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert [gic.name for gic in symmetrized.gics] == ["AFCAt001", "BFCAt001"]
    assert [gic.irrep for gic in symmetrized.gics] == ["A", "B"]
    assert symmetrized.symmetry_diagnostics.groups[0].block == ("SPECIAL_FRAGMENT_CENTER_ATOM")
    assert total_symmetric_gic_names(symmetrized) == ("AFCAt001",)


def test_gicforge_projector_symmetrizes_butterfly_without_torsion_mixing():
    primitives = (
        GICPrimitive("P001", "BtFl0001", "BUTTERFLY", "D", (1, 2, 3, 4)),
        GICPrimitive("P002", "BtFl0002", "BUTTERFLY", "D", (5, 6, 7, 8)),
        GICPrimitive("P003", "Tors0001", "TORSION", "D", (1, 3, 4, 2)),
        GICPrimitive("P004", "Tors0002", "TORSION", "D", (5, 7, 8, 6)),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C2",
        symmetrize=False,
        target_rank=4,
        rank=4,
        candidate_count=4,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 8,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
    )
    operations = (
        GICPointGroupOperation(
            "E",
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            tuple(range(1, 9)),
        ),
        GICPointGroupOperation(
            "C2z^1",
            ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            (5, 6, 7, 8, 1, 2, 3, 4),
        ),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("C",) * 8,
        symmetry_operations=operations,
    )

    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert [
        (group.block, group.family, group.output_gics)
        for group in symmetrized.symmetry_diagnostics.groups
    ] == [
        ("BUTTERFLY", "BUTTERFLY", ("ABtFl001", "BBtFl001")),
        ("TORSION", "TORSION", ("ATors001", "BTors001")),
    ]
    assert [gic.irrep for gic in symmetrized.gics] == ["A", "B", "A", "B"]
    assert total_symmetric_gic_names(symmetrized) == ("ABtFl001", "ATors001")


def test_gicforge_projector_symmetrizes_special_fragment_orientation_components():
    primitives = (
        GICPrimitive(
            "P001",
            "FRot0001",
            "FRAG_ORIENTATION",
            "FROT",
            (1, 2),
            mode=0,
            ref_atoms=(3, 4),
            frame_atoms=(1, 2),
            ref_frame_atoms=(3, 4),
        ),
        GICPrimitive(
            "P002",
            "FRot0002",
            "FRAG_ORIENTATION",
            "FROT",
            (1, 2),
            mode=2,
            ref_atoms=(3, 4),
            frame_atoms=(1, 2),
            ref_frame_atoms=(3, 4),
        ),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C2",
        symmetrize=False,
        target_rank=2,
        rank=2,
        candidate_count=2,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 4,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
    )
    operations = (
        GICPointGroupOperation(
            "E",
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (1, 2, 3, 4),
        ),
        GICPointGroupOperation(
            "C2z^1",
            ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            (1, 2, 3, 4),
        ),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("C", "H", "C", "H"),
        symmetry_operations=operations,
    )

    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert symmetrized.symmetry_diagnostics.groups[0].block == "SPECIAL_FRAGMENT_ORIENTATION"
    assert [gic.name for gic in symmetrized.gics] == ["AFRot001", "BFRot001"]
    assert [gic.irrep for gic in symmetrized.gics] == ["A", "B"]
    assert total_symmetric_gic_names(symmetrized) == ("AFRot001",)


def test_smith_semantic_parser_separates_protect_and_observable_layers():
    contract = parse_semantic_coordinate_lines(
        [
            "SCHEMA smith.semantic.v1",
            "PROTECT {",
            "  oh = DISTANCE(1,2)",
            "  ring = RING_PUCKERING(1,2,3,4,5,6)",
            "}",
            "OBSERVABLE {",
            "  inv = INVERSE_DISTANCE(oh)",
            "  pt = PROTON_TRANSFER(oh, oh)",
            "}",
        ]
    )

    assert [coordinate.identifier for coordinate in contract.protect_coordinates] == [
        "oh",
        "ring",
    ]
    assert [coordinate.semantic_type for coordinate in contract.observable_coordinates] == [
        "INVERSE_DISTANCE",
        "PROTON_TRANSFER",
    ]
    assert any("PROTECT oh" in line for line in semantic_preview_lines(contract))
    functions = semantic_observable_function_definitions(contract)
    assert [definition.operator for definition in functions] == ["INVERSE_DISTANCE", "DIFFERENCE"]


def test_smith_semantic_parser_rejects_duplicates_and_raw_observable_atoms():
    with pytest.raises(GICForgeContractError, match="row-equivalent"):
        parse_semantic_coordinate_lines(
            [
                "PROTECT {",
                "  a = DISTANCE(1,2)",
                "  b = DISTANCE(2,1)",
                "}",
            ]
        )
    with pytest.raises(GICForgeContractError, match="raw atom indices"):
        parse_semantic_coordinate_lines(
            [
                "PROTECT {",
                "  oh = DISTANCE(1,2)",
                "}",
                "OBSERVABLE {",
                "  bad = INVERSE_DISTANCE(1)",
                "}",
            ]
        )


def test_smith_semantic_protect_substitutes_automatic_coordinate(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "\n".join(
            [
                "3",
                "water semantic protect",
                "O 0.000000 0.000000 0.000000",
                "H 0.000000 0.000000 0.960000",
                "H 0.900000 0.000000 -0.240000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    replace_section(
        xyzin,
        "SMITH_SEMANTIC",
        [
            "SCHEMA smith.semantic.v1",
            "PROTECT {",
            "  oh = DISTANCE(1,2)",
            "}",
            "OBSERVABLE {",
            "  inv_oh = INVERSE_DISTANCE(oh)",
            "}",
        ],
    )

    definition = write_gicforge_build_sections(xyzin)
    reread = read_gic_definition_from_xyzin(xyzin)
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    user_primitives = [
        primitive for primitive in definition.primitives if primitive.semantic_id == "oh"
    ]

    assert user_primitives
    assert user_primitives[0].provenance == "USER"
    assert len(matrix.rows) == definition.rank
    assert definition.semantic_grammar_version == "smith.semantic.v1"
    assert any("SEMANTIC_SUBSTITUTION USER=oh" in line for line in definition.semantic_diagnostics)
    assert reread.semantic_grammar_version == "smith.semantic.v1"


def test_smith_semantic_protected_prefix_reports_rank_incompatibility():
    coords = np.asarray(
        [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
        ],
        dtype=float,
    )
    candidates = (
        GICPrimitive(
            identifier="PU001",
            name="UserA",
            family="STRETCH",
            function="R",
            atoms=(1, 2),
            provenance="USER",
            semantic_id="a",
            semantic_type="DISTANCE",
        ),
        GICPrimitive(
            identifier="PU002",
            name="UserB",
            family="STRETCH",
            function="R",
            atoms=(1, 3),
            provenance="USER",
            semantic_id="b",
            semantic_type="DISTANCE",
        ),
    )

    with pytest.raises(GICForgeContractError, match="protected special primitive set exceeds"):
        _select_ranked_primitives_with_diagnostics(
            candidates,
            coords,
            target_rank=1,
            rank_tolerance=1.0e-10,
        )


def test_salc_path_diagnostics_detects_pivot_changes_and_aligns_subspace():
    primitives = (
        GICPrimitive(identifier="P001", name="P001", family="BEND", function="A", atoms=(1, 2, 3)),
        GICPrimitive(identifier="P002", name="P002", family="BEND", function="A", atoms=(1, 2, 4)),
    )

    def definition(rows: tuple[tuple[float, float], tuple[float, float]]) -> GICDefinition:
        return GICDefinition(
            backend="test",
            point_group="C3v",
            symmetrize=True,
            target_rank=2,
            rank=2,
            candidate_count=2,
            reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 4,
            primitives=primitives,
            gics=(
                FrozenGIC(
                    identifier="GIC001",
                    name="EBend001",
                    family="BEND",
                    irrep="E",
                    primitive_id="P001",
                    gaussian_expression="LINEAR_COMBINATION",
                    coefficients=(("P001", rows[0][0]), ("P002", rows[0][1])),
                ),
                FrozenGIC(
                    identifier="GIC002",
                    name="EBend002",
                    family="BEND",
                    irrep="E",
                    primitive_id="P002",
                    gaussian_expression="LINEAR_COMBINATION",
                    coefficients=(("P001", rows[1][0]), ("P002", rows[1][1])),
                ),
            ),
        )

    previous = definition(((1.0, 0.0), (0.0, 1.0)))
    current = definition(((0.0, 1.0), (-1.0, 0.0)))

    diagnostics = salc_path_diagnostics((previous, current))
    assert diagnostics.messages == ("step 1 ('BEND', 'E'): SALC gauge pivot changed",)
    assert diagnostics.steps[0].min_subspace_overlap == pytest.approx(1.0)
    aligned, singular_values = procrustes_align_salc_matrix(
        np.eye(2, dtype=float),
        np.asarray([[0.0, 1.0], [-1.0, 0.0]], dtype=float),
    )
    assert singular_values == pytest.approx((1.0, 1.0))
    assert aligned == pytest.approx(np.eye(2, dtype=float))


def test_symmetry_operation_margins_report_near_threshold_operations():
    operations = (
        GICPointGroupOperation(
            label="E",
            rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            permutation=(1, 2),
        ),
        GICPointGroupOperation(
            label="C2",
            rotation=((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            permutation=(2, 1),
        ),
    )
    max_residual, min_margin, near_threshold = _symmetry_operation_margins(
        operations,
        reference_coordinates_angstrom=((0.5, 0.0, 0.0), (-0.5 + 9.0e-4, 0.0, 0.0)),
    )

    assert max_residual == pytest.approx(9.0e-4)
    assert min_margin == pytest.approx(1.0e-4)
    assert near_threshold == ("C2:0.0009",)


def test_ring_substituent_detachment_and_local_frame_reattachment_are_general():
    phase = 2.0 * np.pi * np.arange(6, dtype=float) / 6.0
    ring = np.column_stack(
        (1.45 * np.cos(phase), 1.45 * np.sin(phase), 0.18 * (-1.0) ** np.arange(6))
    )
    coordinates = np.vstack(
        (
            ring,
            ring[0] + (np.asarray((1.05, 0.20, 0.65))),
            ring[0] + (np.asarray((1.55, 0.40, 0.95))),
            ring[0] + (np.asarray((0.35, -0.65, 0.90))),
            ring[0] + (np.asarray((0.20, 0.75, -0.80))),
            ring[0] + (np.asarray((-0.50, 0.20, 1.10))),
            ring[0] + (np.asarray((-1.00, 0.35, 1.25))),
            ring[0] + (np.asarray((-0.75, -0.40, 1.05))),
            0.5 * (ring[1] + ring[4]) + (np.asarray((0.0, 0.0, 0.45))),
        )
    )
    bonds = [(index, (index + 1) % 6) for index in range(6)]
    bonds += [(0, 6), (6, 7), (0, 8), (0, 9)]
    bonds += [(0, 10), (10, 11), (11, 12), (12, 0)]
    bonds += [(1, 13), (13, 4)]
    plan = detach_ring_substituents(
        coordinates,
        bonds,
        tuple(range(6)),
        protected_atoms=(*range(6), 10, 11, 12),
    )

    assert tuple(component.atoms for component in plan.components) == (
        (6, 7),
        (8,),
        (9,),
        (10, 11, 12),
    )
    assert 10 not in plan.core_atoms  # a mono-anchor spiro ring moves rigidly
    assert 13 in plan.core_atoms  # two-anchor bridge

    deformed = coordinates.copy()
    deformed[:6, 0] *= 0.92
    deformed[:6, 1] *= 1.08
    deformed[:6, 2] += 0.14 * np.sin(phase)
    reattached = reposition_ring_substituents(plan, deformed)
    assert substituent_rigidity_error(plan, reattached) < 2.0e-15
    assert (
        np.linalg.det(
            np.column_stack(
                (
                    reattached[6] - reattached[0],
                    reattached[8] - reattached[0],
                    reattached[9] - reattached[0],
                )
            )
        )
        * np.linalg.det(
            np.column_stack(
                (
                    coordinates[6] - coordinates[0],
                    coordinates[8] - coordinates[0],
                    coordinates[9] - coordinates[0],
                )
            )
        )
        > 0.0
    )


@pytest.mark.parametrize("ring_size", range(4, 9))
def test_general_cp_reconstruction_accepts_original_target_for_ring_sizes(ring_size):
    phase = 2.0 * np.pi * np.arange(ring_size, dtype=float) / ring_size
    reference = np.column_stack(
        (
            1.55 * np.cos(phase),
            1.55 * np.sin(phase),
            0.16 * np.cos(2.0 * phase) + 0.05 * np.sin(3.0 * phase),
        )
    )
    target = cremer_pople_cartesian_components(reference)
    result = reconstruct_ring_from_cp(reference, target)
    assert result.converged
    assert result.cp_residual_norm_angstrom < 2.0e-8
    assert result.maximum_bond_error_angstrom < 2.0e-9


@pytest.mark.parametrize("ring_size", range(4, 17))
def test_general_cp_cartesian_jacobian_matches_finite_differences(ring_size):
    phase = 2.0 * np.pi * np.arange(ring_size, dtype=float) / ring_size
    coordinates = np.column_stack(
        (
            1.4 * np.cos(phase) + 0.07 * np.sin(3.0 * phase),
            1.2 * np.sin(phase) + 0.04 * np.cos(4.0 * phase),
            0.18 * np.cos(2.0 * phase) + 0.06 * np.sin(3.0 * phase + 0.2),
        )
    )
    centered = coordinates - coordinates.mean(axis=0)
    fundamental = 2.0 * np.pi * np.arange(ring_size) / ring_size
    sine = np.sum(centered * np.sin(fundamental)[:, None], axis=0)
    cosine = np.sum(centered * np.cos(fundamental)[:, None], axis=0)
    reference_normal = np.cross(sine, cosine)
    reference_normal /= np.linalg.norm(reference_normal)
    analytic = cremer_pople_cartesian_jacobian(
        coordinates,
        reference_normal=reference_normal,
    )
    numerical = np.zeros_like(analytic)
    step = 1.0e-6
    for column in range(coordinates.size):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[column] += step
        minus[column] -= step
        numerical[:, column] = (
            cremer_pople_cartesian_components(
                plus.reshape(coordinates.shape),
                reference_normal=reference_normal,
            )
            - cremer_pople_cartesian_components(
                minus.reshape(coordinates.shape),
                reference_normal=reference_normal,
            )
        ) / (2.0 * step)
    assert analytic == pytest.approx(numerical, abs=2.0e-8)
