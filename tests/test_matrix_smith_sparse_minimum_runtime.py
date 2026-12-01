"""Sparse MINIMUM invariants independent of dense audit machinery."""

import numpy as np
import pytest

from matrix_smith.bmatrix import SparseBMatrix, SparseBRow
from matrix_smith.evaluation import compiled_smith_plan_from_payload, compiled_smith_plan_payload
from matrix_smith.cache import (
    load_compiled_plan,
    load_sparse_b_matrix,
    prune_smith_cache,
    store_compiled_plan,
    store_sparse_b_matrix,
)
from matrix_smith.models import FrozenGIC, GICDefinition, GICPrimitive
from matrix_oracle import OptimizationChartAssessor, SelectiveTopologyTracker
from matrix_oracle.perception_workflow import PerceptionWorkflow
from matrix_smith.minimum_sparse_certificate import certify_minimum_sparse_rows
from matrix_smith.minimum_sparse_certificate import IncrementalSupportMatcher


def test_sparse_minimum_certificate_and_csr_handoff_do_not_materialize_dense_rows():
    matrix = SparseBMatrix(
        rows=(
            SparseBRow(6, ((0, 1.0), (3, -1.0))),
            SparseBRow(6, ((1, 2.0),)),
            SparseBRow(6, ((2, 3.0), (5, 1.0))),
        ),
        column_count=6,
        row_labels=("stretch", "bend", "contact"),
    )
    certificate = certify_minimum_sparse_rows(matrix, expected_rank=3)
    restored = SparseBMatrix.from_csr_payload(matrix.csr_payload())

    assert certificate.status == "PASS"
    assert restored.csr_arrays()[0].tolist() == matrix.csr_arrays()[0].tolist()
    assert restored.row_labels == matrix.row_labels


def test_incremental_matcher_reuses_prefix_and_finds_augmenting_path():
    matcher = IncrementalSupportMatcher.empty(3)
    prefix = matcher.extend((SparseBRow(3, ((0, 1.0), (1, 1.0))),))
    assert prefix is not None and prefix.rank == 1

    extended = prefix.extend((SparseBRow(3, ((0, 1.0),)),))
    assert extended is not None and extended.rank == 2
    assert extended.column_to_row[0] == 1
    assert extended.column_to_row[1] == 0

    assert extended.extend((SparseBRow(3, ((0, 2.0),)),)) is None

    deficient = SparseBMatrix(
        (SparseBRow(2, ((0, 1.0),)), SparseBRow(2, ((0, 2.0),))), 2
    )
    certificate = certify_minimum_sparse_rows(deficient, expected_rank=2)
    assert certificate.first_unmatchable_rows == (0, 1)
    assert certificate.hall_deficient_rows == (0, 1)


def test_sparse_matrix_updates_only_rows_touching_moved_atoms():
    matrix = SparseBMatrix(
        (SparseBRow(6, ((0, 1.0),)), SparseBRow(6, ((4, 2.0),))), 6
    )
    assert matrix.rows_touching_atoms((1,)) == (1,)
    updated = matrix.replace_rows({1: SparseBRow(6, ((5, 3.0),))})
    assert updated.rows[0] == matrix.rows[0]
    assert updated.rows[1].entries == ((5, 3.0),)


def test_many_contact_domains_keep_incremental_matching_sparse():
    domains = 128
    matcher = IncrementalSupportMatcher.empty(6 * domains)
    for domain in range(domains):
        rows = tuple(
            SparseBRow(6 * domains, ((6 * domain + axis, 1.0),))
            for axis in range(6)
        )
        matcher = matcher.extend(rows)
        assert matcher is not None
    assert matcher.rank == 6 * domains
    repaired = matcher.invalidate_columns(range(6 * 37, 6 * 38))
    assert repaired.rank == 6 * (domains - 1)


@pytest.mark.parametrize("shape", ((1, 64), (64, 1), (17, 103), (103, 17)))
def test_native_csr_products_match_dense_random_rectangular_matrices(shape):
    rng = np.random.default_rng(7319 + shape[0] + shape[1])
    row_count, column_count = shape
    dense = np.zeros(shape)
    data = []; indices = []; indptr = [0]
    for row in range(row_count):
        count = 0 if row % 11 == 0 else min(5, column_count)
        columns = rng.integers(0, column_count, size=count)  # duplicates are intentional
        values = rng.normal(size=count)
        for column, value in zip(columns, values, strict=True):
            data.append(value); indices.append(column); dense[row, column] += value
        indptr.append(len(data))
    matrix = SparseBMatrix.from_csr(
        np.asarray(data), np.asarray(indices), np.asarray(indptr),
        column_count=column_count,
    )
    right = rng.normal(size=column_count)
    left = rng.normal(size=row_count)
    assert np.allclose(matrix.matvec(right), dense @ right)
    assert np.allclose(matrix.transpose_matvec(left), dense.T @ left)


def test_compiled_plan_and_combination_round_trip(tmp_path):
    primitive = GICPrimitive("P1", "R1", "STRETCH", "R", (1, 2))
    definition = GICDefinition(
        backend="matrix-smith-native.v1", point_group="C1", symmetrize=False,
        target_rank=1, rank=1, candidate_count=1,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        primitives=(primitive,),
        gics=(FrozenGIC("G1", "R1", "STRETCH", "A", "P1", "R(1,2)"),),
    )
    plan, combination = compiled_smith_plan_from_payload(
        compiled_smith_plan_payload(definition), definition
    )
    assert len(plan) == 14
    assert combination.shape == (1, 1)
    assert combination[0, 0] == 1.0
    store_compiled_plan(tmp_path, "plan", definition, state_sha256="a" * 64)
    cached = load_compiled_plan(tmp_path, "plan", definition, state_sha256="a" * 64)
    assert cached is not None and cached[1].shape == (1, 1)
    assert load_compiled_plan(tmp_path, "plan", definition, state_sha256="b" * 64) is None


def test_selective_topology_tracker_expands_only_moved_atom_neighborhood():
    tracker = SelectiveTopologyTracker(displacement_threshold_angstrom=0.05, neighbor_hops=1)
    reference = np.zeros((4, 3))
    assert tracker.affected_atoms(reference, ((0, 1), (1, 2), (2, 3))) == (0, 1, 2, 3)
    moved = reference.copy(); moved[2, 0] = 0.1
    assert tracker.affected_atoms(moved, ((0, 1), (1, 2), (2, 3))) == (1, 2, 3)
    workflow = PerceptionWorkflow()
    assert workflow.topology_update_domain(reference, ((0, 1),)) == (0, 1, 2, 3)


def test_selective_topology_accumulates_small_steps_and_reaches_link_oracle_assessor():
    tracker = SelectiveTopologyTracker(displacement_threshold_angstrom=0.05, neighbor_hops=0)
    reference = np.zeros((2, 3))
    tracker.affected_atoms(reference, ((0, 1),))
    first = reference.copy(); first[0, 0] = 0.03
    second = reference.copy(); second[0, 0] = 0.06
    assert tracker.affected_atoms(first, ((0, 1),)) == ()
    assert tracker.affected_atoms(second, ((0, 1),)) == (0,)

    h2 = np.asarray(((-0.37, 0.0, 0.0), (0.37, 0.0, 0.0)))
    assessor = OptimizationChartAssessor((1, 1), h2, task_regime="MINIMUM")
    unchanged = h2.copy(); unchanged[:, 1] = 0.01
    assessment = assessor.assess_accepted_geometry(unchanged)
    assert assessment.action == "KEEP"
    assert assessment.reason == "ORACLE_SELECTIVE_TOPOLOGY_DOMAIN_EMPTY"
    assert assessment.topology_update_atoms == ()


def test_persistent_neighbor_list_reuses_skin_and_matches_fresh_topology():
    from matrix_chem import build_topology_objects
    from matrix_chem.spatial_regions import PersistentNeighborList

    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0), (5.0, 0.0, 0.0)))
    neighbor_list = PersistentNeighborList(cutoff=2.0, skin=0.6)
    pairs = neighbor_list.candidate_pairs(coordinates)
    moved = coordinates.copy(); moved[0, 1] = 0.1
    reused = neighbor_list.candidate_pairs(moved)
    assert pairs == reused
    assert neighbor_list.rebuild_count == 1 and neighbor_list.reuse_count == 1
    _cg, cached, *_rest = build_topology_objects(
        moved, (1, 1, 1), candidate_pairs=reused
    )
    _cg, fresh, *_rest = build_topology_objects(moved, (1, 1, 1))
    assert tuple(cached.bonds) == tuple(fresh.bonds)


def test_memory_mapped_sparse_cache_is_zero_copy_and_budgeted(tmp_path):
    matrix = SparseBMatrix(
        (SparseBRow(6, ((0, 1.0), (4, -2.0))),), 6, ("row",)
    )
    root = store_sparse_b_matrix(tmp_path, "sparse", matrix, state_sha256="c" * 64)
    restored = load_sparse_b_matrix(tmp_path, "sparse", state_sha256="c" * 64)
    assert restored is not None
    data, indices, indptr = restored.csr_arrays()
    assert not data.flags.writeable and not indices.flags.writeable and not indptr.flags.writeable
    np.testing.assert_allclose(restored.matvec(np.arange(6.0)), matrix.matvec(np.arange(6.0)))
    assert load_sparse_b_matrix(tmp_path, "sparse", state_sha256="d" * 64) is None
    removed, remaining = prune_smith_cache(tmp_path, maximum_bytes=0)
    assert removed >= 4 and remaining == 0
    assert root.exists()


def test_sparse_cache_rejects_partial_or_corrupt_array_update(tmp_path):
    matrix = SparseBMatrix((SparseBRow(3, ((0, 1.0),)),), 3)
    root = store_sparse_b_matrix(tmp_path, "corrupt", matrix, state_sha256="e" * 64)
    target = root / "data.npy"
    target.write_bytes(target.read_bytes() + b"corrupt")
    assert load_sparse_b_matrix(tmp_path, "corrupt", state_sha256="e" * 64) is None


def test_native_fused_support_certificate_matches_scipy_rank_and_components():
    from matrix_chem import compiled_csr_support_certificate

    rows = tuple(
        SparseBRow(192, ((3 * row, 1.0), (3 * row + 1, -1.0)))
        for row in range(64)
    )
    matrix = SparseBMatrix(rows, 192)
    _data, indices, indptr = matrix.csr_arrays()
    payload = compiled_csr_support_certificate(indices, indptr, column_count=192)
    assert payload["rank"] == matrix.structural_rank() == 64
    assert payload["connected_components"] == 64
    assert payload["unsupported_rows"] == ()


def test_native_csr_products_release_gil_for_independent_domains():
    from concurrent.futures import ThreadPoolExecutor

    matrix = SparseBMatrix.from_csr(
        np.ones(4096), np.arange(4096, dtype=np.intp), np.arange(4097, dtype=np.intp),
        column_count=4096,
    )
    vectors = tuple(np.full(4096, float(index)) for index in range(1, 5))
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = tuple(executor.map(matrix.matvec, vectors))
    for index, result in enumerate(results, start=1):
        np.testing.assert_allclose(result, float(index))


def test_incremental_sparse_gic_update_touches_only_invalidated_rows():
    from matrix_smith.evaluation import build_sparse_gic_b_matrix, update_sparse_gic_b_matrix

    definition = GICDefinition(
        backend="matrix-smith-native.v1", point_group="C1", symmetrize=False,
        target_rank=2, rank=2, candidate_count=2,
        reference_coordinates_angstrom=(
            (0.0, 0.0, 0.0), (0.8, 0.0, 0.0), (4.0, 0.0, 0.0), (4.8, 0.0, 0.0)
        ),
        primitives=(
            GICPrimitive("P1", "R1", "STRETCH", "R", (1, 2)),
            GICPrimitive("P2", "R2", "STRETCH", "R", (3, 4)),
        ),
        gics=(
            FrozenGIC("G1", "R1", "STRETCH", "A", "P1", "R(1,2)"),
            FrozenGIC("G2", "R2", "STRETCH", "A", "P2", "R(3,4)"),
        ),
    )
    previous = build_sparse_gic_b_matrix(definition)
    moved = np.asarray(definition.reference_coordinates_angstrom); moved[0, 1] = 0.1
    updated, rows = update_sparse_gic_b_matrix(
        definition, previous, coordinates_angstrom=moved, affected_atoms=(0,)
    )
    assert rows == (0,)
    assert updated.rows[1] == previous.rows[1]


@pytest.mark.parametrize("family", (
    "STRETCH", "BEND", "TORSION", "LINEAR_BEND", "OUT_OF_PLANE",
    "RING_PUCKER_COMPONENT", "FACE_FLAP", "FACE_HINGE",
    "PSEUDO_BOND_DISTANCE", "PSEUDO_BOND_BEND", "PSEUDO_BOND_TORSION",
    "FRAG_DISTANCE", "FRAG_TRANSLATION", "FRAG_ORIENTATION",
))
def test_minimum_family_sparse_rank_matches_dense_svd(family):
    matrix = SparseBMatrix(
        (SparseBRow(4, ((0, 1.0), (2, -0.5))), SparseBRow(4, ((1, 1.0), (3, 0.5)))),
        4, (family + "_1", family + "_2"),
    )
    certificate = certify_minimum_sparse_rows(matrix, expected_rank=2)
    assert certificate.structural_rank == np.linalg.matrix_rank(matrix.to_dense()) == 2
