from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from matrix_link import change_adaptive_chart_epoch
from matrix_oracle import assign_primitive_classes
from matrix_smith import (
    METRIC_GEOMETRY,
    METRIC_GEOMETRY_SH,
    AdaptiveDelocalizationPolicy,
    SparseBMatrix,
    build_adaptive_delocalized_basis,
)


def _primitive(identifier, family, function, atoms, ref_atoms=()):
    return SimpleNamespace(
        identifier=identifier,
        family=family,
        function=function,
        atoms=atoms,
        ref_atoms=ref_atoms,
    )


def test_oracle_classes_never_merge_intra_and_inter_domains():
    primitives = (
        _primitive("r1", "STRETCH", "R", (1, 2)),
        _primitive("fc", "FRAG_DISTANCE", "FC_DIST", (1, 2), (3, 4)),
    )
    assignments = assign_primitive_classes(
        primitives,
        fragment_by_atom={1: "A", 2: "A", 3: "B", 4: "B"},
    )
    assert assignments[0].domain_kind == "INTRAFRAGMENT"
    assert assignments[1].domain_kind == "INTERFRAGMENT"
    assert assignments[0].domain_id != assignments[1].domain_id


def test_geometry_and_sh_metrics_are_both_selectable_without_masses():
    primitives = (
        _primitive("r1", "STRETCH", "R", (1, 2)),
        _primitive("a1", "BEND", "A", (1, 2, 3)),
    )
    assignments = assign_primitive_classes(primitives)
    b_matrix = SparseBMatrix.from_dense(np.asarray([[1.0, 0.0], [0.4, 1.0]]))
    geometry = build_adaptive_delocalized_basis(
        b_matrix,
        assignments,
        target_rank=2,
        policy=AdaptiveDelocalizationPolicy(metric_mode=METRIC_GEOMETRY),
    )
    weighted = build_adaptive_delocalized_basis(
        b_matrix,
        assignments,
        target_rank=2,
        sh_curvatures=(4.0, 0.25),
        policy=AdaptiveDelocalizationPolicy(metric_mode=METRIC_GEOMETRY_SH),
    )
    assert geometry.certificate.status == "PASS"
    assert weighted.certificate.status == "PASS"
    assert geometry.certificate.metric_mode == "GEOMETRY"
    assert weighted.certificate.metric_mode == "GEOMETRY_SH"


def test_uncertified_topology_bypasses_chemical_hierarchy():
    primitive = _primitive("r1", "STRETCH", "R", (1, 2))
    assignments = assign_primitive_classes((primitive,))
    basis = build_adaptive_delocalized_basis(
        SparseBMatrix.from_dense(np.asarray([[1.0, -1.0]])),
        assignments,
        topology_certified=False,
        target_rank=1,
    )
    assert basis.certificate.status == "SYCART_FALLBACK_UNCERTIFIED_TOPOLOGY"
    assert basis.certificate.sycart_domains == ("GLOBAL",)
    assert basis.b_matrix.row_count == 0


def test_mixing_is_minimal_and_never_crosses_fragment_domain_kind():
    primitives = (
        _primitive("intra_r", "STRETCH", "R", (1, 2)),
        _primitive("intra_a", "BEND", "A", (1, 2, 3)),
        _primitive("inter_r", "FRAG_DISTANCE", "FC_DIST", (1,), (4,)),
        _primitive("inter_o", "FRAG_ORIENTATION", "FROT", (1, 2), (4, 5)),
    )
    assignments = assign_primitive_classes(
        primitives,
        fragment_by_atom={1: "A", 2: "A", 3: "A", 4: "B", 5: "B"},
    )
    matrix = SparseBMatrix.from_dense(
        np.asarray(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.2, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.8, 0.3],
            ]
        )
    )
    basis = build_adaptive_delocalized_basis(
        matrix,
        assignments,
        target_rank=4,
        policy=AdaptiveDelocalizationPolicy(maximum_condition_number=1.01),
    )
    assert basis.certificate.status == "PASS"
    assert basis.certificate.selected_stage > 0
    assert basis.certificate.mixed_class_blocks
    for row in basis.primitive_transformation.toarray():
        kinds = {assignments[index].domain_kind for index in np.flatnonzero(np.abs(row) > 1.0e-12)}
        assert len(kinds) == 1


def test_local_topology_certificate_falls_back_only_in_uncertain_domain():
    primitives = (
        _primitive("stable", "STRETCH", "R", (1, 2)),
        _primitive("uncertain", "STRETCH", "R", (3, 4)),
    )
    assignments = assign_primitive_classes(
        primitives,
        fragment_by_atom={1: "A", 2: "A", 3: "B", 4: "B"},
    )
    basis = build_adaptive_delocalized_basis(
        SparseBMatrix.from_dense(np.eye(2)),
        assignments,
        topology_certified={"INTRA::A": True, "INTRA::B": False},
        target_rank=2,
    )
    assert basis.certificate.status == "PASS_MIXED_SONIC_SYCART"
    assert basis.certificate.realized_rank == 1
    assert basis.certificate.sycart_rank == 1
    assert basis.certificate.sycart_domains == ("INTRA::B",)


def test_link_chart_change_transports_seed_and_resets_both_histories():
    transition = change_adaptive_chart_epoch(
        np.asarray([1.0, 2.0]),
        np.asarray([[3.0, 0.5], [0.5, 4.0]]),
        np.asarray([[1.0, -1.0]]),
    )
    assert np.allclose(transition.gradient, [-1.0])
    assert np.allclose(transition.hessian, [[6.0]])
    assert transition.reset_gdiis
    assert transition.reset_quasi_newton_memory
