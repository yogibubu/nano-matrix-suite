from __future__ import annotations

import numpy as np

from matrix_oracle import assess_topology_domains
from matrix_smith import build_global_sycart_domain_plan, build_mixed_domain_plan
from matrix_smith.models import FrozenGIC, GICDefinition, GICPrimitive
from matrix_link.spatial_hybrid import (
    _adaptive_sycart_block_length,
    _materialize_chart,
    _advance_soop_fallback_hysteresis,
    _stable_sonic_model,
    _sonic_block_needs_cooldown,
)
from matrix_link.optimizer import OptimizerCoordinateModel, _sonic_family_components
from matrix_link.optimizer import (
    _block_diagonal_hessian,
    _block_diagonal_hessian_action,
    _fragment_coordinate_blocks,
)


def _water_definition(coordinates: np.ndarray) -> GICDefinition:
    primitives = (
        GICPrimitive("R1", "R1", "STRETCH", "R", (1, 2)),
        GICPrimitive("R2", "R2", "STRETCH", "R", (1, 3)),
        GICPrimitive("A1", "A1", "BEND", "A", (2, 1, 3)),
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"G{index}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression=primitive.gaussian_expression(),
        )
        for index, primitive in enumerate(primitives, start=1)
    )
    return GICDefinition(
        backend="matrix-smith-native.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=3,
        rank=3,
        candidate_count=3,
        reference_coordinates_angstrom=tuple(map(tuple, coordinates)),
        primitives=primitives,
        gics=gics,
    )


def test_oracle_reactive_domain_is_shared_by_minimum_and_ts_routing() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)),
        dtype=float,
    )
    assessment = assess_topology_domains(
        (8, 1, 1),
        coordinates,
        task_regime="TRANSITION_STATE",
        reactive_atom_indices=(0, 1),
        gradient_hartree_per_bohr=np.zeros(9),
    )

    assert assessment.uncertain_atoms == (0, 1)
    assert assessment.stable_atoms == (2,)
    assert assessment.boundary_atoms == (2,)
    assert assessment.geometry_near_stationary is True
    assert "ORACLE_REACTIVE_DOMAIN" in assessment.reasons


def test_smith_keeps_only_sonic_rows_outside_uncertain_domain() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)),
        dtype=float,
    )
    plan = build_mixed_domain_plan(
        _water_definition(coordinates),
        coordinates,
        uncertain_atom_indices=(1,),
        boundary_atom_indices=(0,),
        task_regime="MINIMUM",
    )

    assert plan.local_sycart_rank == 3
    assert plan.stable_sonic_identifiers == ("G2",)
    assert set(plan.excluded_sonic_identifiers) == {"G1", "G3"}
    assert plan.stable_sonic_nnz == 4
    assert plan.to_dict()["schedule"].endswith("THEN_REASSESS")


def test_ts_reactive_block_uses_local_sycart_and_excludes_crossing_sonics() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)),
        dtype=float,
    )
    plan = build_mixed_domain_plan(
        _water_definition(coordinates),
        coordinates,
        uncertain_atom_indices=(0, 1),
        boundary_atom_indices=(2,),
        task_regime="TRANSITION_STATE",
    )

    assert plan.task_regime == "TRANSITION_STATE"
    assert plan.local_sycart_rank == 6
    assert plan.stable_sonic_identifiers == ()
    assert set(plan.excluded_sonic_identifiers) == {"G1", "G2", "G3"}


def test_topology_free_plan_needs_no_smith_definition() -> None:
    plan = build_global_sycart_domain_plan(5, task_regime="MINIMUM")

    assert plan.uncertain_atoms == (0, 1, 2, 3, 4)
    assert plan.stable_atoms == ()
    assert plan.stable_sonic_indices == ()
    assert plan.local_sycart_rank == 15


def test_soop_failure_routes_whole_component_to_sycart(tmp_path, monkeypatch) -> None:
    import matrix_oracle
    import matrix_smith

    failure = matrix_smith.SOOPMaterializationError(
        "singular SOOP plane",
        fragment_ids=("F0002",),
        atom_indices_zero_based=(3, 4, 5),
    )
    monkeypatch.setattr(
        matrix_oracle,
        "materialize_optimization_chart_artifact",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        matrix_smith,
        "write_gicforge_build_sections",
        lambda *args, **kwargs: (_ for _ in ()).throw(failure),
    )
    monkeypatch.setattr(
        matrix_smith,
        "write_sycart_build_section",
        lambda *args, **kwargs: None,
    )

    certified, available, atoms = _materialize_chart(
        tmp_path / "source.xyzin",
        tmp_path / "target.xyzin",
        ("C",) * 6,
        np.zeros((6, 3)),
        "MINIMUM",
    )

    assert certified is False
    assert available is False
    assert atoms == (3, 4, 5)


def test_c1_retry_does_not_erase_component_scoped_soop_failure(
    tmp_path, monkeypatch
) -> None:
    import matrix_oracle
    import matrix_smith

    calls = iter(
        (
            matrix_smith.SOOPMaterializationError(
                "component source rank failed",
                fragment_ids=("F0001",),
                atom_indices_zero_based=(1, 2, 3, 4),
            ),
            ValueError("generic C1 chart failure"),
        )
    )
    monkeypatch.setattr(
        matrix_oracle,
        "materialize_optimization_chart_artifact",
        lambda *args, **kwargs: None,
    )

    def fail_twice(*args, **kwargs):
        raise next(calls)

    monkeypatch.setattr(matrix_smith, "write_gicforge_build_sections", fail_twice)
    monkeypatch.setattr(
        matrix_smith,
        "write_sycart_build_section",
        lambda *args, **kwargs: None,
    )

    certified, available, atoms = _materialize_chart(
        tmp_path / "source.xyzin",
        tmp_path / "target.xyzin",
        ("C",) * 6,
        np.zeros((6, 3)),
        "MINIMUM",
    )

    assert certified is False
    assert available is False
    assert atoms == (1, 2, 3, 4)


def test_oracle_marks_a_topology_free_aggregate_for_global_sycart() -> None:
    assessment = assess_topology_domains(
        (2, 2, 2),
        np.asarray(((0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (0.0, 5.0, 0.0))),
        gradient_hartree_per_bohr=np.zeros(9),
    )

    assert assessment.bonds == ()
    assert assessment.uncertain_atoms == (0, 1, 2)
    assert assessment.stable_atoms == ()
    assert assessment.topology_well_defined is False
    assert "NO_COVALENT_TOPOLOGY" in assessment.reasons


def test_adaptive_macroblock_uses_ten_sycart_steps_near_handoff() -> None:
    assert _adaptive_sycart_block_length(5, 0.2) == 5
    assert _adaptive_sycart_block_length(5, 0.04) == 10
    assert _adaptive_sycart_block_length(12, 0.04) == 12


def test_adaptive_macroblock_compares_sonic_gain_with_sycart_gain() -> None:
    assert _sonic_block_needs_cooldown(0.60, 0.93) is True
    assert _sonic_block_needs_cooldown(0.90, 0.93) is False


def test_soop_fragment_fallback_requires_two_certified_rebuilds() -> None:
    active, streak = _advance_soop_fallback_hysteresis((), 0, (3, 4, 5))
    assert active == (3, 4, 5)
    assert streak == 0
    active, streak = _advance_soop_fallback_hysteresis(active, streak, ())
    assert active == (3, 4, 5)
    assert streak == 1
    active, streak = _advance_soop_fallback_hysteresis(active, streak, ())
    assert active == ()
    assert streak == 2


def test_soop_fragment_failure_resets_recovery_streak() -> None:
    active, streak = _advance_soop_fallback_hysteresis((3, 4, 5), 1, (4, 5, 6))
    assert active == (3, 4, 5, 6)
    assert streak == 0


def test_soop_hysteresis_property_holds_for_seeded_failure_sequences() -> None:
    generator = np.random.default_rng(20260923)
    for sequence in generator.integers(0, 2, size=(32, 20)):
        active: tuple[int, ...] = ()
        streak = 0
        expected: tuple[int, ...] = ()
        consecutive_successes = 0
        for failed in sequence:
            failure_atoms = (2, 3) if failed else ()
            if failed:
                expected = (2, 3)
                consecutive_successes = 0
            elif expected:
                consecutive_successes += 1
                if consecutive_successes >= 2:
                    expected = ()
            active, streak = _advance_soop_fallback_hysteresis(
                active, streak, failure_atoms
            )
            assert active == expected


def test_sonic_identifier_resolves_when_display_names_are_not_unique() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)),
        dtype=float,
    )
    base = _water_definition(coordinates)
    duplicate_name_gics = tuple(
        FrozenGIC(
            identifier=gic.identifier,
            name="ABend0099",
            family=gic.family,
            irrep=gic.irrep,
            primitive_id=gic.primitive_id,
            gaussian_expression=gic.gaussian_expression,
        )
        for gic in base.gics
    )
    definition = GICDefinition(
        backend=base.backend,
        point_group=base.point_group,
        symmetrize=base.symmetrize,
        target_rank=base.target_rank,
        rank=base.rank,
        candidate_count=base.candidate_count,
        reference_coordinates_angstrom=base.reference_coordinates_angstrom,
        primitives=base.primitives,
        gics=duplicate_name_gics,
    )
    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("G1", "G2"),
        directions_angstrom=np.empty((2, 0)),
        metric_diagonal=np.ones(2),
        sonic_labels=("G1", "G2"),
        sonic_definition=definition,
    )

    assert _sonic_family_components(model) == (
        (("STRETCH", 1.0),),
        (("STRETCH", 1.0),),
    )

    plan = build_mixed_domain_plan(
        definition,
        coordinates,
        uncertain_atom_indices=(1,),
        boundary_atom_indices=(0,),
        task_regime="MINIMUM",
    )
    assert plan.stable_sonic_identifiers == ("G2",)
    assert _stable_sonic_model(definition, plan).retained_group == "C1"


def test_multifragment_sonic_seed_is_block_diagonal(monkeypatch) -> None:
    import matrix_chem

    monkeypatch.setattr(
        matrix_chem,
        "topology_snapshot_from_xyzin",
        lambda _path: {"fragments": ((1, 2), (3, 4))},
    )
    primitives = (
        GICPrimitive("R1", "R1", "STRETCH", "R", (1, 2)),
        GICPrimitive("R2", "R2", "STRETCH", "R", (3, 4)),
        GICPrimitive("F1", "F1", "FTRANS", "FTRANS", (3,), ref_atoms=(1,)),
    )
    definition = GICDefinition(
        backend="matrix-smith-native.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=3,
        rank=3,
        candidate_count=3,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 4,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=primitive.identifier,
                name=primitive.name,
                family=primitive.family,
                irrep="A",
                primitive_id=primitive.identifier,
                gaussian_expression="NONE",
            )
            for primitive in primitives
        ),
    )
    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("R1", "R2", "F1"),
        directions_angstrom=np.empty((3, 0)),
        metric_diagonal=np.ones(3),
        sonic_labels=("R1", "R2", "F1"),
        sonic_definition=definition,
    )
    blocks = _fragment_coordinate_blocks(model, "ignored.xyzin")
    assert blocks == ((0, 1), (2,))
    hessian = np.ones((3, 3), dtype=float)
    assert np.array_equal(
        _block_diagonal_hessian(hessian, blocks),
        np.asarray(((1.0, 1.0, 0.0), (1.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
    )
    action = _block_diagonal_hessian_action(lambda vector: hessian @ vector, blocks, 3)
    assert np.allclose(action(np.asarray((1.0, 2.0, 3.0))), (3.0, 3.0, 3.0))
