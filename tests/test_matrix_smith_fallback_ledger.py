from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from matrix_core import replace_section
from matrix_smith import (
    FrozenGIC,
    GICDefinition,
    GICForgeContractError,
    GICPrimitive,
    build_fallback_ledger,
    gic_definition_from_dict,
    gic_definition_section_lines,
    gic_definition_to_dict,
    make_fallback_event,
    read_gic_definition_from_xyzin,
)


def _definition_with_fallback() -> GICDefinition:
    evidence = (
        "GLOBAL_RANK_REVEALING_PROJECTOR COMPLETION=1 RANK=0/1 "
        "DIRECT=12 SALC=3 DOMAIN=INTRAFRAGMENT FAMILY=STRETCH"
    )
    event = make_fallback_event(
        stage="SMITH_CONSTRUCTION",
        algorithm_id="GLOBAL_RANK_REVEALING_PROJECTOR",
        trigger=evidence,
        domain="INTRAFRAGMENT",
        macrofamily="STRETCH",
        rank_before=0,
        rank_after=1,
        condition_before=12.0,
        condition_after=3.0,
        source=evidence,
    )
    return GICDefinition(
        backend="GICFORGE",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0), (0.74, 0.0, 0.0)),
        primitives=(
            GICPrimitive(
                identifier="P0001",
                name="R0001",
                family="STRETCH",
                function="R",
                atoms=(1, 2),
            ),
        ),
        gics=(
            FrozenGIC(
                identifier="Q0001",
                name="R0001",
                family="STRETCH",
                irrep="A",
                primitive_id="P0001",
                gaussian_expression="R(1,2)",
                coefficients=(("P0001", 1.0),),
            ),
        ),
        fallback_diagnostics=(evidence,),
        fallback_events=(event,),
        primitive_source="EXPLICIT_DEFINITION",
    )


def test_fallback_ledger_is_typed_deterministic_and_unique():
    definition = _definition_with_fallback()
    first = build_fallback_ledger(definition)
    second = build_fallback_ledger(definition)

    assert first == second
    assert len(first) == 1
    assert len({event.event_id for event in first}) == 1
    assert first[0].algorithm_id == "GLOBAL_RANK_REVEALING_PROJECTOR"
    assert first[0].domain == "INTRAFRAGMENT"
    assert first[0].macrofamily == "STRETCH"
    assert first[0].rank_before == 0
    assert first[0].rank_after == 1
    assert first[0].condition_before == 12.0
    assert first[0].condition_after == 3.0


def test_fallback_ledger_survives_json_and_gic_roundtrips(tmp_path: Path):
    definition = _definition_with_fallback()
    events = build_fallback_ledger(definition)
    frozen = replace(
        definition,
        fallback_events=events,
        fallback_diagnostics=tuple(event.source for event in events),
    )

    json_roundtrip = gic_definition_from_dict(gic_definition_to_dict(frozen))
    assert json_roundtrip.fallback_events == events
    assert json_roundtrip.fallback_diagnostics == frozen.fallback_diagnostics

    xyzin = tmp_path / "hydrogen.xyzin"
    xyzin.write_text(
        "2\nhydrogen\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n",
        encoding="utf-8",
    )
    replace_section(xyzin, "GIC", gic_definition_section_lines(frozen))
    stored = read_gic_definition_from_xyzin(xyzin)

    assert stored.fallback_events == events
    assert stored.fallback_diagnostics == frozen.fallback_diagnostics


def test_frozen_aromatic_u_chart_still_requires_topology_on_read(tmp_path: Path):
    base = _definition_with_fallback()
    aromatic = replace(
        base,
        reference_coordinates_angstrom=(
            (0.0, 0.0, 0.0),
            (1.4, 0.0, 0.0),
            (1.4, 1.4, 0.0),
            (0.0, 1.4, 0.0),
        ),
        primitives=(
            GICPrimitive(
                identifier="P0001",
                name="RPck0001",
                family="RING_PUCKER_COMPONENT",
                function="U",
                atoms=(1, 2, 3, 4),
            ),
        ),
        gics=(
            FrozenGIC(
                identifier="Q0001",
                name="RPck0001",
                family="RING_PUCKER_COMPONENT",
                irrep="A",
                primitive_id="P0001",
                gaussian_expression="U(1,2,3,4)",
                coefficients=(("P0001", 1.0),),
            ),
        ),
    )
    xyzin = tmp_path / "aromatic-without-topology.xyzin"
    xyzin.write_text(
        "4\naromatic ring fragment\n"
        "C 0.0 0.0 0.0\nC 1.4 0.0 0.0\n"
        "C 1.4 1.4 0.0\nC 0.0 1.4 0.0\n",
        encoding="utf-8",
    )
    replace_section(xyzin, "GIC", gic_definition_section_lines(aromatic))

    with pytest.raises(GICForgeContractError, match="missing valid #TOPOLOGY"):
        read_gic_definition_from_xyzin(xyzin)
