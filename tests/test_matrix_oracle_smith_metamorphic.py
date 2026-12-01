from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    preprocess_to_enriched_xyz,
    write_validation_section,
)
from matrix_chem.coordinate_atlas_contract import read_oracle_coordinate_atlas_contract
from matrix_smith import write_gicforge_build_sections
from matrix_smith.transition_state_conditioning import (
    _normalized_gic_chart_condition,
    _ts_radial_locality_preference_is_active,
    _ts_radial_salc_is_materially_better,
)


_WATER_DIMER = (
    ("O", (0.00, 0.00, 0.00)),
    ("H", (0.96, 0.00, 0.00)),
    ("H", (-0.24, 0.93, 0.00)),
    ("O", (0.00, 0.00, 3.20)),
    ("H", (0.96, 0.00, 3.20)),
    ("H", (-0.24, 0.93, 3.20)),
)


def _build_minimum(
    root: Path,
    name: str,
    records: tuple[tuple[str, tuple[float, float, float]], ...],
):
    xyz = root / f"{name}.xyz"
    xyz.write_text(
        "\n".join(
            (str(len(records)), name)
            + tuple(
                f"{atom} {coords[0]:.12f} {coords[1]:.12f} {coords[2]:.12f}"
                for atom, coords in records
            )
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = root / f"{name}.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)
    return definition, read_oracle_coordinate_atlas_contract(xyzin)


def _atlas_semantic_signature(atlas) -> tuple[object, ...]:
    return (
        atlas.task_regime,
        tuple(
            sorted(
                (
                    item.semantic_kind,
                    item.graph_role,
                    item.coordinate_role,
                    item.pseudobond_policy,
                    item.rule_id,
                )
                for item in atlas.interactions
            )
        ),
        tuple(
            sorted(
                (
                    item.dimension,
                    item.translation_dofs,
                    item.orientation_dofs,
                    item.pose_chart,
                    item.pose_role,
                    item.rule_id,
                )
                for item in atlas.bodies
            )
        ),
        tuple(
            sorted(
                (
                    item.block_id,
                    item.task_regimes,
                    item.families,
                    item.salc_algorithm_id,
                    item.completion_algorithm_id,
                    item.substitutions,
                    item.rule_id,
                )
                for item in atlas.family_compatibility
            )
        ),
    )


def _definition_semantic_signature(definition) -> tuple[object, ...]:
    return (
        definition.target_rank,
        definition.rank,
        definition.fragment_mode,
        Counter(gic.family for gic in definition.gics),
        Counter((primitive.family, primitive.function) for primitive in definition.primitives),
        Counter(definition.pseudo_bond_kinds),
    )


def test_minimum_atlas_and_smith_chart_are_rigid_motion_invariant(tmp_path: Path):
    reference, reference_atlas = _build_minimum(tmp_path, "reference", _WATER_DIMER)
    rotation = np.asarray(
        (
            (0.8, -0.6, 0.0),
            (0.6, 0.8, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=float,
    )
    translation = np.asarray((2.7, -1.4, 0.8), dtype=float)
    transformed = tuple(
        (atom, tuple(np.asarray(coords) @ rotation.T + translation))
        for atom, coords in _WATER_DIMER
    )
    moved, moved_atlas = _build_minimum(tmp_path, "moved", transformed)

    assert _atlas_semantic_signature(moved_atlas) == _atlas_semantic_signature(
        reference_atlas
    )
    assert _definition_semantic_signature(moved) == _definition_semantic_signature(
        reference
    )
    assert _normalized_gic_chart_condition(moved) == pytest.approx(
        _normalized_gic_chart_condition(reference),
        rel=1.0e-8,
        abs=1.0e-8,
    )


def test_minimum_atlas_and_smith_chart_are_fragment_order_equivariant(tmp_path: Path):
    reference, reference_atlas = _build_minimum(tmp_path, "ordered", _WATER_DIMER)
    swapped_records = _WATER_DIMER[3:] + _WATER_DIMER[:3]
    swapped, swapped_atlas = _build_minimum(tmp_path, "swapped", swapped_records)

    assert _atlas_semantic_signature(swapped_atlas) == _atlas_semantic_signature(
        reference_atlas
    )
    assert _definition_semantic_signature(swapped) == _definition_semantic_signature(
        reference
    )
    assert _normalized_gic_chart_condition(swapped) == pytest.approx(
        _normalized_gic_chart_condition(reference),
        rel=1.0e-8,
        abs=1.0e-8,
    )


def test_ts_radial_locality_policy_has_strict_atlas_boundaries():
    assert not _ts_radial_locality_preference_is_active(
        10.0,
        condition_trigger=10.0,
    )
    assert _ts_radial_locality_preference_is_active(
        10.0001,
        condition_trigger=10.0,
    )
    accepted, gain, reason = _ts_radial_salc_is_materially_better(
        20.0,
        19.0,
        prefer_locality=True,
        minimum_relative_gain=0.05,
    )
    assert accepted
    assert gain == pytest.approx(0.05)
    assert reason == "MATERIAL_RELATIVE_GAIN"
    rejected, gain, reason = _ts_radial_salc_is_materially_better(
        20.0,
        19.02,
        prefer_locality=True,
        minimum_relative_gain=0.05,
    )
    assert not rejected
    assert gain == pytest.approx(0.049)
    assert reason == "LOCALITY"
