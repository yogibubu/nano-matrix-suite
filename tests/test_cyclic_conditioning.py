from types import SimpleNamespace

import numpy as np


def test_cyclic_conditioning_keeps_stretches_and_repairs_local_complement(monkeypatch):
    from matrix_smith import cyclic_conditioning as module
    from matrix_smith.models import FrozenGIC, GICDefinition, GICPrimitive

    primitive_rows = {
        "P1": np.array([1.0, 0.0, 0.0, 0.0]),
        "P2": np.array([0.0, 1.0, 0.0, 0.0]),
        "P3": np.array([0.0, 0.0, 1.0, 0.0]),
        "P4": np.array([0.0, 0.0, 0.0, 1.0]),
    }
    primitives = tuple(
        GICPrimitive(key, key, family, function, atoms)
        for key, family, function, atoms in (
            ("P1", "STRETCH", "R", (1, 2)),
            ("P2", "BEND", "A", (1, 2, 3)),
            ("P3", "OUT_OF_PLANE", "U", (1, 2, 3, 4)),
            ("P4", "CYCLIC_BEND", "A", (1, 2, 4)),
        )
    )
    gics = (
        FrozenGIC("Q1", "Str0001", "STRETCH", "A", "P1", "R(1,2)", (("P1", 1.0),)),
        FrozenGIC("Q2", "Bend0001", "BEND", "A", "P2", "A(1,2,3)", (("P2", 1.0),)),
        FrozenGIC("Q3", "OuPl0001", "OUT_OF_PLANE", "A", "P3", "U(1,2,3,4)", (("P3", 1.0),)),
        FrozenGIC(
            "Q4",
            "CyBe0001",
            "CYCLIC_BEND",
            "A",
            "P1",
            "LINEAR_COMBINATION",
            (("P1", 1.0), ("P2", 1.0), ("P4", 1.0e-8)),
        ),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=4,
        rank=4,
        candidate_count=4,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 4,
        primitives=primitives,
        gics=gics,
    )

    def b_matrix(candidate, **_kwargs):
        rows = []
        for gic in candidate.gics:
            row = np.zeros(4)
            for primitive_id, coefficient in gic.coefficients:
                row += float(coefficient) * primitive_rows[primitive_id]
            rows.append(tuple(row))
        return SimpleNamespace(rows=tuple(rows))

    monkeypatch.setattr(module, "build_gic_b_matrix", b_matrix)
    repaired = module.condition_cyclic_minimum_chart(
        definition,
        rank_tolerance=1.0e-10,
    )

    assert repaired.gics[0] == definition.gics[0]
    assert repaired.gics[1] == definition.gics[1]
    assert repaired.gics[2] == definition.gics[2]
    assert repaired.gics[3].name == "CyDl0001"
    assert repaired.reduction_diagnostics.reduction_policy == "MINIMUM_CYCLIC_DELOCALIZATION"
    repaired_rows = np.asarray(b_matrix(repaired).rows)
    normalized = repaired_rows / np.linalg.norm(repaired_rows, axis=1)[:, None]
    assert np.linalg.cond(normalized) < 2.0


def test_cyclic_conditioning_expands_only_to_the_needed_second_shell(monkeypatch):
    from matrix_smith import cyclic_conditioning as module
    from matrix_smith.models import FrozenGIC, GICDefinition, GICPrimitive

    epsilon = 1.0e-8
    primitive_rows = {
        "P1": np.array([1.0, 0.0, 0.0, 0.0]),
        "P2": np.array([0.0, 1.0, 0.0, 0.0]),
        "P3": np.array([0.0, 0.0, 0.0, 1.0]),
        "PC": np.array([1.0, 1.0, epsilon, 0.0]),
    }
    primitives = tuple(
        GICPrimitive(key, key, family, function, atoms)
        for key, family, function, atoms in (
            ("P1", "STRETCH", "R", (1, 3)),
            ("P2", "BEND", "A", (3, 4, 5)),
            ("P3", "STRETCH", "R", (6, 7)),
            ("PC", "CYCLIC_BEND", "A", (1, 2, 1)),
        )
    )
    gics = tuple(
        FrozenGIC(
            f"Q{index}", name, family, "A", primitive_id, expression,
            ((primitive_id, 1.0),),
        )
        for index, (name, family, primitive_id, expression) in enumerate(
            (
                ("Str0001", "STRETCH", "P1", "R(1,3)"),
                ("Bend0001", "BEND", "P2", "A(3,4,5)"),
                ("Str0002", "STRETCH", "P3", "R(6,7)"),
                ("CyBe0001", "CYCLIC_BEND", "PC", "A(1,2,1)"),
            ),
            1,
        )
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=4,
        rank=4,
        candidate_count=4,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 7,
        primitives=primitives,
        gics=gics,
    )

    def b_matrix(candidate, **_kwargs):
        return SimpleNamespace(
            rows=tuple(
                tuple(
                    sum(
                        float(coefficient) * primitive_rows[primitive_id]
                        for primitive_id, coefficient in gic.coefficients
                    )
                )
                for gic in candidate.gics
            )
        )

    monkeypatch.setattr(module, "build_gic_b_matrix", b_matrix)
    repaired = module.condition_cyclic_minimum_chart(
        definition,
        rank_tolerance=1.0e-10,
    )
    decisions = repaired.reduction_diagnostics.conditioning_decisions

    assert repaired.gics[:3] == definition.gics[:3]
    assert "CYCLIC_LOCAL_SHELLS=2" in decisions
    repaired_rows = np.asarray(b_matrix(repaired).rows)
    normalized = repaired_rows / np.linalg.norm(repaired_rows, axis=1)[:, None]
    assert np.linalg.cond(normalized) < 2.0
