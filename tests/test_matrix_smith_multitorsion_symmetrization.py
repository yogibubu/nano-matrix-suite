from __future__ import annotations

def _torsion_fixture(count: int):
    from matrix_smith.models import FrozenGIC, GICPrimitive

    primitives = tuple(
        GICPrimitive(
            identifier=f"P{index:03d}",
            name=f"Tors{index:04d}",
            family="TORSION",
            function="D",
            atoms=(index, index + 1, index + 2, index + 3),
        )
        for index in range(1, count + 1)
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"GIC{index:03d}",
            name=primitive.name,
            family=primitive.family,
            irrep="UNASSIGNED",
            primitive_id=primitive.identifier,
            gaussian_expression=primitive.gaussian_expression(),
            coefficients=((primitive.identifier, 1.0),),
        )
        for index, primitive in enumerate(primitives, start=1)
    )
    return primitives, gics


def test_c1_minimum_does_not_mix_unrelated_torsions():
    from matrix_smith.symmetrization import _apply_local_symmetrization

    primitives, gics = _torsion_fixture(5)
    symmetrized, diagnostics = _apply_local_symmetrization(
        gics,
        primitives,
        atom_symbols=("C",) * 9,
        point_group="C1",
        requested=True,
    )

    assert diagnostics.status in {"APPLIED", "NO_ELIGIBLE_GROUPS"}
    assert diagnostics.total_symmetric_gics == tuple(gic.name for gic in symmetrized)
    assert [gic.coefficients for gic in symmetrized] == [
        ((primitive.identifier, 1.0),) for primitive in primitives
    ]
