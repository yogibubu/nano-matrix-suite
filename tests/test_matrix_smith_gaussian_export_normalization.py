from matrix_smith.gaussian_export import (
    _gaussian_expression_for_gic,
    gaussian_gic_lines_from_xyzin,
)
from matrix_smith.models import FrozenGIC, GICDefinition, GICPrimitive


def _definition() -> GICDefinition:
    primitives = (
        GICPrimitive("P001", "R1", "BOND", "R", (1, 2)),
        GICPrimitive("P002", "R2", "BOND", "R", (1, 3)),
        GICPrimitive("P003", "A1", "BEND", "A", (2, 1, 3)),
        GICPrimitive("P004", "L1", "LINEAR_BEND", "L", (1, 2, 3), mode=-1),
        GICPrimitive("P005", "L2", "LINEAR_BEND", "L", (1, 2, 3), mode=-2),
    )
    return GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=5,
        rank=5,
        candidate_count=5,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 3,
        primitives=primitives,
        gics=(),
    )


def test_gaussian_export_normalizes_final_primitive_combination_only() -> None:
    definition = _definition()
    gic = FrozenGIC(
        identifier="GIC001",
        name="GIC001",
        family="BOND",
        irrep="A",
        primitive_id="P001",
        gaussian_expression="LINEAR_COMBINATION",
        coefficients=(("P001", 0.5), ("P002", 0.5)),
    )

    expression = _gaussian_expression_for_gic(definition, gic)

    assert expression is not None
    assert "0.707106781187*(R(1,2))" in expression
    assert "0.707106781187*(R(1,3))" in expression
    assert gic.coefficients == (("P001", 0.5), ("P002", 0.5))


def test_gaussian_export_normalizes_a_single_scaled_primitive() -> None:
    definition = _definition()
    gic = FrozenGIC(
        identifier="GIC001",
        name="GIC001",
        family="HBOND_DISTANCE",
        irrep="A",
        primitive_id="P001",
        gaussian_expression="LINEAR_COMBINATION",
        coefficients=(("P001", 0.7071067811865476),),
    )

    expression = _gaussian_expression_for_gic(definition, gic)

    assert expression == "R(1,2)"


def test_gaussian_export_keeps_single_angular_primitive_direct() -> None:
    definition = _definition()
    gic = FrozenGIC(
        identifier="GIC003",
        name="GIC003",
        family="BEND",
        irrep="A",
        primitive_id="P003",
        gaussian_expression="LINEAR_COMBINATION",
        coefficients=(("P003", 1.0),),
    )

    expression = _gaussian_expression_for_gic(definition, gic)

    assert expression == "A(2,1,3)"


def test_gaussian_export_keeps_both_linear_bend_components_native() -> None:
    definition = _definition()
    gics = (
        FrozenGIC(
            identifier="GIC004",
            name="GIC004",
            family="LINEAR_BEND",
            irrep="A",
            primitive_id="P004",
            gaussian_expression="LINEAR_COMBINATION",
            coefficients=(("P004", 1.0),),
        ),
        FrozenGIC(
            identifier="GIC005",
            name="GIC005",
            family="LINEAR_BEND",
            irrep="A",
            primitive_id="P005",
            gaussian_expression="LINEAR_COMBINATION",
            coefficients=(("P005", 1.0),),
        ),
    )

    expressions = tuple(
        _gaussian_expression_for_gic(definition, gic)
        for gic in gics
    )

    # Endpoints remain first/third, the center remains second, plane=0 asks
    # Gaussian to select the projection plane, and -1/-2 are the two modes.
    assert expressions == ("L(1,2,3,0,-1)", "L(1,2,3,0,-2)")


def test_total_symmetric_c1_export_keeps_mixed_gaussian_label_namespaces(tmp_path) -> None:
    xyzin = tmp_path / "mixed-labels.xyzin"
    xyzin.write_text(
        """2
mixed Gaussian labels
H 0.0 0.0 0.0
H 0.0 0.0 1.0

#GIC
POINT_GROUP C1
TOTAL_SYMMETRIC_GIC_COUNT 2
TOTAL_SYMMETRIC_GICS RDef0001,RPck0001
SYMMETRIZE FALSE
SYMMETRY_MODE UNSYMMETRIZED_C1
[FROZEN_GICS]
GIC001 NAME=RDef0001 FAMILY=CYCLIC_BEND IRREP=A COEFFS=P001:1
GIC002 NAME=RPck0001 FAMILY=RING_PUCKER_COMPONENT IRREP=A COEFFS=P002:1
[GAUSSIAN_GIC]
GIC001 = A(1,2,1)
RPck0001 = D(1,2,1,2)
""",
        encoding="utf-8",
    )

    assert gaussian_gic_lines_from_xyzin(xyzin, total_symmetric_only=True) == [
        "GIC001 = A(1,2,1)",
        "RPck0001 = D(1,2,1,2)",
    ]
